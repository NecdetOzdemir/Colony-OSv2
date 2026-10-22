"""
coalition_manager.py - Core coalition lifecycle and deadlock management for Colony-OS Queen.

Pure-Python implementation without ROS dependencies, enabling comprehensive unit testing.
"""

import math
import time
from typing import List, Dict, Optional, Tuple
from colony_config import config as c
from colony_queen.fcfs_allocator import FCFSAllocator


class CoalitionManager:
    """Manages multi-robot coalition lifecycle, task phases (GATHER/DELIVER), and K2 deadlock resolution."""

    def __init__(self, allocator: Optional[FCFSAllocator] = None):
        self.allocator = allocator or FCFSAllocator()
        
        # State tracking
        self.pending_boxes: Dict[str, dict] = {}
        self.priority_queue: List[str] = []
        self.active_coalitions: Dict[str, dict] = {}
        self.completed_tasks: List[dict] = []
        
        # Worker tracking
        self.worker_states: Dict[str, str] = {
            w: c.WorkerState.EXPLORING for w in c.WORKER_IDS
        }
        self.worker_poses: Dict[str, Tuple[float, float]] = {
            w: (c.ROBOT_START_POSITIONS[w][0], c.ROBOT_START_POSITIONS[w][1])
            for w in c.WORKER_IDS
        }
        
        self.task_counter: int = 1

    def on_box_discovered(
        self,
        box_id: str,
        box_type: int,
        x: float,
        y: float,
        discovered_by: str,
        timestamp: Optional[float] = None
    ) -> Optional[dict]:
        """Handle new box discovery event from a worker."""
        if box_id in self.pending_boxes or any(tc['box_id'] == box_id for tc in self.active_coalitions.values()):
            return None
        if any(tc['box_id'] == box_id for tc in self.completed_tasks):
            return None

        t_now = timestamp if timestamp is not None else time.time()
        box_info = {
            'box_id': box_id,
            'box_type': box_type,
            'x': float(x),
            'y': float(y),
            'discovered_by': discovered_by,
            'discovery_time': t_now,
            'required_robots': c.BOX_SPECS[box_type]['required_robots'],
        }
        self.pending_boxes[box_id] = box_info

        # Mark finder as WAITING
        self.worker_states[discovered_by] = c.WorkerState.WAITING

        # Try allocating immediately (exclude workers currently in an active coalition)
        active_workers = self._get_active_coalition_workers()
        assigned = self.allocator.allocate(
            box_id=box_id,
            box_type=box_type,
            finder_id=discovered_by,
            worker_states=self.worker_states,
            active_coalition_workers=active_workers,
            allow_waiting_helpers=False
        )

        if assigned:
            task = self._create_coalition(box_info, assigned, t_now)
            return task
        else:
            if box_id not in self.priority_queue:
                self.priority_queue.append(box_id)
            # Check for K2 deadlock
            return self.resolve_deadlock(t_now)

    def _get_active_coalition_workers(self) -> set:
        """Return the set of worker IDs currently engaged in an active coalition."""
        active_set = set()
        for tc in self.active_coalitions.values():
            active_set.update(tc.get('assigned_workers', []))
        return active_set

    def on_worker_status_update(
        self,
        worker_id: str,
        state: str,
        current_x: float,
        current_y: float,
        timestamp: Optional[float] = None
    ) -> List[dict]:
        """Update worker state & position and check task progress/phase transitions.
        
        Returns:
            List of generated task actions/events (e.g., DELIVER phase assignment, completed task).
        """
        self.worker_states[worker_id] = state
        self.worker_poses[worker_id] = (current_x, current_y)
        t_now = timestamp if timestamp is not None else time.time()

        events = []

        # 1. Check phase progressions for active coalitions
        tasks_to_finish = []
        for task_id, coalition in list(self.active_coalitions.items()):
            assigned = coalition['assigned_workers']
            phase = coalition['phase']
            req_robots = c.BOX_SPECS[coalition['box_type']]['required_robots']

            if phase == c.TaskPhase.GATHER:
                # Quorum check: Must have exactly the required number of workers
                targets = coalition.get('targets', [])
                if len(assigned) < req_robots or not targets or len(targets) < len(assigned):
                    all_at_gather = False
                else:
                    all_at_gather = True
                    bx = coalition.get('box_x', targets[0][0])
                    by = coalition.get('box_y', targets[0][1])

                    for idx, w in enumerate(assigned):
                        tx, ty = targets[idx]
                        wx, wy = self.worker_poses.get(w, (999.0, 999.0))
                        dist_target = math.hypot(wx - tx, wy - ty)
                        dist_box = math.hypot(wx - bx, wy - by)

                        # Arrived if either within target tolerance OR within rendezvous vicinity of the box (<= 1.35m)
                        if dist_target > (c.NAV2_GOAL_TOLERANCE + 0.35) and dist_box > 1.35:
                            all_at_gather = False
                            break

                if all_at_gather:
                    # Transition to DELIVER phase
                    coalition['phase'] = c.TaskPhase.DELIVER
                    coalition['gather_done_time'] = t_now
                    deliv_targets = c.get_safe_delivery_target_offsets(
                        c.DELIVERY_GOAL[0],
                        c.DELIVERY_GOAL[1],
                        len(assigned)
                    )
                    # Order assigned workers by current Y position to match deliv_targets Y order,
                    # completely eliminating path crossover/interference during delivery transit
                    if len(assigned) == 2:
                        sorted_assigned = sorted(
                            assigned,
                            key=lambda w: self.worker_poses.get(w, (0, 0))[1]
                        )
                        assigned = sorted_assigned
                        coalition['assigned_workers'] = assigned

                    coalition['targets'] = deliv_targets
                    events.append({
                        'action': 'ASSIGN_TASK',
                        'task_id': task_id,
                        'box_id': coalition['box_id'],
                        'box_type': coalition['box_type'],
                        'phase': c.TaskPhase.DELIVER,
                        'assigned_workers': assigned,
                        'targets': deliv_targets,
                    })

            elif phase == c.TaskPhase.DELIVER:
                # Quorum check: A 2-robot box can NEVER be delivered by 1 robot alone!
                if len(assigned) < req_robots:
                    all_at_deliver = False
                else:
                    all_at_deliver = True
                    gx, gy = c.DELIVERY_GOAL

                    # 1. Box-Aware Check: The box must be physically transported into delivery zone (X <= -4.0m or dist <= 2.5m)
                    bx = coalition.get('current_box_x', coalition.get('box_x', 999.0))
                    by = coalition.get('current_box_y', coalition.get('box_y', 999.0))
                    dist_box_goal = math.hypot(bx - gx, by - gy)
                    in_delivery_zone = (bx <= -4.0 and abs(by) <= 2.8) or (dist_box_goal <= 2.50)
                    if not in_delivery_zone:
                        all_at_deliver = False

                    # 2. Worker check: Workers physically present at target or inside delivery zone
                    if all_at_deliver:
                        arrived_count = 0
                        for idx, w in enumerate(assigned):
                            tx, ty = coalition['targets'][idx]
                            wx, wy = self.worker_poses.get(w, (999.0, 999.0))
                            dist_target = math.hypot(wx - tx, wy - ty)
                            dist_goal = math.hypot(wx - gx, wy - gy)

                            worker_in_zone = (wx <= -3.6 and abs(wy) <= 2.8) or (dist_goal <= 2.50)
                            if dist_target <= (c.NAV2_GOAL_TOLERANCE + 0.65) or worker_in_zone:
                                arrived_count += 1

                        # If box is already inside delivery zone, require at least majority (N-1) workers present
                        min_required = req_robots if not in_delivery_zone else max(1, req_robots - 1)
                        if arrived_count < min_required:
                            all_at_deliver = False

                if all_at_deliver:
                    tasks_to_finish.append(task_id)

        # 2. Complete finished coalitions
        for task_id in tasks_to_finish:
            coalition = self.active_coalitions.pop(task_id)
            coalition['delivery_done_time'] = t_now
            coalition['duration'] = t_now - coalition['start_time']
            self.completed_tasks.append(coalition)

            events.append({
                'action': 'COMPLETE_TASK',
                'task_id': task_id,
                'box_id': coalition['box_id'],
                'box_type': coalition['box_type'],
                'assigned_workers': coalition['assigned_workers'],
                'discovery_time': coalition['discovery_time'],
                'start_time': coalition['start_time'],
                'gather_done_time': coalition.get('gather_done_time', t_now),
                'delivery_done_time': t_now,
            })

            # Mark assigned workers as IDLE
            for w in coalition['assigned_workers']:
                self.worker_states[w] = c.WorkerState.IDLE

            # Check priority queue for waiting boxes
            next_task = self._try_dispatch_queue(t_now)
            if next_task:
                events.append({
                    'action': 'ASSIGN_TASK',
                    'task_id': next_task['task_id'],
                    'box_id': next_task['box_id'],
                    'box_type': next_task['box_type'],
                    'phase': next_task['phase'],
                    'assigned_workers': next_task['assigned_workers'],
                    'targets': next_task['targets'],
                })

        # 3. Check for K2 deadlock if no tasks were just dispatched
        deadlock_task = self.resolve_deadlock(t_now)
        if deadlock_task:
            events.append({
                'action': 'ASSIGN_TASK',
                'task_id': deadlock_task['task_id'],
                'box_id': deadlock_task['box_id'],
                'box_type': deadlock_task['box_type'],
                'phase': deadlock_task['phase'],
                'assigned_workers': deadlock_task['assigned_workers'],
                'targets': deadlock_task['targets'],
            })

        return events

    def _create_coalition(self, box_info: dict, assigned: List[str], timestamp: float) -> dict:
        box_id = box_info['box_id']
        task_id = f'task_{self.task_counter:03d}'
        self.task_counter += 1

        if box_id in self.pending_boxes:
            del self.pending_boxes[box_id]
        if box_id in self.priority_queue:
            self.priority_queue.remove(box_id)

        # Mark all assigned workers as BUSY
        for w in assigned:
            self.worker_states[w] = c.WorkerState.BUSY

        # Compute safe GATHER target offsets tailored to arrival side (K5 rule)
        targets = c.get_smart_gather_offsets(
            box_info['x'],
            box_info['y'],
            assigned,
            self.worker_poses
        )

        task = {
            'action': 'ASSIGN_TASK',
            'task_id': task_id,
            'box_id': box_id,
            'box_type': box_info['box_type'],
            'box_x': float(box_info['x']),
            'box_y': float(box_info['y']),
            'phase': c.TaskPhase.GATHER,
            'assigned_workers': assigned,
            'targets': targets,
            'start_time': timestamp,
            'discovery_time': box_info['discovery_time'],
            'current_box_x': float(box_info['x']),
            'current_box_y': float(box_info['y']),
        }
        self.active_coalitions[task_id] = dict(task)
        return task

    def update_box_pose(self, box_id: str, x: float, y: float):
        """Update tracked coordinates of a box during transport."""
        for coalition in self.active_coalitions.values():
            if coalition.get('box_id') == box_id:
                coalition['current_box_x'] = float(x)
                coalition['current_box_y'] = float(y)

    def _try_dispatch_queue(self, timestamp: float) -> Optional[dict]:
        """Try allocating available workers to boxes waiting in priority queue."""
        if not self.priority_queue:
            return None

        # Sort priority queue: az robot isteyen önce (1 > 2 > 3), eşitlikte eski keşif
        self._sort_priority_queue()
        active_workers = self._get_active_coalition_workers()

        for box_id in list(self.priority_queue):
            box_info = self.pending_boxes.get(box_id)
            if not box_info:
                continue

            assigned = self.allocator.allocate(
                box_id=box_id,
                box_type=box_info['box_type'],
                finder_id=box_info['discovered_by'],
                worker_states=self.worker_states,
                active_coalition_workers=active_workers,
                allow_waiting_helpers=False
            )
            if assigned:
                return self._create_coalition(box_info, assigned, timestamp)

        return None

    def resolve_deadlock(self, timestamp: float) -> Optional[dict]:
        """K2 Deadlock Resolution:
        If free workers == 0 and at least 2 workers are WAITING beside different unassigned boxes,
        sort priority queue (fewest robots first), and recruit waiting helpers from
        lower-priority boxes to form a coalition for the highest-priority box.
        """
        active_workers = self._get_active_coalition_workers()

        free_workers = [
            w for w, st in self.worker_states.items()
            if st in (c.WorkerState.IDLE, c.WorkerState.EXPLORING) and w not in active_workers
        ]
        waiting_workers = [
            w for w, st in self.worker_states.items()
            if st == c.WorkerState.WAITING and w not in active_workers
        ]

        if len(free_workers) > 0 or len(waiting_workers) < 2:
            return None

        if not self.priority_queue:
            return None

        # Sort priority queue
        self._sort_priority_queue()

        # Pick the highest priority box
        for box_id in list(self.priority_queue):
            box_info = self.pending_boxes.get(box_id)
            if not box_info:
                continue

            assigned = self.allocator.allocate(
                box_id=box_id,
                box_type=box_info['box_type'],
                finder_id=box_info['discovered_by'],
                worker_states=self.worker_states,
                active_coalition_workers=active_workers,
                allow_waiting_helpers=True
            )
            if assigned:
                return self._create_coalition(box_info, assigned, timestamp)

        return None

    def _sort_priority_queue(self):
        """Sort priority queue: required_robots ascending, then discovery_time ascending."""
        def sort_key(b_id):
            info = self.pending_boxes.get(b_id, {})
            req = info.get('required_robots', 99)
            t_disc = info.get('discovery_time', 0.0)
            return (req, t_disc)

        self.priority_queue.sort(key=sort_key)
