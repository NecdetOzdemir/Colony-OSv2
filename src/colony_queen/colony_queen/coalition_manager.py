"""
coalition_manager.py - Core coalition lifecycle and deadlock management for Colony-OS Queen.

Pure-Python implementation without ROS dependencies, enabling comprehensive unit testing.
"""

import math
import time
from typing import List, Dict, Optional, Tuple
from colony_config import config as c
from colony_queen.fcfs_allocator import FCFSAllocator
from colony_queen.auction_allocator import AuctionAllocator

AUCTION_RETRY_COOLDOWN: float = 2.0
SPATIAL_DEDUP_RADIUS: float = 0.85


class CoalitionManager:
    """Manages multi-robot coalition lifecycle, task phases (GATHER/DELIVER), and K2 deadlock resolution."""

    def __init__(
        self,
        allocator: Optional[FCFSAllocator] = None,
        algorithm_mode: str = c.ALGORITHM_MODE,
        auction_allocator: Optional[AuctionAllocator] = None,
    ):
        self.algorithm_mode: str = (algorithm_mode or c.ALGORITHM_MODE).upper()
        self.allocator = allocator or FCFSAllocator()
        self.auction_allocator = auction_allocator or AuctionAllocator()

        # State tracking
        self.pending_boxes: Dict[str, dict] = {}
        self.priority_queue: List[str] = []
        self.active_coalitions: Dict[str, dict] = {}
        self.completed_tasks: List[dict] = []
        self._auction_retry_after: Dict[str, float] = {}
        self._auction_fail_counts: Dict[str, int] = {}

        # Worker tracking
        self.worker_states: Dict[str, str] = {
            w: c.WorkerState.EXPLORING for w in c.WORKER_IDS
        }
        self.worker_poses: Dict[str, Tuple[float, float]] = {
            w: (c.ROBOT_START_POSITIONS[w][0], c.ROBOT_START_POSITIONS[w][1])
            for w in c.WORKER_IDS
        }

        self.task_counter: int = 1

    def _next_task_id(self) -> str:
        task_id = f'task_{self.task_counter:03d}'
        self.task_counter += 1
        return task_id

    def _is_auction_mode(self) -> bool:
        return self.algorithm_mode == c.AlgorithmMode.AUCTION

    def on_box_discovered(
        self,
        box_id: str,
        box_type: int,
        x: float,
        y: float,
        discovered_by: str,
        timestamp: Optional[float] = None
    ) -> Optional[dict]:
        """Handle new box discovery event from a worker with ID and spatial deduplication."""
        if box_id in self.pending_boxes or any(tc['box_id'] == box_id for tc in self.active_coalitions.values()):
            return None
        if any(tc['box_id'] == box_id for tc in self.completed_tasks):
            return None
        if self.auction_allocator.has_open_auction_for_box(box_id):
            return None

        # Spatial deduplication for independent visual camera reports of the same physical box
        for pb in self.pending_boxes.values():
            if math.hypot(pb['x'] - x, pb['y'] - y) <= SPATIAL_DEDUP_RADIUS:
                if (
                    pb['discovered_by'] != discovered_by
                    and discovered_by not in self._get_active_coalition_workers()
                ):
                    t_now = timestamp if timestamp is not None else time.time()
                    self.worker_states[discovered_by] = c.WorkerState.WAITING
                    ev = self._try_allocate_box(pb, t_now, allow_waiting_helpers=True)
                    if ev:
                        return ev
                    return self.resolve_deadlock(t_now)
                return None
        for tc in self.active_coalitions.values():
            bx = tc.get('current_box_x', tc.get('box_x', 999.0))
            by = tc.get('current_box_y', tc.get('box_y', 999.0))
            if math.hypot(bx - x, by - y) <= SPATIAL_DEDUP_RADIUS:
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
        event = self._try_allocate_box(box_info, t_now, allow_waiting_helpers=False)
        if event:
            return event

        if box_id not in self.priority_queue:
            self.priority_queue.append(box_id)
        # Check for K2 deadlock
        return self.resolve_deadlock(t_now)

    def _try_allocate_box(
        self,
        box_info: dict,
        timestamp: float,
        allow_waiting_helpers: bool = False,
    ) -> Optional[dict]:
        """Allocate a box directly (FCFS or Box-1) or open an auction (AUCTION Box-2/Box-3)."""
        box_id = box_info['box_id']
        box_type = box_info['box_type']
        finder_id = box_info['discovered_by']
        required_robots = int(box_info['required_robots'])
        active_workers = self._get_active_coalition_workers()

        if self._is_auction_mode() and required_robots > 1:
            if self.auction_allocator.has_open_auction_for_box(box_id):
                return None
            if finder_id in active_workers:
                return None
            eligible = self.auction_allocator.get_eligible_helpers(
                finder_id=finder_id,
                worker_states=self.worker_states,
                active_coalition_workers=active_workers,
                allow_waiting_helpers=allow_waiting_helpers,
            )
            if len(eligible) < (required_robots - 1):
                return None
            task_id = self._next_task_id()
            if box_id in self.priority_queue:
                self.priority_queue.remove(box_id)
            return self.auction_allocator.open_auction(
                task_id=task_id,
                box_info=box_info,
                eligible_helpers=eligible,
                timestamp=timestamp,
                allow_waiting_helpers=allow_waiting_helpers,
            )

        assigned = self.allocator.allocate(
            box_id=box_id,
            box_type=box_type,
            finder_id=finder_id,
            worker_states=self.worker_states,
            active_coalition_workers=active_workers,
            allow_waiting_helpers=allow_waiting_helpers,
        )
        if assigned:
            return self._create_coalition(box_info, assigned, timestamp)
        return None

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
                    elapsed = t_now - coalition.get('start_time', t_now)
                    target_tol = 0.95 if elapsed > 20.0 else (c.NAV2_GOAL_TOLERANCE + 0.45)
                    box_tol = 1.25 if elapsed > 20.0 else 0.95

                    for idx, w in enumerate(assigned):
                        tx, ty = targets[idx]
                        wx, wy = self.worker_poses.get(w, (999.0, 999.0))
                        dist_target = math.hypot(wx - tx, wy - ty)
                        dist_box = math.hypot(wx - bx, wy - by)

                        if dist_target > target_tol and dist_box > box_tol:
                            all_at_gather = False
                            break

                    if all_at_gather and req_robots >= 2:
                        max_pair = 0.0
                        for i in range(len(assigned)):
                            p1 = self.worker_poses.get(assigned[i], (999.0, 999.0))
                            for j in range(i + 1, len(assigned)):
                                p2 = self.worker_poses.get(assigned[j], (999.0, 999.0))
                                max_pair = max(max_pair, math.hypot(p1[0] - p2[0], p1[1] - p2[1]))
                        if req_robots >= 3:
                            pair_limit = 2.15 if elapsed > 20.0 else 1.85
                        else:
                            pair_limit = 1.85 if elapsed > 20.0 else 1.55
                        if max_pair > pair_limit:
                            all_at_gather = False

                if all_at_gather:
                    # Transition to DELIVER phase
                    coalition['phase'] = c.TaskPhase.DELIVER
                    coalition['gather_done_time'] = t_now
                    deliv_targets = c.get_safe_delivery_target_offsets(
                        c.DELIVERY_GOAL[0],
                        c.DELIVERY_GOAL[1],
                        len(assigned)
                    )
                    # Order assigned workers unanimously front-to-back by distance to Home Base
                    bx = coalition.get('box_x', 0.0)
                    by = coalition.get('box_y', 0.0)
                    gx, gy = c.DELIVERY_GOAL

                    def _deliver_rem(wid: str) -> Tuple[float, str]:
                        wx, wy = self.worker_poses.get(wid, (bx, by))
                        return (math.hypot(wx - gx, wy - gy), wid)

                    if len(assigned) >= 2:
                        assigned = sorted(assigned, key=_deliver_rem)
                        coalition['assigned_workers'] = assigned

                    # Align delivery fan-out slots with approach side (North vs South)
                    if len(assigned) == 2 and by < gy:
                        deliv_targets = [deliv_targets[1], deliv_targets[0]]
                    elif len(assigned) == 3 and by < gy:
                        deliv_targets = [deliv_targets[1], deliv_targets[0], deliv_targets[2]]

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
                    zone_r = c.DELIVERY_COMPLETE_RADIUS

                    # 1. Box-Aware Check: box must be transported inside Home Base radius
                    bx = coalition.get('current_box_x', coalition.get('box_x', 999.0))
                    by = coalition.get('current_box_y', coalition.get('box_y', 999.0))
                    dist_box_goal = math.hypot(bx - gx, by - gy)
                    if dist_box_goal > zone_r:
                        all_at_deliver = False

                    # 2. Worker check: Workers physically present at target or inside Home Base
                    if all_at_deliver:
                        arrived_count = 0
                        all_near_zone = True
                        for idx, w in enumerate(assigned):
                            tx, ty = coalition['targets'][idx]
                            wx, wy = self.worker_poses.get(w, (999.0, 999.0))
                            dist_target = math.hypot(wx - tx, wy - ty)
                            dist_goal = math.hypot(wx - gx, wy - gy)

                            if dist_target <= (c.NAV2_GOAL_TOLERANCE + 0.65) or dist_goal <= zone_r:
                                arrived_count += 1
                            if req_robots >= 2 and dist_goal > (zone_r + 0.9):
                                all_near_zone = False

                        min_required = max(1, req_robots - 1)
                        if arrived_count < min_required or not all_near_zone:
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

            # Clear retry cooldowns so queued boxes can re-auction immediately
            self._auction_retry_after.clear()

            # Check priority queue for waiting boxes
            next_event = self._try_dispatch_queue(t_now)
            if next_event:
                events.append(next_event)

        # 3. Check for K2 deadlock if no tasks were just dispatched
        deadlock_event = self.resolve_deadlock(t_now)
        if deadlock_event:
            events.append(deadlock_event)

        return events

    def on_bid_received(
        self,
        task_id: str,
        worker_id: str,
        cost_distance: float,
        timestamp: Optional[float] = None,
    ) -> List[dict]:
        """Process incoming BidResponse; close auction early if all eligible helpers responded."""
        if not self._is_auction_mode():
            return []

        t_now = timestamp if timestamp is not None else time.time()
        active_workers = self._get_active_coalition_workers()
        accepted, all_received = self.auction_allocator.record_bid(
            task_id=task_id,
            worker_id=worker_id,
            cost_distance=cost_distance,
            active_coalition_workers=active_workers,
        )
        if not accepted or not all_received:
            return []

        return self._finalize_auction(task_id, t_now, reason='all_bids_received')

    def check_auctions(self, timestamp: Optional[float] = None) -> List[dict]:
        """Evaluate expired auctions and retry eligible queued boxes after cooldown."""
        if not self._is_auction_mode():
            return []

        t_now = timestamp if timestamp is not None else time.time()
        events: List[dict] = []

        for task_id in self.auction_allocator.get_expired_auction_ids(t_now):
            events.extend(self._finalize_auction(task_id, t_now, reason='timeout'))

        queued_event = self._try_dispatch_queue(t_now)
        if queued_event:
            events.append(queued_event)

        deadlock_event = self.resolve_deadlock(t_now)
        if deadlock_event:
            events.append(deadlock_event)

        return events

    def _finalize_auction(self, task_id: str, timestamp: float, reason: str) -> List[dict]:
        """Close an auction, create coalition on success or re-queue on insufficient bids."""
        active_workers = self._get_active_coalition_workers()
        winners, summary = self.auction_allocator.close_auction(
            task_id=task_id,
            timestamp=timestamp,
            active_coalition_workers=active_workers,
            reason=reason,
        )
        if summary is None:
            return []

        box_info = summary['box_info']
        box_id = summary['box_id']

        if winners:
            task = self._create_coalition(box_info, winners, timestamp, task_id=task_id)
            task['auction_summary'] = summary
            self._auction_retry_after.pop(box_id, None)
            self._auction_fail_counts.pop(box_id, None)
            return [task]

        # Insufficient bids -> keep box in pending_boxes & priority_queue with retry cooldown
        self.pending_boxes[box_id] = box_info
        if box_id not in self.priority_queue:
            self.priority_queue.append(box_id)
        self._auction_fail_counts[box_id] = self._auction_fail_counts.get(box_id, 0) + 1
        self._auction_retry_after[box_id] = timestamp + AUCTION_RETRY_COOLDOWN
        return [{
            'action': 'AUCTION_FAILED',
            'task_id': task_id,
            'box_id': box_id,
            'auction_summary': summary,
        }]

    def _create_coalition(
        self,
        box_info: dict,
        assigned: List[str],
        timestamp: float,
        task_id: Optional[str] = None,
    ) -> dict:
        box_id = box_info['box_id']
        if task_id is None:
            task_id = self._next_task_id()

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

        for box_id in list(self.priority_queue):
            box_info = self.pending_boxes.get(box_id)
            if not box_info:
                continue
            retry_at = self._auction_retry_after.get(box_id, 0.0)
            if timestamp < retry_at:
                continue

            allow_waiting = self._is_auction_mode() and self._auction_fail_counts.get(box_id, 0) >= 3
            event = self._try_allocate_box(box_info, timestamp, allow_waiting_helpers=allow_waiting)
            if event:
                return event

        return None

    def resolve_deadlock(self, timestamp: float) -> Optional[dict]:
        """K2 Deadlock Resolution:
        If free workers == 0 and at least 2 workers are WAITING beside different unassigned boxes,
        sort priority queue (fewest robots first), and recruit waiting helpers from
        lower-priority boxes to form a coalition for the highest-priority box.
        """
        active_workers = self._get_active_coalition_workers()
        auction_finders = self.auction_allocator.get_auction_finder_workers()

        free_workers = [
            w for w, st in self.worker_states.items()
            if st in (c.WorkerState.IDLE, c.WorkerState.EXPLORING) and w not in active_workers
        ]
        waiting_workers = [
            w for w, st in self.worker_states.items()
            if st == c.WorkerState.WAITING and w not in active_workers and w not in auction_finders
        ]

        if len(waiting_workers) < 2 or not self.priority_queue:
            return None

        # Sort priority queue
        self._sort_priority_queue()

        # Pick the highest priority box that cannot be satisfied by free workers alone
        for box_id in list(self.priority_queue):
            box_info = self.pending_boxes.get(box_id)
            if not box_info:
                continue
            needed_helpers = max(0, int(box_info['required_robots']) - 1)
            repeated_fail = self._auction_fail_counts.get(box_id, 0) >= 3
            if not repeated_fail and len(free_workers) > 0 and len(free_workers) >= needed_helpers:
                continue
            available_pool = len(free_workers) + len(waiting_workers) - 1
            if not repeated_fail and available_pool < needed_helpers:
                continue
            if repeated_fail and (len(waiting_workers) - 1) < needed_helpers and available_pool < needed_helpers:
                continue
            retry_at = self._auction_retry_after.get(box_id, 0.0)
            if timestamp < retry_at:
                continue

            event = self._try_allocate_box(box_info, timestamp, allow_waiting_helpers=True)
            if event:
                return event

        return None

    def _sort_priority_queue(self):
        """Sort priority queue: required_robots ascending, then discovery_time ascending."""
        def sort_key(b_id):
            info = self.pending_boxes.get(b_id, {})
            req = info.get('required_robots', 99)
            t_disc = info.get('discovery_time', 0.0)
            return (req, t_disc)

        self.priority_queue.sort(key=sort_key)
