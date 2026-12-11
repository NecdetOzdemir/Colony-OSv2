"""ROS-independent experiment metrics collector for Colony-OSv2 (Phase 6)."""

import csv
import json
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

from colony_config import config as c
import numpy as np


COVERAGE_MILESTONES_PCT: Tuple[int, ...] = (50, 75, 85, 90, 95)


class ExperimentMetricsTracker:
    """Tracks per-task and run-level Colony-OS metrics without any ROS dependency."""

    def __init__(
        self,
        run_id: str,
        algorithm_mode: str = c.ALGORITHM_MODE,
        random_seed: int = c.RANDOM_SEED,
        output_dir: str = 'results',
        worker_ids: Sequence[str] = c.WORKER_IDS,
        delivery_goal: Tuple[float, float] = c.DELIVERY_GOAL,
        robot_start_positions: Optional[Dict[str, Tuple[float, float, float]]] = None,
        total_box_count: int = c.TOTAL_BOX_COUNT,
        x_bounds: Tuple[float, float] = c.WAREHOUSE_X_BOUNDS,
        y_bounds: Tuple[float, float] = c.WAREHOUSE_Y_BOUNDS,
    ):
        self.run_id = str(run_id).strip() or f'{str(algorithm_mode).lower()}_seed{int(random_seed)}'
        self.algorithm_mode = str(algorithm_mode).upper()
        self.random_seed = int(random_seed)
        self.output_dir = str(output_dir)
        self.worker_ids = list(worker_ids)
        self.delivery_goal = (float(delivery_goal[0]), float(delivery_goal[1]))
        self.robot_start_positions = (
            dict(c.ROBOT_START_POSITIONS) if robot_start_positions is None else dict(robot_start_positions)
        )
        self.total_box_count = int(total_box_count)
        self.x_bounds = (float(x_bounds[0]), float(x_bounds[1]))
        self.y_bounds = (float(y_bounds[0]), float(y_bounds[1]))

        self.started_sim_sec: Optional[float] = None
        self.last_sim_sec: Optional[float] = None

        self.tasks: Dict[str, Dict] = {}
        self._pending_visual_discoveries: List[Dict] = []
        self._seen_visual_ids: set = set()
        try:
            self._gt_positions: Dict[str, Tuple[float, float, int]] = (
                c.get_ground_truth_box_positions(self.random_seed)
            )
        except Exception:
            self._gt_positions = {}
        self.bid_start_by_task: Dict[str, float] = {}
        self.bid_start_by_box: Dict[str, float] = {}
        self.auction_count: int = 0

        self.active_task_by_worker: Dict[str, str] = {}
        self.last_odom_pose: Dict[str, Tuple[float, float]] = {}
        self.per_worker_distance_m: Dict[str, float] = {w: 0.0 for w in self.worker_ids}
        self.fleet_total_distance_m: float = 0.0

        self.worker_states: Dict[str, str] = {}
        self.worker_poses: Dict[str, Tuple[float, float]] = {}
        self._last_worker_status_time: Dict[str, float] = {}
        self.per_worker_state_time_sec: Dict[str, Dict[str, float]] = {
            w: {
                c.WorkerState.EXPLORING: 0.0,
                c.WorkerState.WAITING: 0.0,
                c.WorkerState.BUSY: 0.0,
                c.WorkerState.IDLE: 0.0,
            }
            for w in self.worker_ids
        }

        self.completed_boxes: set = set()
        self.all_boxes_delivered: bool = False
        self.all_boxes_delivered_time_sec: Optional[float] = None

        self.exploration_complete: bool = False
        self.exploration_complete_time_sec: Optional[float] = None

        self.all_parked_home: bool = False
        self.all_parked_home_time_sec: Optional[float] = None

        self.final_coverage_pct: float = 0.0
        self.coverage_milestones_sec: Dict[str, Optional[float]] = {
            str(m): None for m in COVERAGE_MILESTONES_PCT
        }
        self.coverage_timeline: List[List[float]] = []
        self._last_timeline_sample_sec: Optional[float] = None

    def _touch_sim_time(self, sim_time_sec: float) -> float:
        t = float(sim_time_sec)
        if t < 0.0:
            t = 0.0
        if self.started_sim_sec is None:
            self.started_sim_sec = t
        elif t < self.started_sim_sec:
            self.started_sim_sec = t
        if self.last_sim_sec is None or t > self.last_sim_sec:
            self.last_sim_sec = t
        return t

    def _ensure_worker_entries(self, worker_id: str) -> None:
        if worker_id not in self.per_worker_distance_m:
            self.per_worker_distance_m[worker_id] = 0.0
        if worker_id not in self.per_worker_state_time_sec:
            self.per_worker_state_time_sec[worker_id] = {
                c.WorkerState.EXPLORING: 0.0,
                c.WorkerState.WAITING: 0.0,
                c.WorkerState.BUSY: 0.0,
                c.WorkerState.IDLE: 0.0,
            }

    def _consume_matching_visual_discovery(
        self,
        box_id: str,
        box_type: int,
        target_x: Optional[float],
        target_y: Optional[float],
        sim_time_sec: float,
    ) -> Optional[Dict]:
        """Match and pop the pending vis_* discovery that resolved to physical box_id."""
        if not self._pending_visual_discoveries:
            return None

        ref_x, ref_y = target_x, target_y
        if (ref_x is None or ref_y is None) and box_id in self._gt_positions:
            gt = self._gt_positions[box_id]
            ref_x, ref_y = float(gt[0]), float(gt[1])

        best_idx = None
        best_score = float('inf')
        for idx, vis in enumerate(self._pending_visual_discoveries):
            if box_type > 0 and int(vis['box_type']) > 0 and int(vis['box_type']) != int(box_type):
                continue
            if abs(float(sim_time_sec) - float(vis['time'])) > 120.0:
                continue
            if ref_x is not None and ref_y is not None:
                d = math.hypot(float(vis['x']) - float(ref_x), float(vis['y']) - float(ref_y))
                if d <= 2.5 and d < best_score:
                    best_score = d
                    best_idx = idx
            else:
                dt = max(0.0, float(sim_time_sec) - float(vis['time']))
                if dt < best_score:
                    best_score = dt
                    best_idx = idx

        if best_idx is not None:
            return self._pending_visual_discoveries.pop(best_idx)
        return None

    def _ensure_physical_task_entry(
        self,
        box_key: str,
        task_id: str,
        box_type: int,
        target_x: Optional[float],
        target_y: Optional[float],
        sim_time_sec: float,
    ) -> Dict:
        entry = self.tasks.get(box_key)
        if entry is not None:
            return entry

        matched_vis = self._consume_matching_visual_discovery(
            box_key, int(box_type), target_x, target_y, sim_time_sec
        )
        gt_pos = self._gt_positions.get(box_key)
        bx: Optional[float] = None
        by: Optional[float] = None
        disc_by = ''
        disc_t = float(sim_time_sec)
        resolved_type = int(box_type)

        if matched_vis is not None:
            bx = float(matched_vis['x'])
            by = float(matched_vis['y'])
            disc_by = str(matched_vis['discovered_by'])
            disc_t = float(matched_vis['time'])
            if resolved_type <= 0:
                resolved_type = int(matched_vis['box_type'])
        elif target_x is not None and target_y is not None:
            bx, by = float(target_x), float(target_y)
        elif gt_pos is not None:
            bx, by = float(gt_pos[0]), float(gt_pos[1])
            if resolved_type <= 0:
                resolved_type = int(gt_pos[2])

        straight = (
            math.hypot(bx - self.delivery_goal[0], by - self.delivery_goal[1])
            if (bx is not None and by is not None) else None
        )
        entry = {
            'task_id': str(task_id),
            'box_id': box_key,
            'box_type': resolved_type,
            'box_x': bx,
            'box_y': by,
            'discovered_by': disc_by,
            'straight_line_dist_m': straight,
            'assigned_workers': [],
            'discovery_time_sec': disc_t,
            'gather_complete_time_sec': disc_t if resolved_type == 1 else None,
            'delivery_complete_time_sec': None,
            'total_task_duration_sec': None,
            'coalition_wait_time_sec': None,
            'total_distance_traveled_m': 0.0,
            'decision_time_ms': None,
        }
        self.tasks[box_key] = entry
        return entry

    def on_box_discovered(
        self,
        box_id: str,
        box_type: int,
        x: float,
        y: float,
        discovered_by: str,
        sim_time_sec: float,
    ) -> None:
        """Record first discovery of a payload box (deferring vis_* correlation)."""
        t = self._touch_sim_time(sim_time_sec)
        box_key = str(box_id)
        bx, by = float(x), float(y)
        if box_key.startswith('vis_'):
            if box_key not in self._seen_visual_ids:
                self._seen_visual_ids.add(box_key)
                self._pending_visual_discoveries.append({
                    'vis_id': box_key,
                    'box_type': int(box_type),
                    'x': bx,
                    'y': by,
                    'discovered_by': str(discovered_by),
                    'time': t,
                })
            return

        if box_key in self.tasks:
            entry = self.tasks[box_key]
            if entry['box_x'] is None:
                entry['box_x'] = bx
                entry['box_y'] = by
                entry['straight_line_dist_m'] = math.hypot(
                    bx - self.delivery_goal[0], by - self.delivery_goal[1]
                )
            if not entry['discovered_by'] and discovered_by:
                entry['discovered_by'] = str(discovered_by)
            return

        self.tasks[box_key] = {
            'task_id': '',
            'box_id': box_key,
            'box_type': int(box_type),
            'box_x': bx,
            'box_y': by,
            'discovered_by': str(discovered_by),
            'straight_line_dist_m': math.hypot(
                bx - self.delivery_goal[0], by - self.delivery_goal[1]
            ),
            'assigned_workers': [],
            'discovery_time_sec': t,
            'gather_complete_time_sec': t if int(box_type) == 1 else None,
            'delivery_complete_time_sec': None,
            'total_task_duration_sec': None,
            'coalition_wait_time_sec': None,
            'total_distance_traveled_m': 0.0,
            'decision_time_ms': None,
        }

    def on_bid_request(
        self,
        task_id: str,
        box_id: str,
        target_x: float,
        target_y: float,
        sim_time_sec: float,
    ) -> None:
        """Record auction start timestamp and correlate pending vis_* discovery."""
        t = self._touch_sim_time(sim_time_sec)
        if task_id:
            self.bid_start_by_task[str(task_id)] = t
        if box_id:
            box_key = str(box_id)
            self.bid_start_by_box[box_key] = t
            if not box_key.startswith('vis_'):
                self._ensure_physical_task_entry(
                    box_key, str(task_id), 0, float(target_x), float(target_y), t
                )
        self.auction_count += 1

    def on_task_assignment(
        self,
        task_id: str,
        box_id: str,
        box_type: int,
        phase: str,
        assigned_workers: Sequence[str],
        sim_time_sec: float,
    ) -> None:
        """Record GATHER/DELIVER task assignments, decision latency, and worker bindings."""
        t = self._touch_sim_time(sim_time_sec)
        box_key = str(box_id)
        workers = [str(w) for w in assigned_workers]

        entry = self._ensure_physical_task_entry(box_key, str(task_id), int(box_type), None, None, t)

        if task_id:
            entry['task_id'] = str(task_id)
        if int(box_type) > 0:
            entry['box_type'] = int(box_type)
        if workers:
            entry['assigned_workers'] = list(workers)

        bid_start = self.bid_start_by_task.pop(str(task_id), None)
        if bid_start is None:
            bid_start = self.bid_start_by_box.pop(box_key, None)
        else:
            self.bid_start_by_box.pop(box_key, None)

        if bid_start is not None:
            entry['decision_time_ms'] = max(0.0, (t - bid_start) * 1000.0)
        elif entry['decision_time_ms'] is None:
            dt_disc = max(0.0, t - float(entry['discovery_time_sec']))
            # Immediate FCFS dispatch within 2.0s reflects pure decision time;
            # longer delays reflect coalition queue waiting (tracked separately).
            entry['decision_time_ms'] = (dt_disc * 1000.0) if dt_disc <= 2.0 else 0.0

        # Release stale bindings from any worker previously assigned to another box (K2 preemption)
        for prev_worker, prev_box in list(self.active_task_by_worker.items()):
            if prev_box == box_key and prev_worker not in workers:
                self.active_task_by_worker.pop(prev_worker, None)

        for w in workers:
            self._ensure_worker_entries(w)
            prev_box = self.active_task_by_worker.get(w)
            if prev_box and prev_box != box_key and prev_box in self.tasks:
                prev_assigned = self.tasks[prev_box].get('assigned_workers', [])
                if w in prev_assigned:
                    self.tasks[prev_box]['assigned_workers'] = [pw for pw in prev_assigned if pw != w]
            self.active_task_by_worker[w] = box_key

        if int(entry['box_type']) == 1 and entry['gather_complete_time_sec'] is None:
            entry['gather_complete_time_sec'] = float(entry['discovery_time_sec'])
        elif phase == c.TaskPhase.DELIVER and entry['gather_complete_time_sec'] is None:
            entry['gather_complete_time_sec'] = t

    def on_odom(self, worker_id: str, x: float, y: float, sim_time_sec: Optional[float] = None) -> None:
        """Integrate odometry path distance globally and into the active assigned task."""
        if sim_time_sec is not None:
            self._touch_sim_time(sim_time_sec)
        w = str(worker_id)
        self._ensure_worker_entries(w)
        nx, ny = float(x), float(y)
        prev = self.last_odom_pose.get(w)
        self.last_odom_pose[w] = (nx, ny)
        if prev is None:
            return

        ds = math.hypot(nx - prev[0], ny - prev[1])
        if ds < 1e-4 or ds > 2.0:
            return

        self.per_worker_distance_m[w] += ds
        self.fleet_total_distance_m += ds

        active_box = self.active_task_by_worker.get(w)
        if active_box and active_box not in self.completed_boxes and active_box in self.tasks:
            self.tasks[active_box]['total_distance_traveled_m'] += ds

    def on_box_completed(self, box_id: str, sim_time_sec: float) -> bool:
        """Finalize task duration and release assigned workers upon box delivery."""
        t = self._touch_sim_time(sim_time_sec)
        box_key = str(box_id)
        if box_key in self.completed_boxes:
            return False
        self.completed_boxes.add(box_key)

        entry = self.tasks.get(box_key)
        if entry is not None:
            disc_t = float(entry['discovery_time_sec'])
            if entry['gather_complete_time_sec'] is None:
                entry['gather_complete_time_sec'] = disc_t if int(entry['box_type']) == 1 else t
            gather_t = float(entry['gather_complete_time_sec'])
            entry['delivery_complete_time_sec'] = t
            entry['total_task_duration_sec'] = max(0.0, t - disc_t)
            entry['coalition_wait_time_sec'] = max(0.0, gather_t - disc_t)
            if entry['decision_time_ms'] is None:
                entry['decision_time_ms'] = 0.0

        for w, mapped_box in list(self.active_task_by_worker.items()):
            if mapped_box == box_key:
                self.active_task_by_worker.pop(w, None)

        if not self.all_boxes_delivered and len(self.completed_boxes) >= self.total_box_count:
            self.all_boxes_delivered = True
            self.all_boxes_delivered_time_sec = t
            return True
        return False

    def on_worker_status(
        self,
        worker_id: str,
        state: str,
        current_x: float,
        current_y: float,
        sim_time_sec: float,
    ) -> bool:
        """Accumulate per-state time and detect autonomous fleet Return-Home parking."""
        t = self._touch_sim_time(sim_time_sec)
        w = str(worker_id)
        self._ensure_worker_entries(w)

        prev_state = self.worker_states.get(w)
        prev_t = self._last_worker_status_time.get(w)
        if prev_state is not None and prev_t is not None:
            dt = max(0.0, min(5.0, t - prev_t))
            state_bucket = self.per_worker_state_time_sec[w]
            state_bucket[prev_state] = state_bucket.get(prev_state, 0.0) + dt

        self.worker_states[w] = str(state)
        self.worker_poses[w] = (float(current_x), float(current_y))
        self._last_worker_status_time[w] = t

        return self._check_all_parked_home(t)

    def _check_all_parked_home(self, sim_time_sec: float) -> bool:
        if self.all_parked_home or not self.exploration_complete:
            return False
        if len(self.completed_boxes) < self.total_box_count and len(self.active_task_by_worker) > 0:
            return False
        for w in self.worker_ids:
            if self.worker_states.get(w) != c.WorkerState.IDLE:
                return False
            pose = self.worker_poses.get(w)
            home = self.robot_start_positions.get(w)
            if pose is None or home is None:
                return False
            if math.hypot(pose[0] - home[0], pose[1] - home[1]) > 0.85:
                return False
        self.all_parked_home = True
        self.all_parked_home_time_sec = sim_time_sec
        return True

    def on_map_update(
        self,
        grid_data: Sequence[int],
        width: int,
        height: int,
        resolution: float,
        origin_x: float,
        origin_y: float,
        sim_time_sec: float,
    ) -> None:
        """Compute arena-clipped Fog-of-War exploration coverage percentage and milestones."""
        t = self._touch_sim_time(sim_time_sec)
        w = int(width)
        h = int(height)
        res = float(resolution)
        if w <= 0 or h <= 0 or res <= 0.0 or len(grid_data) != w * h:
            return

        arr = np.asarray(grid_data, dtype=np.int16).reshape((h, w))
        ix0 = max(0, int(math.floor((self.x_bounds[0] - float(origin_x)) / res)))
        ix1 = min(w, int(math.ceil((self.x_bounds[1] - float(origin_x)) / res)))
        iy0 = max(0, int(math.floor((self.y_bounds[0] - float(origin_y)) / res)))
        iy1 = min(h, int(math.ceil((self.y_bounds[1] - float(origin_y)) / res)))
        if ix1 <= ix0 or iy1 <= iy0:
            return

        arena_slice = arr[iy0:iy1, ix0:ix1]
        total_cells = int(arena_slice.size)
        if total_cells <= 0:
            return

        explored_cells = int(np.count_nonzero(arena_slice >= 0))
        cov_pct = min(100.0, max(0.0, 100.0 * explored_cells / total_cells))
        if cov_pct > self.final_coverage_pct:
            self.final_coverage_pct = cov_pct

        for milestone in COVERAGE_MILESTONES_PCT:
            key = str(milestone)
            if self.coverage_milestones_sec[key] is None and cov_pct >= float(milestone):
                self.coverage_milestones_sec[key] = round(t, 2)

        if self._last_timeline_sample_sec is None or (t - self._last_timeline_sample_sec) >= 5.0:
            self.coverage_timeline.append([round(t, 2), round(cov_pct, 2)])
            self._last_timeline_sample_sec = t

    def on_exploration_complete(self, completed: bool, sim_time_sec: float) -> bool:
        """Latch global exploration completion signal."""
        t = self._touch_sim_time(sim_time_sec)
        if bool(completed) and not self.exploration_complete:
            self.exploration_complete = True
            self.exploration_complete_time_sec = t
            self._check_all_parked_home(t)
            return True
        return False

    def build_task_rows(self) -> List[Dict[str, object]]:
        """Build sorted rows conforming exactly to c.CSV_COLUMNS (13 columns)."""
        rows: List[Dict[str, object]] = []
        sorted_tasks = sorted(
            self.tasks.values(),
            key=lambda item: (float(item['discovery_time_sec']), str(item['box_id'])),
        )
        for idx, item in enumerate(sorted_tasks, start=1):
            disc = float(item['discovery_time_sec'])
            gather = item['gather_complete_time_sec']
            delivery = item['delivery_complete_time_sec']
            dur = item['total_task_duration_sec']
            wait = item['coalition_wait_time_sec']
            dec_ms = item['decision_time_ms']

            if gather is None:
                gather_val = disc if int(item['box_type']) == 1 else ''
            else:
                gather_val = round(float(gather), 3)

            delivery_val = '' if delivery is None else round(float(delivery), 3)
            dur_val = '' if dur is None else round(float(dur), 3)
            if wait is None:
                wait_val = 0.0 if (int(item['box_type']) == 1 or gather is not None) else ''
                if gather is not None:
                    wait_val = round(max(0.0, float(gather) - disc), 3)
            else:
                wait_val = round(float(wait), 3)

            rows.append({
                'run_id': self.run_id,
                'algorithm_mode': self.algorithm_mode,
                'task_id': item['task_id'] or f'T{idx}',
                'box_id': item['box_id'],
                'box_type': int(item['box_type']),
                'assigned_workers': ';'.join(item['assigned_workers']),
                'discovery_time_sec': round(disc, 3),
                'gather_complete_time_sec': gather_val,
                'delivery_complete_time_sec': delivery_val,
                'total_task_duration_sec': dur_val,
                'coalition_wait_time_sec': wait_val,
                'total_distance_traveled_m': round(float(item['total_distance_traveled_m']), 3),
                'decision_time_ms': round(0.0 if dec_ms is None else float(dec_ms), 3),
            })
        return rows

    def build_summary(self) -> Dict[str, object]:
        """Build companion JSON summary covering run-level & MARVEL exploration metrics."""
        start_t = 0.0 if self.started_sim_sec is None else float(self.started_sim_sec)
        end_t = start_t if self.last_sim_sec is None else float(self.last_sim_sec)
        makespan = max(0.0, end_t - start_t)
        box_positions = {}
        for box_id, item in self.tasks.items():
            if item['box_x'] is not None and item['box_y'] is not None:
                box_positions[box_id] = {
                    'x': round(float(item['box_x']), 4),
                    'y': round(float(item['box_y']), 4),
                    'box_type': int(item['box_type']),
                    'straight_line_dist_m': round(float(item['straight_line_dist_m']), 4),
                }

        return {
            'run_id': self.run_id,
            'algorithm_mode': self.algorithm_mode,
            'random_seed': self.random_seed,
            'started_sim_sec': round(start_t, 3),
            'last_sim_sec': round(end_t, 3),
            'mission_makespan_sec': round(makespan, 3),
            'boxes_discovered': len(self.tasks),
            'boxes_delivered': len(self.completed_boxes),
            'all_boxes_delivered': bool(self.all_boxes_delivered),
            'all_boxes_delivered_time_sec': (
                None if self.all_boxes_delivered_time_sec is None
                else round(float(self.all_boxes_delivered_time_sec), 3)
            ),
            'exploration_complete': bool(self.exploration_complete),
            'exploration_complete_time_sec': (
                None if self.exploration_complete_time_sec is None
                else round(float(self.exploration_complete_time_sec), 3)
            ),
            'all_parked_home': bool(self.all_parked_home),
            'all_parked_home_time_sec': (
                None if self.all_parked_home_time_sec is None
                else round(float(self.all_parked_home_time_sec), 3)
            ),
            'final_coverage_pct': round(float(self.final_coverage_pct), 2),
            'coverage_milestones_sec': dict(self.coverage_milestones_sec),
            'coverage_timeline': list(self.coverage_timeline),
            'fleet_total_distance_m': round(float(self.fleet_total_distance_m), 3),
            'per_worker_distance_m': {
                k: round(float(v), 3) for k, v in self.per_worker_distance_m.items()
            },
            'per_worker_state_time_sec': {
                w: {st: round(float(val), 2) for st, val in buckets.items()}
                for w, buckets in self.per_worker_state_time_sec.items()
            },
            'auction_count': int(self.auction_count),
            'box_positions': box_positions,
        }

    def flush(self) -> Tuple[str, str]:
        """Atomically write task CSV and companion summary JSON to output_dir."""
        os.makedirs(self.output_dir, exist_ok=True)
        csv_path = os.path.join(self.output_dir, f'{self.run_id}.csv')
        summary_path = os.path.join(self.output_dir, f'{self.run_id}_summary.json')

        csv_tmp = f'{csv_path}.tmp'
        with open(csv_tmp, 'w', newline='', encoding='utf-8') as fh:
            writer = csv.DictWriter(fh, fieldnames=c.CSV_COLUMNS)
            writer.writeheader()
            for row in self.build_task_rows():
                writer.writerow(row)
        os.replace(csv_tmp, csv_path)

        json_tmp = f'{summary_path}.tmp'
        with open(json_tmp, 'w', encoding='utf-8') as fh:
            json.dump(self.build_summary(), fh, indent=2)
        os.replace(json_tmp, summary_path)

        return csv_path, summary_path
