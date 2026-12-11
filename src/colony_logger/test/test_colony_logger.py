"""Unit tests for Colony-OSv2 Phase 6-7 metrics tracker and thesis analyzer."""

import csv
import math
import os
import sys

import numpy as np
import pytest

SRC_CONFIG_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..', '..', 'src', 'colony_config')
)
for pkg_root in (
    os.path.abspath(os.path.join(os.path.dirname(__file__), '..')),
    SRC_CONFIG_DIR,
):
    if pkg_root not in sys.path:
        sys.path.insert(0, pkg_root)

from colony_config import config as c  # noqa: E402
from colony_logger.analyze_results import analyze_directory, compute_enriched_tables, load_experiment_data  # noqa: E402
from colony_logger.metrics_tracker import ExperimentMetricsTracker  # noqa: E402


def test_tracker_csv_schema_auction_decision_and_gather_skip(tmp_path):
    tracker = ExperimentMetricsTracker(
        run_id='auction_seed1',
        algorithm_mode='AUCTION',
        random_seed=1,
        output_dir=str(tmp_path),
    )

    # Box-1 discovered and immediately assigned (skips GATHER -> coalition_wait == 0)
    tracker.on_box_discovered('box_light_1', 1, 2.0, 3.0, 'worker_1', sim_time_sec=10.0)
    tracker.on_bid_request('T1', 'box_light_1', 2.0, 3.0, sim_time_sec=10.01)
    tracker.on_task_assignment('T1', 'box_light_1', 1, c.TaskPhase.DELIVER, ['worker_1'], sim_time_sec=10.05)

    tracker.on_odom('worker_1', 0.0, 0.0, sim_time_sec=10.1)
    tracker.on_odom('worker_1', 1.0, 0.0, sim_time_sec=12.0)
    # Teleport glitch > 2.0m must be ignored, while syncing subsequent valid steps
    tracker.on_odom('worker_1', 10.0, 10.0, sim_time_sec=12.5)
    tracker.on_odom('worker_1', 11.0, 10.0, sim_time_sec=13.0)
    tracker.on_box_completed('box_light_1', sim_time_sec=20.0)

    # Box-2 medium uses GATHER then DELIVER
    tracker.on_box_discovered('box_medium_1', 2, -2.0, 1.0, 'worker_2', sim_time_sec=30.0)
    tracker.on_bid_request('T2', 'box_medium_1', -2.0, 1.0, sim_time_sec=30.02)
    tracker.on_task_assignment(
        'T2', 'box_medium_1', 2, c.TaskPhase.GATHER, ['worker_2', 'worker_3'], sim_time_sec=30.08
    )
    tracker.on_task_assignment(
        'T2', 'box_medium_1', 2, c.TaskPhase.DELIVER, ['worker_2', 'worker_3'], sim_time_sec=40.0
    )
    tracker.on_odom('worker_2', 0.0, 0.0, sim_time_sec=30.1)
    tracker.on_odom('worker_2', 1.5, 0.0, sim_time_sec=35.0)
    tracker.on_odom('worker_3', 0.0, 1.0, sim_time_sec=30.1)
    tracker.on_odom('worker_3', 0.0, 2.5, sim_time_sec=36.0)
    tracker.on_box_completed('box_medium_1', sim_time_sec=55.0)

    csv_path, json_path = tracker.flush()
    assert os.path.isfile(csv_path)
    assert os.path.isfile(json_path)

    with open(csv_path, 'r', encoding='utf-8') as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == list(c.CSV_COLUMNS)
        rows = list(reader)

    assert len(rows) == 2
    r1, r2 = rows
    assert r1['box_id'] == 'box_light_1'
    assert float(r1['coalition_wait_time_sec']) == pytest.approx(0.0, abs=1e-3)
    assert float(r1['decision_time_ms']) == pytest.approx(40.0, abs=0.5)
    assert float(r1['total_distance_traveled_m']) == pytest.approx(2.0, abs=1e-3)
    assert float(r1['total_task_duration_sec']) == pytest.approx(10.0, abs=1e-3)

    assert r2['box_id'] == 'box_medium_1'
    assert r2['assigned_workers'] == 'worker_2;worker_3'
    assert float(r2['coalition_wait_time_sec']) == pytest.approx(10.0, abs=1e-3)
    assert float(r2['total_task_duration_sec']) == pytest.approx(25.0, abs=1e-3)
    assert float(r2['total_distance_traveled_m']) == pytest.approx(3.0, abs=1e-3)
    assert float(r2['decision_time_ms']) == pytest.approx(60.0, abs=0.5)


def test_tracker_fcfs_queue_wait_excluded_and_k2_preemption(tmp_path):
    tracker = ExperimentMetricsTracker(
        run_id='fcfs_seed1',
        algorithm_mode='FCFS',
        random_seed=1,
        output_dir=str(tmp_path),
    )

    # Box-3 sits queued for 8 seconds before dispatch -> decision_time_ms must be 0.0 (not 8000ms)
    tracker.on_box_discovered('box_heavy_1', 3, 4.0, 0.0, 'worker_3', sim_time_sec=10.0)
    tracker.on_task_assignment('T_H1', 'box_heavy_1', 3, c.TaskPhase.GATHER, ['worker_3'], sim_time_sec=18.0)
    tracker.on_odom('worker_3', 1.0, 0.0, sim_time_sec=18.1)
    tracker.on_odom('worker_3', 2.0, 0.0, sim_time_sec=19.0)

    # K2 preempts worker_3 onto urgent Box-1 -> subsequent worker_3 odom must go ONLY to box_light_2
    tracker.on_box_discovered('box_light_2', 1, 3.0, 2.0, 'worker_2', sim_time_sec=20.0)
    tracker.on_task_assignment('T_L2', 'box_light_2', 1, c.TaskPhase.DELIVER, ['worker_3'], sim_time_sec=20.2)
    tracker.on_odom('worker_3', 3.5, 0.0, sim_time_sec=21.0)
    tracker.on_box_completed('box_light_2', sim_time_sec=25.0)

    rows = {r['box_id']: r for r in tracker.build_task_rows()}
    assert float(rows['box_heavy_1']['decision_time_ms']) == pytest.approx(0.0, abs=1e-3)
    assert float(rows['box_heavy_1']['total_distance_traveled_m']) == pytest.approx(1.0, abs=1e-3)
    assert float(rows['box_light_2']['total_distance_traveled_m']) == pytest.approx(1.5, abs=1e-3)
    assert float(rows['box_light_2']['decision_time_ms']) == pytest.approx(200.0, abs=0.5)


def test_tracker_map_coverage_milestones_and_return_home_latch(tmp_path):
    tracker = ExperimentMetricsTracker(
        run_id='auction_seed2',
        algorithm_mode='AUCTION',
        random_seed=2,
        output_dir=str(tmp_path),
        total_box_count=1,
    )

    # Build OccupancyGrid matching c.WAREHOUSE_X_BOUNDS x c.WAREHOUSE_Y_BOUNDS (36m x 24m at 1.0m res)
    w, h = 36, 24
    grid = np.full((h, w), -1, dtype=np.int8)
    grid[:, :31] = 0  # 31 / 36 = 86.11% explored -> hits 50, 75, 85%
    tracker.on_map_update(grid.ravel().tolist(), w, h, 1.0, -18.0, -12.0, sim_time_sec=40.0)

    grid[:, :35] = 0  # 35 / 36 = 97.22% explored -> hits 90, 95%
    tracker.on_map_update(grid.ravel().tolist(), w, h, 1.0, -18.0, -12.0, sim_time_sec=60.0)

    for wid, (sx, sy, _) in c.ROBOT_START_POSITIONS.items():
        tracker.on_worker_status(wid, c.WorkerState.EXPLORING, sx + 4.0, sy, sim_time_sec=40.0)
        tracker.on_worker_status(wid, c.WorkerState.EXPLORING, sx + 4.5, sy, sim_time_sec=45.0)
        tracker.on_worker_status(wid, c.WorkerState.EXPLORING, sx + 5.0, sy, sim_time_sec=50.0)
        tracker.on_worker_status(wid, c.WorkerState.IDLE, sx, sy, sim_time_sec=70.0)

    assert not tracker.all_parked_home
    tracker.on_box_discovered('box_light_1', 1, 0.0, 0.0, 'worker_1', sim_time_sec=41.0)
    tracker.on_task_assignment('T1', 'box_light_1', 1, c.TaskPhase.DELIVER, ['worker_1'], sim_time_sec=41.1)
    assert tracker.on_box_completed('box_light_1', sim_time_sec=50.0)
    assert tracker.on_exploration_complete(True, sim_time_sec=65.0)

    # Trigger park check after exploration_complete
    for wid, (sx, sy, _) in c.ROBOT_START_POSITIONS.items():
        tracker.on_worker_status(wid, c.WorkerState.IDLE, sx + 0.1, sy, sim_time_sec=72.0)

    summary = tracker.build_summary()
    assert summary['final_coverage_pct'] >= 95.0
    assert summary['coverage_milestones_sec']['85'] == 40.0
    assert summary['coverage_milestones_sec']['95'] == 60.0
    assert summary['all_boxes_delivered'] is True
    assert summary['exploration_complete'] is True
    assert summary['all_parked_home'] is True
    # Two 5.0s heartbeats (40->45->50) + one clamped 20s->5.0s gap (50->70) = 15.0s EXPLORING
    assert summary['per_worker_state_time_sec']['worker_1'][c.WorkerState.EXPLORING] == pytest.approx(15.0, abs=0.1)


def test_tracker_merges_visual_discovery_into_physical_box(tmp_path):
    tracker = ExperimentMetricsTracker(
        run_id='auction_vis_seed1',
        algorithm_mode='AUCTION',
        random_seed=1,
        output_dir=str(tmp_path),
    )
    gt = c.get_ground_truth_box_positions(1)
    bx, by, btype = gt['box_medium_3']

    tracker.on_box_discovered('vis_worker_3_001', btype, bx + 0.05, by - 0.03, 'worker_3', sim_time_sec=25.20)
    tracker.on_bid_request('task_001', 'box_medium_3', bx, by, sim_time_sec=25.21)
    tracker.on_task_assignment('task_001', 'box_medium_3', btype, c.TaskPhase.GATHER,
                               ['worker_1', 'worker_3'], sim_time_sec=25.28)
    tracker.on_task_assignment('task_001', 'box_medium_3', btype, c.TaskPhase.DELIVER,
                               ['worker_1', 'worker_3'], sim_time_sec=50.50)
    tracker.on_box_completed('box_medium_3', sim_time_sec=61.0)

    rows = tracker.build_task_rows()
    assert len(rows) == 1
    row = rows[0]
    assert row['box_id'] == 'box_medium_3'
    assert not any(r['box_id'].startswith('vis_') for r in rows)
    assert row['discovery_time_sec'] == pytest.approx(25.20, abs=1e-3)
    assert row['decision_time_ms'] == pytest.approx(70.0, abs=0.5)
    assert row['coalition_wait_time_sec'] == pytest.approx(25.30, abs=1e-3)
    summary = tracker.build_summary()
    assert 'box_medium_3' in summary['box_positions']
    assert 'vis_worker_3_001' not in summary['box_positions']


def _populate_synthetic_run(out_dir: str, mode: str, seed: int, scale: float) -> None:
    rid = f'{mode.lower()}_seed{seed}'
    tracker = ExperimentMetricsTracker(
        run_id=rid,
        algorithm_mode=mode,
        random_seed=seed,
        output_dir=out_dir,
        total_box_count=3,
    )
    boxes = [
        ('box_light_1', 1, -5.0, 0.0, ['worker_1'], 12.0 * scale, 10.0 * scale),
        ('box_medium_1', 2, 0.0, 0.0, ['worker_1', 'worker_2'], 38.0 * scale, 22.0 * scale),
        ('box_heavy_1', 3, 5.0, 0.0, ['worker_1', 'worker_2', 'worker_3'], 70.0 * scale, 30.0 * scale),
    ]
    w, h = 18, 12
    grid = np.full((h, w), -1, dtype=np.int8)
    grid[:, :10] = 0
    tracker.on_map_update(grid.ravel().tolist(), w, h, 2.0, -18.0, -12.0, sim_time_sec=10.0 * scale)
    grid[:, :17] = 0
    tracker.on_map_update(grid.ravel().tolist(), w, h, 2.0, -18.0, -12.0, sim_time_sec=45.0 * scale)

    t = 5.0
    for idx, (bid, btype, bx, by, workers, dist, dur) in enumerate(boxes, start=1):
        tracker.on_box_discovered(bid, btype, bx, by, workers[0], sim_time_sec=t)
        if mode == 'AUCTION':
            tracker.on_bid_request(f'T{idx}', bid, bx, by, sim_time_sec=t + 0.01)
            tracker.on_task_assignment(f'T{idx}', bid, btype, c.TaskPhase.GATHER, workers, sim_time_sec=t + 0.04)
        else:
            tracker.on_task_assignment(f'T{idx}', bid, btype, c.TaskPhase.GATHER, workers, sim_time_sec=t + 0.01)
        if btype >= 2:
            tracker.on_task_assignment(
                f'T{idx}', bid, btype, c.TaskPhase.DELIVER, workers, sim_time_sec=t + 4.0 * scale
            )

        # Simulate odom distance equally split across assigned workers (in < 1.5m steps)
        steps = max(2, int(math.ceil(dist / len(workers))))
        step_dx = dist / (len(workers) * steps)
        for wi, wid in enumerate(workers):
            tracker.on_odom(wid, 0.0, float(wi), sim_time_sec=t + 0.2)
            for s in range(1, steps + 1):
                tracker.on_odom(wid, step_dx * s, float(wi), sim_time_sec=t + 0.2 + 0.1 * s)

        tracker.on_box_completed(bid, sim_time_sec=t + dur)
        t += dur + 2.0

    for wid, (sx, sy, _) in c.ROBOT_START_POSITIONS.items():
        tracker.on_worker_status(wid, c.WorkerState.EXPLORING, sx + 5.0, sy, sim_time_sec=5.0)
        tracker.on_worker_status(wid, c.WorkerState.IDLE, sx, sy, sim_time_sec=t)
    tracker.on_exploration_complete(True, sim_time_sec=t - 1.0)
    for wid, (sx, sy, _) in c.ROBOT_START_POSITIONS.items():
        tracker.on_worker_status(wid, c.WorkerState.IDLE, sx, sy, sim_time_sec=t + 2.0)

    tracker.flush()


def test_analyze_results_paired_and_single_mode(tmp_path):
    paired_dir = str(tmp_path / 'paired')
    for seed in range(1, 6):
        _populate_synthetic_run(paired_dir, 'FCFS', seed, scale=1.25)
        _populate_synthetic_run(paired_dir, 'AUCTION', seed, scale=0.90)

    outputs = analyze_directory(paired_dir)
    for key in ('summary_csv', 'breakdown_csv', 'paired_csv', 'report_md', 'fig1', 'fig2', 'fig3', 'fig4'):
        path = outputs[key]
        assert os.path.isfile(path)
        assert os.path.getsize(path) > 0

    raw_df, summaries = load_experiment_data(paired_dir)
    enriched_df, _ = compute_enriched_tables(raw_df, summaries)
    # Straight-line distance from (-5, 0) to (-15, 0) = 10.0m
    light_fcfs = enriched_df[
        (enriched_df['box_id'] == 'box_light_1') & (enriched_df['algorithm_mode'] == 'FCFS')
    ].iloc[0]
    expected_dh = (15.0 - 10.0) / 15.0
    assert light_fcfs['deadhead_ratio'] == pytest.approx(expected_dh, abs=1e-3)

    report_txt = open(outputs['report_md'], 'r', encoding='utf-8').read()
    assert 'Paired t-test p' in report_txt
    assert 'Deadhead Ratio' in report_txt

    # Single-mode without summary JSON (fallback to ground truth seed positions)
    single_dir = str(tmp_path / 'single')
    _populate_synthetic_run(single_dir, 'AUCTION', 1, scale=1.0)
    os.remove(os.path.join(single_dir, 'auction_seed1_summary.json'))
    single_out = analyze_directory(single_dir)
    assert os.path.isfile(single_out['report_md'])
    assert os.path.isfile(single_out['fig4'])
