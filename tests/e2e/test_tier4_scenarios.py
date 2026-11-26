"""Tier 4 — Real-World Application & Visual Scenarios (6 tests)."""

import math
import sys
import time

import pytest

from tests.e2e.conftest import REPO_ROOT, build_sim_env, import_colony_config
from tests.e2e.helpers.process_manager import build_ros_bash_command
from tests.e2e.helpers.sim_vision_hook import (
    run_sim_vision_capture,
    validate_vision_artifacts,
)
from tests.e2e.helpers.telemetry_checks import (
    check_amcl_vs_gazebo_accuracy,
    check_box_carry_smoothness,
    check_no_sustained_oscillation,
    check_robot_pairwise_distances,
    check_shelf_non_penetration,
    check_tandem_carry_separation,
    check_uprightness,
    check_warehouse_bounds,
)


def _run_headless_mission_and_verify(
    sim_process_factory,
    ros_observer_factory,
    mode: str,
    seed: int,
    log_name: str,
):
    c = import_colony_config()
    gt_boxes = c.get_ground_truth_box_positions(seed=seed)
    runner = str(REPO_ROOT / "run_headless_10box_test.py")

    mgr = sim_process_factory(
        [sys.executable, runner, "--mode", mode, "--seed", str(seed)],
        log_name=log_name,
    )
    # Allow runner's startup cleanup() to finish before starting observer
    time.sleep(3.0)
    obs = ros_observer_factory()

    rc = mgr.wait_for_exit(timeout_sec=520.0)
    assert rc == 0, (
        f"run_headless_10box_test.py ({mode}, seed={seed}) exited {rc}\n"
        + mgr.read_log()[-2000:]
    )
    completed = set(obs.snapshot_completed_box_ids())
    assert completed == set(gt_boxes.keys()), (
        f"Missing boxes: {set(gt_boxes.keys()) - completed}"
    )
    statuses = obs.snapshot_worker_statuses()
    for w in c.WORKER_IDS:
        assert len(statuses[w]) >= 5
    return obs


@pytest.mark.tier4
@pytest.mark.live_sim
def test_scenario_full_10box_mission_fcfs_baseline(
    sim_process_factory, ros_observer_factory
):
    """T4-1: Full 10-box mission via run_headless_10box_test.py (FCFS)."""
    _run_headless_mission_and_verify(
        sim_process_factory,
        ros_observer_factory,
        mode="FCFS",
        seed=1,
        log_name="t4_1_fcfs_seed1.log",
    )


@pytest.mark.tier4
@pytest.mark.live_sim
def test_scenario_full_10box_mission_auction_baseline(
    sim_process_factory, ros_observer_factory
):
    """T4-2: Full 10-box mission via run_headless_10box_test.py (AUCTION)."""
    obs = _run_headless_mission_and_verify(
        sim_process_factory,
        ros_observer_factory,
        mode="AUCTION",
        seed=1,
        log_name="t4_2_auction_seed1.log",
    )
    assert len(obs.snapshot_bid_requests()) >= 1
    assert len(obs.snapshot_bid_responses()) >= 1


@pytest.mark.tier4
@pytest.mark.live_sim
def test_scenario_multi_seed_generalization_sweep(
    sim_process_factory, ros_observer_factory
):
    """T4-3: Multi-seed sweep (seeds 2 & 3 across FCFS + AUCTION)."""
    c = import_colony_config()
    gt_seed1 = c.get_ground_truth_box_positions(seed=1)

    for seed in (2, 3):
        gt_seed = c.get_ground_truth_box_positions(seed=seed)
        for mode in ("FCFS", "AUCTION"):
            obs = _run_headless_mission_and_verify(
                sim_process_factory,
                ros_observer_factory,
                mode=mode,
                seed=seed,
                log_name=f"t4_3_{mode.lower()}_seed{seed}.log",
            )
            matched_seed = 0
            for ev in obs.snapshot_box_discoveries():
                d = ev.payload
                sx, sy, _ = gt_seed[d["box_id"]]
                s1x, s1y, _ = gt_seed1[d["box_id"]]
                if (
                    math.hypot(d["x"] - sx, d["y"] - sy) <= 0.15
                    and math.hypot(d["x"] - s1x, d["y"] - s1y) > 0.25
                ):
                    matched_seed += 1
            assert matched_seed >= 1


@pytest.mark.tier4
@pytest.mark.live_sim
def test_scenario_physics_fidelity_and_motion_fluidity_audit(
    sim_process_factory, ros_observer_factory, repo_root
):
    """T4-4: Full quantitative physics, clipping, & fluidity audit."""
    c = import_colony_config()
    obs = ros_observer_factory()
    cmd = build_ros_bash_command(
        repo_root,
        "ros2 launch colony_bringup system.launch.py headless:=true "
        "use_rviz:=false algorithm_mode:=AUCTION random_seed:=1",
    )
    sim_process_factory(cmd, log_name="t4_4_physics_audit.log")

    assert obs.wait_until(
        lambda: len(set(obs.snapshot_completed_box_ids())) == 10,
        timeout_sec=520.0,
    )
    poses = obs.snapshot_poses()
    odom = obs.snapshot_odom()
    amcl = obs.snapshot_amcl()

    for w in c.WORKER_IDS:
        assert check_warehouse_bounds(poses[w]) == []
        assert check_uprightness(poses[w], max_tilt_rad=0.15) == []
        assert check_shelf_non_penetration(
            poses[w], min_signed_distance=0.0
        ) == []
        assert check_no_sustained_oscillation(odom[w]) == []
        med_err, _pk, amcl_viol = check_amcl_vs_gazebo_accuracy(
            amcl[w], poses[w], max_median_err=0.25, max_peak_err=0.75
        )
        assert med_err < 0.25 and amcl_viol == [], (w, amcl_viol)

    min_d, pair_viol = check_robot_pairwise_distances(
        {w: poses[w] for w in c.WORKER_IDS},
        min_separation=0.22,
        hard_interpenetration=0.13,
    )
    assert min_d >= 0.13, pair_viol

    completed_events = obs.snapshot_box_completed()
    task_assignments = obs.snapshot_task_assignments()
    for comp_ev in completed_events:
        bid = comp_ev.payload["box_id"]
        deliv_ev = next(
            ev for ev in task_assignments
            if ev.payload["box_id"] == bid
            and ev.payload["phase"] == c.TaskPhase.DELIVER
        )
        assert check_warehouse_bounds(poses[bid]) == []
        assert check_shelf_non_penetration(
            poses[bid], min_signed_distance=0.0
        ) == []
        report = check_box_carry_smoothness(
            poses[bid],
            deliver_start_time=deliv_ev.sim_t,
            completed_time=comp_ev.sim_t,
        )
        assert report.passed, (bid, report.violations)
        if len(deliv_ev.payload["assigned_workers"]) >= 2:
            tandem_viol = check_tandem_carry_separation(
                poses,
                carrier_ids=deliv_ev.payload["assigned_workers"],
                deliver_start_time=deliv_ev.sim_t,
                completed_time=comp_ev.sim_t,
            )
            assert tandem_viol == [], (bid, tandem_viol)


@pytest.mark.tier4
@pytest.mark.live_sim
@pytest.mark.sim_vision
def test_scenario_independent_visual_verification_sim_vision(
    sim_process_factory, ros_observer_factory, repo_root, tmp_path
):
    """T4-5: Independent sim-vision capture on DISPLAY=:1 (--no-focus)."""
    c = import_colony_config()
    obs = ros_observer_factory()
    env = build_sim_env(display=":1")

    for mode in ("AUCTION", "FCFS"):
        cmd = build_ros_bash_command(
            repo_root,
            f"ros2 launch colony_bringup system.launch.py headless:=false "
            f"use_rviz:=true algorithm_mode:={mode} random_seed:=1",
        )
        mgr = sim_process_factory(
            cmd, log_name=f"t4_5_{mode.lower()}.log", env=env
        )
        assert obs.wait_until(
            lambda: any(
                ev.payload["phase"] == c.TaskPhase.DELIVER
                for ev in obs.snapshot_task_assignments()
            ),
            timeout_sec=180.0,
        )
        rc, _out, err, video_path, grid_path = run_sim_vision_capture(
            output_dir=tmp_path / f"vision_{mode.lower()}",
            duration=6.0,
            display=":1",
            focus_sim=True,
        )
        assert rc == 0, err
        assert validate_vision_artifacts(video_path, grid_path) is None
        mgr.terminate()
        obs.clear_events()


@pytest.mark.tier4
@pytest.mark.live_sim
def test_scenario_high_contention_deadlock_and_east_staging(
    sim_process_factory, ros_observer_factory, repo_root
):
    """T4-6: High-contention seed=5 workload completes all 10 boxes."""
    obs = ros_observer_factory()
    cmd = build_ros_bash_command(
        repo_root,
        "ros2 launch colony_bringup system.launch.py headless:=true "
        "use_rviz:=false algorithm_mode:=AUCTION random_seed:=5",
    )
    sim_process_factory(cmd, log_name="t4_6_high_contention.log")

    assert obs.wait_until(
        lambda: len(set(obs.snapshot_completed_box_ids())) == 10,
        timeout_sec=520.0,
    )
    poses = obs.snapshot_poses()
    min_d, pair_viol = check_robot_pairwise_distances(
        {w: poses[w] for w in ("worker_1", "worker_2", "worker_3")},
        min_separation=0.22,
        hard_interpenetration=0.13,
    )
    assert min_d >= 0.13, pair_viol
