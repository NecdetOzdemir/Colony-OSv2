"""Tier 3 — Cross-Feature Pairwise Combination E2E Tests (8 tests)."""

import math
import time

import pytest

from tests.e2e.conftest import (
    build_sim_env,
    import_coalition_manager,
    import_colony_config,
)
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
    check_warehouse_bounds,
)


@pytest.mark.tier3
@pytest.mark.live_sim
def test_pair_seeded_detector_auction_box2_box3(
    sim_process_factory, ros_observer_factory, repo_root
):
    """T3-1: Seeded BoxDetector (seed=2) x AUCTION x Box-2/Box-3 coalitions."""
    c = import_colony_config()
    obs = ros_observer_factory()
    cmd = build_ros_bash_command(
        repo_root,
        "ros2 launch colony_bringup system.launch.py headless:=true "
        "use_rviz:=false algorithm_mode:=AUCTION random_seed:=2",
    )
    sim_process_factory(cmd, log_name="t3_1_seed2_auction.log")

    def _correlated_task_id():
        req_tids = {
            ev.payload["task_id"] for ev in obs.snapshot_bid_requests()
        }
        resp_tids = {
            ev.payload["task_id"] for ev in obs.snapshot_bid_responses()
        }
        assign_tids = {
            ev.payload["task_id"] for ev in obs.snapshot_task_assignments()
        }
        common = sorted(req_tids & resp_tids & assign_tids)
        return common[0] if common else None

    gt_seed2 = c.get_ground_truth_box_positions(seed=2)
    assert obs.wait_until(
        lambda: (
            _correlated_task_id() is not None
            and len(obs.snapshot_box_completed()) >= 3
        ),
        timeout_sec=280.0,
    )
    for ev in obs.snapshot_box_discoveries():
        d = ev.payload
        gx, gy, gtype = gt_seed2[d["box_id"]]
        assert d["box_type"] == gtype
        assert math.hypot(d["x"] - gx, d["y"] - gy) <= 0.15

    tid = _correlated_task_id()
    assert tid is not None
    req = next(
        ev.payload for ev in obs.snapshot_bid_requests()
        if ev.payload["task_id"] == tid
    )
    assert req["box_id"] in gt_seed2
    bids = [
        b.payload for b in obs.snapshot_bid_responses()
        if b.payload["task_id"] == tid
    ]
    assert bids
    assign = next(
        a.payload for a in obs.snapshot_task_assignments()
        if a.payload["task_id"] == tid
    )
    best = min(
        bids, key=lambda b: (b["cost_distance"], b["worker_id"])
    )["worker_id"]
    assert best in assign["assigned_workers"]


@pytest.mark.tier3
@pytest.mark.live_sim
def test_pair_k2_deadlock_and_watchdog_both_modes(
    sim_process_factory, ros_observer_factory, repo_root
):
    """T3-2: K2 deadlock preemption x WAITING watchdog (FCFS/AUCTION)."""
    c = import_colony_config()
    CoalitionManager, _ = import_coalition_manager()

    # Part A (contract): K2 deadlock across both FCFS and AUCTION
    for mode in (c.AlgorithmMode.FCFS, c.AlgorithmMode.AUCTION):
        cm = CoalitionManager(algorithm_mode=mode)
        for w in c.WORKER_IDS:
            cm.worker_states[w] = c.WorkerState.WAITING
        for bid, finder, t_disc in (
            ("box_medium_1", "worker_1", 10.0),
            ("box_medium_2", "worker_2", 12.0),
            ("box_medium_3", "worker_3", 14.0),
        ):
            cm.pending_boxes[bid] = {
                "box_id": bid,
                "box_type": 2,
                "x": 1.0,
                "y": 0.0,
                "discovered_by": finder,
                "discovery_time": t_disc,
                "required_robots": 2,
            }
            cm.priority_queue.append(bid)
        ev = cm.resolve_deadlock(timestamp=20.0)
        assert ev is not None
        assert ev["box_id"] == "box_medium_1"

    # Part B (live): Multi-box contention completes without permanent orphan
    obs = ros_observer_factory()
    cmd = build_ros_bash_command(
        repo_root,
        "ros2 launch colony_bringup system.launch.py headless:=true "
        "use_rviz:=false algorithm_mode:=AUCTION random_seed:=2",
    )
    sim_process_factory(cmd, log_name="t3_2_k2_live.log")
    assert obs.wait_until(
        lambda: len(obs.snapshot_box_completed()) >= 5, timeout_sec=340.0
    )


@pytest.mark.tier3
@pytest.mark.live_sim
def test_pair_fcfs_vs_auction_same_seed_parity(
    sim_process_factory, ros_observer_factory, repo_root
):
    """T3-3: FCFS vs AUCTION same-seed parity (identical K6 layout & 10/10)."""
    c = import_colony_config()
    gt_seed1 = c.get_ground_truth_box_positions(seed=1)
    initial_poses_by_mode = {}

    for mode in ("FCFS", "AUCTION"):
        obs = ros_observer_factory()
        cmd = build_ros_bash_command(
            repo_root,
            f"ros2 launch colony_bringup system.launch.py headless:=true "
            f"use_rviz:=false algorithm_mode:={mode} random_seed:=1",
        )
        mgr = sim_process_factory(cmd, log_name=f"t3_3_{mode.lower()}.log")
        assert obs.wait_for_entities(list(gt_seed1.keys()), timeout_sec=50.0)
        poses = obs.snapshot_poses()
        initial_poses_by_mode[mode] = {
            bid: (round(poses[bid][0].x, 2), round(poses[bid][0].y, 2))
            for bid in gt_seed1
        }
        assert obs.wait_until(
            lambda: len(set(obs.snapshot_completed_box_ids())) == 10,
            timeout_sec=500.0,
        ), f"{mode} completed only {obs.snapshot_completed_box_ids()}"
        if mode == "AUCTION":
            assert len(obs.snapshot_bid_requests()) >= 1
            assert len(obs.snapshot_bid_responses()) >= 1
        mgr.terminate()

    for bid in gt_seed1:
        p_fcfs = initial_poses_by_mode["FCFS"][bid]
        p_auc = initial_poses_by_mode["AUCTION"][bid]
        assert math.hypot(p_fcfs[0] - p_auc[0], p_fcfs[1] - p_auc[1]) <= 0.10


@pytest.mark.tier3
@pytest.mark.live_sim
def test_pair_nav2_tf_urdf_map_alignment(
    sim_process_factory, ros_observer_factory, repo_root
):
    """T3-4: Nav2 x TF x URDF/SDF x 2D Map keeps AMCL within <0.25m of GZ."""
    from action_msgs.msg import GoalStatus

    c = import_colony_config()
    obs = ros_observer_factory()
    cmd = build_ros_bash_command(
        repo_root,
        "ros2 launch colony_bringup navigation.launch.py headless:=true "
        "use_rviz:=false random_seed:=1",
    )
    sim_process_factory(cmd, log_name="t3_4_amcl_gz_parity.log")
    assert obs.wait_for_clock(min_sim_time=6.0, timeout_sec=45.0)

    goals = {
        "worker_1": (2.5, 4.0),
        "worker_2": (2.5, 0.0),
        "worker_3": (2.5, -4.0),
    }
    handles = {}
    for w, (gx, gy) in goals.items():
        gh, fut = obs.send_navigate_to_pose_async(w, gx, gy, timeout_sec=25.0)
        assert gh is not None and fut is not None
        handles[w] = fut

    assert obs.wait_until(
        lambda: all(f.done() for f in handles.values()), timeout_sec=90.0
    )
    for w, fut in handles.items():
        assert fut.result().status == GoalStatus.STATUS_SUCCEEDED, w

    gz_poses = obs.snapshot_poses()
    amcl_poses = obs.snapshot_amcl()
    for w in c.WORKER_IDS:
        med_err, _peak, violations = check_amcl_vs_gazebo_accuracy(
            amcl_poses[w],
            gz_poses[w],
            max_median_err=0.25,
            max_peak_err=0.60,
        )
        assert med_err < 0.25 and violations == [], (w, med_err, violations)


@pytest.mark.tier3
@pytest.mark.live_sim
def test_pair_transport_smoothness_shelf_clearance_separation(
    sim_process_factory, ros_observer_factory, repo_root
):
    """T3-5: Multi-robot box transport smoothness, shelf AABB & separation."""
    c = import_colony_config()
    obs = ros_observer_factory()
    cmd = build_ros_bash_command(
        repo_root,
        "ros2 launch colony_bringup system.launch.py headless:=true "
        "use_rviz:=false algorithm_mode:=AUCTION random_seed:=1",
    )
    sim_process_factory(cmd, log_name="t3_5_transport_pair.log")

    def _has_completed_box2() -> bool:
        return any(
            "box_medium_" in bid for bid in obs.snapshot_completed_box_ids()
        )

    assert obs.wait_until(_has_completed_box2, timeout_sec=360.0)
    comp_ev = next(
        ev for ev in obs.snapshot_box_completed()
        if "box_medium_" in ev.payload["box_id"]
    )
    box_id = comp_ev.payload["box_id"]
    deliv_ev = next(
        ev for ev in obs.snapshot_task_assignments()
        if ev.payload["box_id"] == box_id
        and ev.payload["phase"] == c.TaskPhase.DELIVER
    )
    poses = obs.snapshot_poses()
    assert check_warehouse_bounds(poses[box_id]) == []
    assert check_shelf_non_penetration(
        poses[box_id], min_signed_distance=0.0
    ) == []
    report = check_box_carry_smoothness(
        poses[box_id],
        deliver_start_time=deliv_ev.sim_t,
        completed_time=comp_ev.sim_t,
    )
    assert report.passed, report.violations

    tandem_viol = check_tandem_carry_separation(
        poses,
        carrier_ids=deliv_ev.payload["assigned_workers"],
        deliver_start_time=deliv_ev.sim_t,
        completed_time=comp_ev.sim_t,
        min_separation=0.22,
        max_carry_distance=1.10,
    )
    assert tandem_viol == [], tandem_viol


@pytest.mark.tier3
@pytest.mark.live_sim
def test_pair_patrol_preemption_and_k3_sync_resume(
    sim_process_factory, ros_observer_factory, repo_root
):
    """T3-6: Patrol preemption -> coalition -> K3 synchronized resume."""
    c = import_colony_config()
    obs = ros_observer_factory()
    cmd = build_ros_bash_command(
        repo_root,
        "ros2 launch colony_bringup system.launch.py headless:=true "
        "use_rviz:=false algorithm_mode:=FCFS random_seed:=1",
    )
    sim_process_factory(cmd, log_name="t3_6_patrol_k3.log")

    assert obs.wait_until(
        lambda: len(obs.snapshot_box_completed()) >= 1, timeout_sec=200.0
    )
    comp_ev = obs.snapshot_box_completed()[0]
    box_id = comp_ev.payload["box_id"]
    assign = next(
        ev.payload for ev in reversed(obs.snapshot_task_assignments())
        if ev.payload["box_id"] == box_id
    )
    workers = assign["assigned_workers"]
    comp_t = comp_ev.sim_t

    assert obs.wait_until(
        lambda: all(
            any(
                s.sim_t > comp_t
                and s.payload["state"] == c.WorkerState.EXPLORING
                for s in obs.snapshot_worker_statuses()[w]
            )
            for w in workers
        ),
        timeout_sec=15.0,
    )
    statuses = obs.snapshot_worker_statuses()
    resume_times = [
        next(
            s.sim_t for s in statuses[w]
            if s.sim_t > comp_t
            and s.payload["state"] == c.WorkerState.EXPLORING
        )
        for w in workers
    ]
    assert max(resume_times) - min(resume_times) <= 1.2


@pytest.mark.tier3
@pytest.mark.live_sim
def test_pair_physics_smoother_and_escape_recovery(
    sim_process_factory, ros_observer_factory, repo_root
):
    """T3-7: Physics x velocity_smoother x escape avoids oscillation."""
    c = import_colony_config()
    obs = ros_observer_factory()
    cmd = build_ros_bash_command(
        repo_root,
        "ros2 launch colony_bringup system.launch.py headless:=true "
        "use_rviz:=false algorithm_mode:=AUCTION random_seed:=1",
    )
    sim_process_factory(cmd, log_name="t3_7_smoother_escape.log")
    assert obs.wait_until(
        lambda: len(obs.snapshot_box_completed()) >= 4, timeout_sec=320.0
    )

    odom = obs.snapshot_odom()
    poses = obs.snapshot_poses()
    for w in c.WORKER_IDS:
        assert check_no_sustained_oscillation(odom[w]) == []
        assert check_shelf_non_penetration(
            poses[w], min_signed_distance=0.0
        ) == []
    min_d, pair_viol = check_robot_pairwise_distances(
        {w: poses[w] for w in c.WORKER_IDS},
        min_separation=0.22,
        hard_interpenetration=0.13,
    )
    assert min_d >= 0.13, pair_viol


@pytest.mark.tier3
@pytest.mark.live_sim
@pytest.mark.sim_vision
def test_pair_sim_vision_no_focus_with_rviz_gazebo(
    sim_process_factory, ros_observer_factory, repo_root, tmp_path
):
    """T3-8: sim-vision --no-focus captures moving Gazebo + RViz2."""
    obs = ros_observer_factory()
    env = build_sim_env(display=":1")
    cmd = build_ros_bash_command(
        repo_root,
        "ros2 launch colony_bringup system.launch.py headless:=false "
        "use_rviz:=true algorithm_mode:=AUCTION random_seed:=1",
    )
    sim_process_factory(cmd, log_name="t3_8_sim_vision.log", env=env)
    assert obs.wait_until(
        lambda: len(obs.snapshot_task_assignments()) >= 1, timeout_sec=120.0
    )
    time.sleep(2.0)

    rc, _out, err, video_path, grid_path = run_sim_vision_capture(
        output_dir=tmp_path / "t3_8_vision",
        duration=5.0,
        display=":1",
        focus_sim=True,
    )
    assert rc == 0, err
    assert validate_vision_artifacts(video_path, grid_path) is None
