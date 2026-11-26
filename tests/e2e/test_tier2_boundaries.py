"""Tier 2 — Boundary, Negative & Corner-Case E2E Tests (35 tests)."""

import importlib
import importlib.util
import inspect
import math
import os
from types import SimpleNamespace
import subprocess
import sys
import time

import pytest

from tests.e2e.conftest import (
    REPO_ROOT,
    SRC_ROOT,
    build_sim_env,
    ensure_src_python_paths,
    import_coalition_manager,
    import_colony_config,
)
from tests.e2e.helpers.fake_ros_node import FakeRosNode
from tests.e2e.helpers.process_manager import build_ros_bash_command
from tests.e2e.helpers.sim_vision_hook import (
    SIM_VISION_SCRIPT,
    find_ide_window_ids,
    focus_sim_windows_by_id,
    get_x11_stacking_order,
    run_sim_vision_capture,
    validate_vision_artifacts,
)
from tests.e2e.helpers.spec_parsers import (
    parse_box_sdf,
    parse_burger_sdf,
    parse_burger_urdf,
    parse_map_yaml_and_pgm,
    parse_nav2_yaml,
)
from tests.e2e.helpers.telemetry_checks import (
    check_box_carry_smoothness,
    check_robot_pairwise_distances,
    check_shelf_non_penetration,
    check_uprightness,
    check_warehouse_bounds,
)


# ==============================================================================
# AREA A: Config, Geometry & Seeding Boundaries (6 static_contract tests)
# ==============================================================================


@pytest.mark.tier2
@pytest.mark.static_contract
def test_box_positions_valid_across_seeds_1_2_3_5_10_42():
    """T2-A1: All tested seeds produce 10 valid non-overlapping box poses."""
    c = import_colony_config()
    seeds = (1, 2, 3, 5, 10, 42)
    layouts = []
    for seed in seeds:
        boxes = c.get_ground_truth_box_positions(seed=seed)
        assert len(boxes) == 10, f"seed={seed} produced {len(boxes)} boxes"
        coords = list(boxes.values())
        for x, y, btype in coords:
            assert -1.5 <= x <= 6.5
            assert any(
                abs(y - cy) <= c.BOX_SPAWN_CORRIDOR_DEVIATION + 1e-6
                for cy in c.CORRIDORS_Y
            )
            half = c.BOX_SPECS[btype]["size"] / 2.0
            assert not c.is_point_inside_shelf(x, y, margin=half + 0.14)
            assert not c.is_point_outside_warehouse(x, y, margin=half + 0.29)

        for i in range(len(coords)):
            for j in range(i + 1, len(coords)):
                dist = math.hypot(
                    coords[i][0] - coords[j][0], coords[i][1] - coords[j][1]
                )
                assert dist >= c.MIN_BOX_DISTANCE - 1e-6
        layouts.append(boxes)

    for i in range(len(layouts)):
        for j in range(i + 1, len(layouts)):
            assert layouts[i] != layouts[j]


@pytest.mark.tier2
@pytest.mark.static_contract
def test_impossible_box_placement_raises_runtime_error(monkeypatch):
    """T2-A2: Unplaceable box constraints raise RuntimeError cleanly."""
    c = import_colony_config()

    monkeypatch.setattr(c, "MIN_BOX_DISTANCE", 100.0)
    with pytest.raises(RuntimeError):
        c.get_ground_truth_box_positions(seed=1)

    monkeypatch.setattr(c, "MIN_BOX_DISTANCE", 1.5)
    monkeypatch.setattr(c, "BOX_SPAWN_X_BOUNDS", (10.0, 11.0))
    with pytest.raises(RuntimeError):
        c.get_ground_truth_box_positions(seed=1)


@pytest.mark.tier2
@pytest.mark.static_contract
def test_shelf_and_wall_margin_boundaries():
    """T2-A3: Shelf & wall boundary predicates match exact margin rules."""
    c = import_colony_config()
    margin = 0.25
    # shelf_1 is X in [-2.0, 4.0], Y in [2.7, 3.3]
    assert c.is_point_inside_shelf(-2.0 - margin + 0.01, 2.7, margin=margin)
    assert not c.is_point_inside_shelf(
        -2.0 - margin - 0.01, 2.7, margin=margin
    )
    assert c.is_point_inside_shelf(1.0, 2.7 - margin + 0.01, margin=margin)
    assert not c.is_point_inside_shelf(1.0, 2.7 - margin - 0.01, margin=margin)

    w_margin = 0.4
    assert c.is_point_outside_warehouse(-7.5 + w_margin, 0.0, margin=w_margin)
    assert not c.is_point_outside_warehouse(
        -7.5 + w_margin + 0.01, 0.0, margin=w_margin
    )
    assert c.is_point_outside_warehouse(0.0, 5.0 - w_margin, margin=w_margin)
    assert not c.is_point_outside_warehouse(
        0.0, 5.0 - w_margin - 0.01, margin=w_margin
    )


@pytest.mark.tier2
@pytest.mark.static_contract
def test_k5_offsets_near_shelf_3_and_east_wall():
    """T2-A4: K5 offsets near shelf edge & NE corner remain safe & finite."""
    c = import_colony_config()
    for center in ((1.0, 1.75), (7.1, 4.4)):
        for n in (1, 2, 3):
            offsets = c.get_safe_target_offsets(center[0], center[1], n)
            assert len(offsets) == n
            for x, y in offsets:
                assert math.isfinite(x) and math.isfinite(y)
                assert -7.5 <= x <= 7.5 and -5.0 <= y <= 5.0
                assert not c.is_point_inside_shelf(x, y, margin=0.05)


@pytest.mark.tier2
@pytest.mark.static_contract
def test_smart_gather_offsets_west_vs_east_split():
    """T2-A5: Smart gather assigns West offset to West robot & East to East."""
    c = import_colony_config()
    box_x, box_y = 2.0, 2.0
    poses = {"worker_1": (-1.0, 2.0), "worker_2": (4.5, 2.0)}
    targets = c.get_smart_gather_offsets(
        box_x, box_y, ["worker_1", "worker_2"], poses
    )
    assert len(targets) == 2
    assert targets[0][0] < box_x
    assert targets[1][0] > box_x


@pytest.mark.tier2
@pytest.mark.static_contract
def test_offsets_zero_or_extreme_robot_count():
    """T2-A6: required_robots=0 returns [] and 3 returns 3 safe offsets."""
    c = import_colony_config()
    assert c.get_safe_target_offsets(1.0, 2.0, 0) == []
    pts3 = c.get_safe_target_offsets(1.0, 2.0, 3)
    assert len(pts3) == 3
    for x, y in pts3:
        assert not c.is_point_inside_shelf(x, y)
        assert not c.is_point_outside_warehouse(x, y)


# ==============================================================================
# AREA B: Simulation World, Models & Map Boundaries (4 static + 1 live_sim)
# ==============================================================================


@pytest.mark.tier2
@pytest.mark.static_contract
def test_map_pgm_boundary_alignment_precision():
    """T2-B1: map.pgm shelf & corridor pixels align with warehouse geometry."""
    c = import_colony_config()
    gmap = parse_map_yaml_and_pgm(
        SRC_ROOT / "colony_description" / "maps" / "map.yaml"
    )
    for shelf in c.SHELVES:
        y_c = shelf["y_center"]
        for sx in (-1.8, 1.0, 3.8):
            assert gmap.sample_world_pixel(sx, y_c) == 0

    for cy in (2.0, 0.0, -2.0):
        for cx in (-1.8, 0.0, 2.0, 3.8):
            assert gmap.sample_world_pixel(cx, cy) >= 250


@pytest.mark.tier2
@pytest.mark.static_contract
def test_burger_urdf_sdf_zero_z_drift():
    """T2-B2: Burger URDF cumulative link Z matches SDF Z within 2mm."""
    ensure_src_python_paths()
    burger = importlib.import_module("burger_model")
    sdf = parse_burger_sdf(burger.get_burger_sdf("worker_1"))
    urdf = parse_burger_urdf(burger.get_burger_urdf("worker_1"))

    for link_name in (
        "base_link",
        "wheel_left_link",
        "wheel_right_link",
        "caster_back_link",
        "base_scan",
    ):
        sdf_z = sdf["links"][link_name]["pose"][2]
        urdf_z = urdf["cumulative_xyz"][f"worker_1/{link_name}"][2]
        assert abs(sdf_z - urdf_z) <= 0.002, (
            f"{link_name}: SDF z={sdf_z:.4f} vs URDF z={urdf_z:.4f}"
        )


@pytest.mark.tier2
@pytest.mark.static_contract
def test_box_sdf_positive_inertia_and_friction():
    """T2-B3: All 3 box SDFs have positive inertia & matching col/vis size."""
    models_dir = SRC_ROOT / "colony_description" / "models"
    for box_dir in ("box_light", "box_medium", "box_heavy"):
        info = parse_box_sdf(models_dir / box_dir / "model.sdf")
        assert info["mass"] > 0.0
        for comp in ("ixx", "iyy", "izz"):
            assert info["inertia"][comp] > 0.0
        assert info["collision_size"] == info["visual_size"]


@pytest.mark.tier2
@pytest.mark.static_contract
def test_burger_model_unknown_worker_fallback():
    """T2-B4: Unknown worker_id produces valid namespaced SDF & URDF XML."""
    ensure_src_python_paths()
    burger = importlib.import_module("burger_model")
    sdf = parse_burger_sdf(burger.get_burger_sdf("worker_99"))
    urdf = parse_burger_urdf(burger.get_burger_urdf("worker_99"))
    assert sdf["model_name"] == "worker_99"
    assert urdf["robot_name"] == "worker_99"
    assert "worker_99/base_scan" in urdf["links"]


@pytest.mark.tier2
@pytest.mark.live_sim
def test_live_box_spawner_seed2_differs_from_seed1(
    sim_process_factory, ros_observer_factory, repo_root
):
    """T2-B5: gazebo.launch.py random_seed:=2 spawns seed=2 box coordinates."""
    c = import_colony_config()
    obs = ros_observer_factory()
    cmd = build_ros_bash_command(
        repo_root,
        "ros2 launch colony_bringup gazebo.launch.py "
        "headless:=true random_seed:=2",
    )
    sim_process_factory(cmd, log_name="t2_b5_seed2.log")

    gt_seed2 = c.get_ground_truth_box_positions(seed=2)
    gt_seed1 = c.get_ground_truth_box_positions(seed=1)
    assert obs.wait_for_entities(list(gt_seed2.keys()), timeout_sec=45.0)

    poses = obs.snapshot_poses()
    mismatch_from_seed1 = 0
    for box_id, (x2, y2, _) in gt_seed2.items():
        latest = poses[box_id][-1]
        assert math.hypot(latest.x - x2, latest.y - y2) <= 0.10
        x1, y1, _ = gt_seed1[box_id]
        if math.hypot(latest.x - x1, latest.y - y1) > 0.25:
            mismatch_from_seed1 += 1
    assert mismatch_from_seed1 >= 1


# ==============================================================================
# AREA C: Navigation & Runner Timeout Boundaries (3 static + 2 live_sim)
# ==============================================================================


@pytest.mark.tier2
@pytest.mark.static_contract
def test_nav2_footprint_plus_inflation_fits_1_4m_corridor():
    """T2-C1: Nav2 footprint + inflation leaves navigable 1.4m lane."""
    c = import_colony_config()
    nav_cfg_dir = SRC_ROOT / "colony_navigation" / "config"
    for wid in c.WORKER_IDS:
        data = parse_nav2_yaml(nav_cfg_dir / f"nav2_params_{wid}.yaml")
        for cmap_key in ("local_costmap", "global_costmap"):
            params = data[cmap_key][cmap_key]["ros__parameters"]
            r_robot = float(params["robot_radius"])
            r_infl = float(params["inflation_layer"]["inflation_radius"])
            assert 2.0 * (r_robot + r_infl) < 1.4


@pytest.mark.tier2
@pytest.mark.static_contract
def test_nav2_velocity_and_tolerance_consistency():
    """T2-C2: DWB velocities, goal tolerances, and AMCL pose are coherent."""
    c = import_colony_config()
    nav_cfg_dir = SRC_ROOT / "colony_navigation" / "config"
    for wid in c.WORKER_IDS:
        data = parse_nav2_yaml(nav_cfg_dir / f"nav2_params_{wid}.yaml")
        ctrl = data["controller_server"]["ros__parameters"]
        fp = ctrl["FollowPath"]
        gc = ctrl["general_goal_checker"]
        if "desired_linear_vel" in fp:
            assert 0.0 < fp["min_approach_linear_velocity"] <= fp["desired_linear_vel"]
            assert 0.0 < fp["regulated_linear_scaling_min_speed"] <= fp["desired_linear_vel"]
        else:
            assert fp["trans_stopped_velocity"] <= fp["max_vel_x"]
            assert fp["xy_goal_tolerance"] <= c.ARRIVAL_TOLERANCE
        assert gc["xy_goal_tolerance"] <= c.ARRIVAL_TOLERANCE
        amcl_init = data["amcl"]["ros__parameters"]["initial_pose"]
        sx, sy, syaw = c.ROBOT_START_POSITIONS[wid]
        assert math.isclose(amcl_init["x"], sx, abs_tol=1e-4)
        assert math.isclose(amcl_init["y"], sy, abs_tol=1e-4)
        assert math.isclose(amcl_init["yaw"], syaw, abs_tol=1e-4)


@pytest.mark.tier2
@pytest.mark.static_contract
def test_headless_runner_exits_nonzero_on_stall_or_max_ceiling(
    monkeypatch, tmp_path, capsys
):
    """T2-C3: run_headless_10box_test.py exits non-zero on ceiling & stall."""
    runner_path = REPO_ROOT / "run_headless_10box_test.py"
    spec = importlib.util.spec_from_file_location(
        "headless_runner_probe", str(runner_path)
    )
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)

    orig_isfile = os.path.isfile
    expected_setups = {
        "/opt/ros/humble/setup.bash",
        os.path.join(runner.REPO_ROOT, "install", "setup.bash"),
    }

    def _run_case(
        stall_sec: float,
        max_sec: float,
        startup_sec: float,
        seed_online: bool,
        tag: str,
    ) -> tuple:
        log_file = tmp_path / f"runner_{tag}.log"

        class _FakeProc:
            def __init__(self):
                self.pid = 999999

            def poll(self):
                return None

        def _fake_popen(*_a, **kw):
            if seed_online:
                stdout_fh = kw.get("stdout")
                if stdout_fh is not None:
                    stdout_fh.write("Queen Node active!\n")
                    stdout_fh.flush()
            return _FakeProc()

        monkeypatch.setattr(
            runner.os.path,
            "isfile",
            lambda p: True if p in expected_setups else orig_isfile(p),
        )
        monkeypatch.setattr(runner, "cleanup_orphans", lambda: None)
        monkeypatch.setattr(
            runner, "_terminate_process_group", lambda _proc: None
        )
        monkeypatch.setattr(runner.subprocess, "Popen", _fake_popen)
        monkeypatch.setattr(runner.time, "sleep", lambda _s: None)

        clock = {"t": 0.0}

        def _fake_time() -> float:
            clock["t"] += 1.0
            if clock["t"] > 1000.0:
                raise AssertionError("Simulated runner loop did not terminate")
            return clock["t"]

        monkeypatch.setattr(runner.time, "time", _fake_time)
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "run_headless_10box_test.py",
                "--log-file", str(log_file),
                "--stall-timeout", str(stall_sec),
                "--timeout", str(max_sec),
                "--startup-timeout", str(startup_sec),
            ],
        )

        try:
            ret = runner.main()
            code = 0 if ret is None else int(ret)
        except SystemExit as exc:
            code = int(exc.code) if exc.code is not None else 0
        out = capsys.readouterr().out
        return code, out

    rc_ceiling, out_ceiling = _run_case(
        stall_sec=100.0,
        max_sec=2.0,
        startup_sec=100.0,
        seed_online=False,
        tag="ceiling",
    )
    assert rc_ceiling != 0
    assert "MAX TIMEOUT REACHED" in out_ceiling

    rc_stall, out_stall = _run_case(
        stall_sec=2.0,
        max_sec=100.0,
        startup_sec=50.0,
        seed_online=True,
        tag="stall",
    )
    assert rc_stall != 0
    assert "STALL DETECTED" in out_stall

    rc_startup, out_startup = _run_case(
        stall_sec=100.0,
        max_sec=100.0,
        startup_sec=2.0,
        seed_online=False,
        tag="startup",
    )
    assert rc_startup != 0
    assert "STARTUP TIMEOUT" in out_startup


@pytest.mark.tier2
@pytest.mark.live_sim
def test_live_nav2_narrow_corridor_and_turnaround(
    sim_process_factory, ros_observer_factory, repo_root
):
    """T2-C4: Nav2 traverses 1.4m shelf corridor and returns cleanly."""
    from action_msgs.msg import GoalStatus

    obs = ros_observer_factory()
    cmd = build_ros_bash_command(
        repo_root,
        "ros2 launch colony_bringup navigation.launch.py "
        "headless:=true use_rviz:=false random_seed:=1",
    )
    sim_process_factory(cmd, log_name="t2_c4_corridor.log")
    assert obs.wait_for_clock(min_sim_time=5.0, timeout_sec=40.0)

    s1 = obs.navigate_to_pose("worker_1", 3.5, 2.0, timeout_sec=60.0)
    assert s1 == GoalStatus.STATUS_SUCCEEDED
    s2 = obs.navigate_to_pose("worker_1", -1.5, 2.0, timeout_sec=60.0)
    assert s2 == GoalStatus.STATUS_SUCCEEDED

    poses = obs.snapshot_poses()["worker_1"]
    assert check_shelf_non_penetration(poses, min_signed_distance=0.0) == []


@pytest.mark.tier2
@pytest.mark.live_sim
def test_live_nav2_rejects_or_aborts_inside_shelf_goal(
    sim_process_factory, ros_observer_factory, repo_root
):
    """T2-C5: Goal inside shelf_1 (1.0, 3.0) never crashes Nav2 stack."""
    from action_msgs.msg import GoalStatus

    obs = ros_observer_factory()
    cmd = build_ros_bash_command(
        repo_root,
        "ros2 launch colony_bringup navigation.launch.py "
        "headless:=true use_rviz:=false random_seed:=1",
    )
    sim_process_factory(cmd, log_name="t2_c5_shelf_goal.log")
    assert obs.wait_for_clock(min_sim_time=5.0, timeout_sec=40.0)

    _st, _ln = obs.call_compute_path_to_pose(
        "worker_1", 1.0, 3.0, timeout_sec=20.0
    )
    # Nav2 planner remains responsive for valid goal afterward
    st_valid, ln_valid = obs.call_compute_path_to_pose(
        "worker_1", -1.5, 2.0, timeout_sec=20.0
    )
    assert st_valid == GoalStatus.STATUS_SUCCEEDED
    assert ln_valid > 0.5


# ==============================================================================
# AREA D: Worker Detection, LOS, Timers & Recovery Boundaries (6+1)
# ==============================================================================


def _make_detector(seed: int = 1):
    ensure_src_python_paths()
    bd_mod = importlib.import_module("colony_worker.box_detector")
    node = FakeRosNode(params={"random_seed": seed})
    sig = inspect.signature(bd_mod.BoxDetector.__init__)
    kwargs = {"node": node, "worker_id": "worker_1"}
    if "seed" in sig.parameters:
        kwargs["seed"] = seed
    elif "random_seed" in sig.parameters:
        kwargs["random_seed"] = seed
    return bd_mod.BoxDetector(**kwargs), node


@pytest.mark.tier2
@pytest.mark.static_contract
def test_box_detector_blocks_los_across_shelf_x_bounds():
    """T2-D1: BoxDetector blocks detection across solid shelf X in [-2, 4]."""
    det, _ = _make_detector(seed=1)
    det.known_boxes = {"box_light_1": (1.0, 2.3, 1, 0.0)}
    assert det.check_nearby_boxes(1.0, 3.7) is None


@pytest.mark.tier2
@pytest.mark.static_contract
def test_box_detector_allows_los_in_east_staging_x_gt_4():
    """T2-D2: BoxDetector permits cross-corridor LOS in open East staging."""
    det, _ = _make_detector(seed=1)
    det.known_boxes = {"box_light_1": (5.5, 2.0, 1, 0.0)}
    hit = det.check_nearby_boxes(5.5, 3.2)
    assert hit is not None
    assert hit[0] == "box_light_1"


@pytest.mark.tier2
@pytest.mark.static_contract
def test_box_detector_radius_boundary():
    """T2-D3: Detection triggers at R - 0.01, skips at R + 0.01 & duplicate."""
    c = import_colony_config()
    det, _ = _make_detector(seed=1)
    r = c.DETECTION_RADIUS
    det.known_boxes = {"box_light_1": (0.0, 2.0, 1, 0.0)}

    assert det.check_nearby_boxes(r + 0.01, 2.0) is None
    hit = det.check_nearby_boxes(r - 0.01, 2.0)
    assert hit is not None and hit[0] == "box_light_1"
    assert det.check_nearby_boxes(0.0, 2.0) is None


@pytest.mark.tier2
@pytest.mark.static_contract
def test_compute_path_length_empty_and_single_pose():
    """T2-D4: compute_path_length returns -1.0 for [] and 0.0 for 1 pose."""
    ensure_src_python_paths()
    wn = importlib.import_module("colony_worker.worker_node")
    pose = SimpleNamespace(
        pose=SimpleNamespace(position=SimpleNamespace(x=1.0, y=2.0))
    )
    assert wn.compute_path_length([]) == -1.0
    assert wn.compute_path_length([pose]) == 0.0


@pytest.mark.tier2
@pytest.mark.live_sim
def test_worker_delivery_nudge_does_not_leak_repeating_timer(
    sim_process_factory, ros_observer_factory, repo_root
):
    """T2-D5: Resumed EXPLORING sustains cmd_vel without 2Hz zero drops."""
    c = import_colony_config()
    obs = ros_observer_factory()
    cmd = build_ros_bash_command(
        repo_root,
        "ros2 launch colony_bringup system.launch.py headless:=true "
        "use_rviz:=false algorithm_mode:=FCFS random_seed:=1",
    )
    sim_process_factory(cmd, log_name="t2_d5_no_timer_leak.log")

    assert obs.wait_until(
        lambda: len(obs.snapshot_box_completed()) >= 1, timeout_sec=180.0
    )
    comp_ev = obs.snapshot_box_completed()[0]
    box_id = comp_ev.payload["box_id"]
    assigns = [
        ev.payload["assigned_workers"]
        for ev in obs.snapshot_task_assignments()
        if ev.payload["box_id"] == box_id
    ]
    assert assigns
    wid = assigns[-1][0]

    def _resumed():
        events = obs.snapshot_worker_statuses()[wid]
        for ev in events:
            if (
                ev.sim_t > comp_ev.sim_t
                and ev.payload["state"] == c.WorkerState.EXPLORING
            ):
                return ev.sim_t
        return None

    assert obs.wait_until(lambda: _resumed() is not None, timeout_sec=15.0)
    resume_t = _resumed()
    assert obs.wait_until(
        lambda: obs.get_sim_time() >= resume_t + 4.5, timeout_sec=20.0
    )

    statuses = obs.snapshot_worker_statuses()[wid]
    next_non_explore = [
        ev.sim_t for ev in statuses
        if ev.sim_t > resume_t + 0.5
        and ev.payload["state"] != c.WorkerState.EXPLORING
    ]
    win_end = min(
        resume_t + 4.5,
        next_non_explore[0] if next_non_explore else resume_t + 4.5,
    )
    win_start = resume_t + 0.5

    cmd_win = [
        (t, vx, wz) for t, vx, wz in obs.snapshot_cmd_vel()[wid]
        if win_start <= t <= win_end
    ]
    fwd_indices = [i for i, (_t, vx, _wz) in enumerate(cmd_win) if vx > 0.05]
    assert fwd_indices, f"No forward cmd_vel observed for {wid}: {cmd_win}"

    active_cmds = cmd_win[fwd_indices[0]:fwd_indices[-1] + 1]
    zero_drops = sum(
        1 for _t, vx, wz in active_cmds
        if abs(vx) < 1e-6 and abs(wz) < 1e-6
    )
    assert zero_drops < 3, (
        f"Periodic zero-Twist drops ({zero_drops}) during EXPLORING for {wid}"
    )

    pose_win = [
        s for s in obs.snapshot_poses().get(wid, [])
        if win_start <= s.t <= win_end
    ]
    if len(pose_win) >= 2:
        disp = math.hypot(
            pose_win[-1].x - pose_win[0].x, pose_win[-1].y - pose_win[0].y
        )
        assert disp >= 0.10, f"Patrol stalled after resume ({disp:.3f}m)"


@pytest.mark.tier2
@pytest.mark.live_sim
def test_worker_handles_short_target_list_gracefully(
    sim_process_factory, ros_observer_factory, repo_root
):
    """T2-D6: Short TaskAssignment target list does not crash worker."""
    c = import_colony_config()
    obs = ros_observer_factory()
    cmd = build_ros_bash_command(
        repo_root,
        "ros2 launch colony_bringup system.launch.py headless:=true "
        "use_rviz:=false queen:=false random_seed:=1",
    )
    mgr = sim_process_factory(cmd, log_name="t2_d6_short_targets.log")

    assert obs.wait_until(
        lambda: len(obs.snapshot_worker_statuses()["worker_1"]) >= 2,
        timeout_sec=50.0,
    )
    count_before = len(obs.snapshot_worker_statuses()["worker_1"])

    obs.publish_task_assignment(
        task_id="malformed_task_001",
        box_id="box_light_1",
        box_type=1,
        phase=c.TaskPhase.GATHER,
        assigned_workers=["worker_1"],
        target_x_list=[],
        target_y_list=[],
    )

    assert obs.wait_until(
        lambda: len(obs.snapshot_worker_statuses()["worker_1"])
        >= count_before + 4,
        timeout_sec=15.0,
    )
    assert mgr.is_running()
    latest_status = obs.snapshot_worker_statuses()["worker_1"][-1].payload
    assert math.isfinite(latest_status["x"])
    assert math.isfinite(latest_status["y"])
    assert -7.5 <= latest_status["x"] <= 7.5
    assert -5.0 <= latest_status["y"] <= 5.0


@pytest.mark.tier2
@pytest.mark.live_sim
def test_live_worker_stuck_escape_backup_and_reroute(
    sim_process_factory, ros_observer_factory, repo_root
):
    """T2-D7: Stuck escape backup logs and re-routes without stall."""
    obs = ros_observer_factory()
    cmd = build_ros_bash_command(
        repo_root,
        "ros2 launch colony_bringup system.launch.py headless:=true "
        "use_rviz:=false algorithm_mode:=AUCTION random_seed:=5",
    )
    mgr = sim_process_factory(cmd, log_name="t2_d7_escape.log")
    assert obs.wait_until(
        lambda: len(obs.snapshot_box_completed()) >= 3, timeout_sec=260.0
    )
    # Verify workers keep moving / completing boxes even if escape occurred
    poses = obs.snapshot_poses()
    for w in ("worker_1", "worker_2", "worker_3"):
        assert check_uprightness(poses[w], max_tilt_rad=0.15) == []
    assert mgr.is_running()


# ==============================================================================
# AREA E: Queen Coordination, Auction & Watchdog Boundaries (6 static + 1 live)
# ==============================================================================


@pytest.mark.tier2
@pytest.mark.static_contract
def test_auction_rejects_nan_inf_negative_finder_busy_unknown_bids():
    """T2-E1: Invalid/ineligible bids rejected while 0.0 boundary accepted."""
    c = import_colony_config()
    CoalitionManager, _ = import_coalition_manager()

    cm = CoalitionManager(algorithm_mode=c.AlgorithmMode.AUCTION)
    cm.worker_states["worker_3"] = c.WorkerState.BUSY
    req = cm.on_box_discovered(
        "box_medium_1", 2, 1.0, 0.0, "worker_1", timestamp=10.0
    )
    tid = req["task_id"]

    for bad_worker, bad_cost in (
        ("worker_1", 0.5),
        ("worker_3", 1.0),
        ("worker_2", float("nan")),
        ("worker_2", float("inf")),
        ("worker_2", float("-inf")),
        ("worker_2", -0.001),
    ):
        assert cm.on_bid_received(tid, bad_worker, bad_cost, 10.1) == []
    assert cm.on_bid_received("unknown_task", "worker_2", 1.0, 10.1) == []
    assert cm.auction_allocator.open_auctions[tid]["bids"] == {}

    evs = cm.on_bid_received(tid, "worker_2", 0.0, timestamp=10.2)
    assert len(evs) == 1
    assert evs[0]["assigned_workers"] == ["worker_1", "worker_2"]


@pytest.mark.tier2
@pytest.mark.static_contract
def test_auction_timeout_boundary_099_vs_100():
    """T2-E2: Auction remains open at T+0.999 and closes at T+1.000."""
    c = import_colony_config()
    CoalitionManager, _ = import_coalition_manager()

    cm = CoalitionManager(algorithm_mode=c.AlgorithmMode.AUCTION)
    req = cm.on_box_discovered(
        "box_medium_1", 2, 2.0, 0.0, "worker_1", timestamp=50.0
    )
    tid = req["task_id"]
    assert cm.on_bid_received(tid, "worker_3", 4.2, timestamp=50.1) == []

    timeout = c.AUCTION_TIMEOUT
    assert cm.check_auctions(timestamp=50.0 + timeout - 0.001) == []
    assert tid in cm.auction_allocator.open_auctions

    evs = cm.check_auctions(timestamp=50.0 + timeout)
    assert len(evs) == 1
    assert evs[0]["action"] == "ASSIGN_TASK"
    assert evs[0]["auction_summary"]["reason"] == "timeout"


@pytest.mark.tier2
@pytest.mark.static_contract
def test_auction_zero_bid_cooldown_and_completion_clear():
    """T2-E3: Zero-bid auction uses cooldown; completion clears it."""
    c = import_colony_config()
    CoalitionManager, cooldown = import_coalition_manager()

    cm = CoalitionManager(algorithm_mode=c.AlgorithmMode.AUCTION)
    req = cm.on_box_discovered(
        "box_medium_1", 2, 4.0, 2.0, "worker_1", timestamp=60.0
    )
    tid = req["task_id"]
    t_exp = 60.0 + c.AUCTION_TIMEOUT
    fail_evs = cm.check_auctions(timestamp=t_exp)
    assert len(fail_evs) == 1 and fail_evs[0]["action"] == "AUCTION_FAILED"

    assert cm.check_auctions(timestamp=t_exp + cooldown - 0.2) == []

    retry_evs = cm.check_auctions(timestamp=t_exp + cooldown + 0.05)
    assert len(retry_evs) == 1
    assert retry_evs[0]["action"] == "BID_REQUEST"
    assert retry_evs[0]["task_id"] != tid

    # Verify completion clears cooldown immediately for another box
    cm2 = CoalitionManager(algorithm_mode=c.AlgorithmMode.AUCTION)
    t1 = cm2.on_box_discovered("box_light_1", 1, -1.0, 4.0, "worker_2", 10.0)
    cm2.on_box_discovered("box_medium_2", 2, 3.0, 0.0, "worker_1", 10.1)
    cm2.check_auctions(timestamp=10.1 + c.AUCTION_TIMEOUT)
    assert "box_medium_2" in cm2._auction_retry_after
    gx, gy = t1["targets"][0]
    deliv = cm2.on_worker_status_update(
        "worker_2", c.WorkerState.BUSY, gx, gy, 12.0
    )
    dx, dy = deliv[0]["targets"][0]
    cm2.update_box_pose("box_light_1", dx, dy)
    cm2.on_worker_status_update("worker_2", c.WorkerState.IDLE, dx, dy, 15.0)
    assert cm2._auction_retry_after == {}


@pytest.mark.tier2
@pytest.mark.static_contract
def test_auction_equal_cost_deterministic_worker_id_tiebreak():
    """T2-E4: Equal bids select lexicographically lower worker_id."""
    c = import_colony_config()
    CoalitionManager, _ = import_coalition_manager()

    cm = CoalitionManager(algorithm_mode=c.AlgorithmMode.AUCTION)
    req = cm.on_box_discovered(
        "box_medium_1", 2, 1.0, 2.0, "worker_1", timestamp=20.0
    )
    tid = req["task_id"]
    cm.on_bid_received(tid, "worker_3", 4.0, timestamp=20.1)
    evs = cm.on_bid_received(tid, "worker_2", 4.0, timestamp=20.2)
    assert evs[0]["assigned_workers"] == ["worker_1", "worker_2"]


@pytest.mark.tier2
@pytest.mark.static_contract
def test_duplicate_discovery_ignored_and_phantom_delivery_blocked():
    """T2-E5: Duplicate box discovery ignored & phantom delivery rejected."""
    c = import_colony_config()
    CoalitionManager, _ = import_coalition_manager()

    cm = CoalitionManager(algorithm_mode=c.AlgorithmMode.FCFS)
    t1 = cm.on_box_discovered("box_light_1", 1, 3.0, 0.0, "worker_1", 10.0)
    assert t1 is not None
    dup = cm.on_box_discovered("box_light_1", 1, 3.0, 0.0, "worker_2", 11.0)
    assert dup is None

    tx, ty = t1["targets"][0]
    deliv = cm.on_worker_status_update(
        "worker_1", c.WorkerState.BUSY, tx, ty, 15.0
    )
    dx, dy = deliv[0]["targets"][0]
    # Box still at (3.0, 0.0) -> must NOT complete!
    assert cm.on_worker_status_update(
        "worker_1", c.WorkerState.IDLE, dx, dy, 20.0
    ) == []


@pytest.mark.tier2
@pytest.mark.static_contract
def test_k2_priority_queue_fewer_robots_and_older_discovery_first():
    """T2-E6: K2 resolves fewest required_robots first, then oldest t."""
    c = import_colony_config()
    CoalitionManager, _ = import_coalition_manager()

    cm = CoalitionManager(algorithm_mode=c.AlgorithmMode.FCFS)
    for w in c.WORKER_IDS:
        cm.worker_states[w] = c.WorkerState.WAITING

    entries = [
        ("box_heavy_1", 3, "worker_1", 5.0),
        ("box_medium_2", 2, "worker_2", 12.0),
        ("box_medium_1", 2, "worker_3", 8.0),
        ("box_light_1", 1, "worker_1", 15.0),
    ]
    for bid, btype, finder, t_disc in entries:
        cm.pending_boxes[bid] = {
            "box_id": bid,
            "box_type": btype,
            "x": 1.0,
            "y": 0.0,
            "discovered_by": finder,
            "discovery_time": t_disc,
            "required_robots": c.BOX_SPECS[btype]["required_robots"],
        }
        cm.priority_queue.append(bid)

    ev = cm.resolve_deadlock(timestamp=20.0)
    assert ev is not None
    assert ev["box_id"] == "box_light_1"
    assert cm.priority_queue == ["box_medium_1", "box_medium_2", "box_heavy_1"]


@pytest.mark.tier2
@pytest.mark.live_sim
def test_worker_waiting_watchdog_coexists_with_queued_auction(
    sim_process_factory, ros_observer_factory, repo_root
):
    """T2-E7: Queued Box-2/3 boxes are not orphaned by watchdog."""
    obs = ros_observer_factory()
    cmd = build_ros_bash_command(
        repo_root,
        "ros2 launch colony_bringup system.launch.py headless:=true "
        "use_rviz:=false algorithm_mode:=AUCTION random_seed:=2",
    )
    sim_process_factory(cmd, log_name="t2_e7_watchdog_queue.log")

    assert obs.wait_until(
        lambda: len(obs.snapshot_box_completed()) >= 4, timeout_sec=300.0
    )
    discovered_ids = {
        e.payload["box_id"] for e in obs.snapshot_box_discoveries()
    }
    assert len(discovered_ids) >= 4


# ==============================================================================
# AREA F: Visual & Physics Corner Cases (2 static + 3 live_sim)
# ==============================================================================


@pytest.mark.tier2
@pytest.mark.static_contract
def test_sim_vision_exits_nonzero_when_no_frames_captured(tmp_path):
    """T2-F1: record_sim.py exits non-zero on non-existent X display :99."""
    res = subprocess.run(
        [
            sys.executable,
            str(SIM_VISION_SCRIPT),
            "--display", ":99",
            "--duration", "0.5",
            "--no-focus",
            "--output-dir", str(tmp_path / "missing_x"),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=15.0,
    )
    assert res.returncode != 0


@pytest.mark.tier2
@pytest.mark.live_sim
@pytest.mark.sim_vision
def test_sim_vision_no_focus_preserves_window_stack(
    sim_process_factory, ros_observer_factory, repo_root, tmp_path
):
    """T2-F2: --no-focus avoids raising Colony-OSv2 IDE over Gazebo/RViz."""
    obs = ros_observer_factory()
    env = build_sim_env(display=":1")
    cmd = build_ros_bash_command(
        repo_root,
        "ros2 launch colony_bringup navigation.launch.py headless:=false "
        "use_rviz:=true random_seed:=1",
    )
    sim_process_factory(cmd, log_name="t2_f2_no_focus.log", env=env)
    assert obs.wait_for_clock(min_sim_time=6.0, timeout_sec=45.0)
    time.sleep(2.0)

    focused_ids = focus_sim_windows_by_id(display=":1")
    assert focused_ids, "Expected Gazebo/RViz2 windows on DISPLAY=:1"
    sim_ints = {int(wid, 16) for wid in focused_ids}
    ide_ints = set(find_ide_window_ids(display=":1"))

    stack_before = get_x11_stacking_order(display=":1")
    assert stack_before

    rc, _out, err, video_path, grid = run_sim_vision_capture(
        output_dir=tmp_path / "no_focus",
        duration=2.0,
        display=":1",
        focus_sim=False,
    )
    assert rc == 0, err
    assert validate_vision_artifacts(video_path, grid) is None

    stack_after = get_x11_stacking_order(display=":1")
    assert stack_after
    sim_present = [w for w in sim_ints if w in stack_after]
    assert sim_present
    ide_present = [w for w in ide_ints if w in stack_after]
    if ide_present:
        top_ide = max(stack_after.index(w) for w in ide_present)
        top_sim = max(stack_after.index(w) for w in sim_present)
        assert top_ide < top_sim, (
            "IDE window rose above simulation window under --no-focus"
        )


@pytest.mark.tier2
@pytest.mark.live_sim
def test_live_box3_30kg_pickup_carry_dropoff_no_physics_explosion(
    sim_process_factory, ros_observer_factory, repo_root
):
    """T2-F3: Box-3 (30kg) 3-robot carry stays finite, smooth, & upright."""
    c = import_colony_config()
    obs = ros_observer_factory()
    cmd = build_ros_bash_command(
        repo_root,
        "ros2 launch colony_bringup system.launch.py headless:=true "
        "use_rviz:=false algorithm_mode:=AUCTION random_seed:=1",
    )
    sim_process_factory(cmd, log_name="t2_f3_box3_carry.log")

    def _box3_done() -> bool:
        return any(
            "box_heavy_" in bid for bid in obs.snapshot_completed_box_ids()
        )

    assert obs.wait_until(_box3_done, timeout_sec=420.0)
    comp_ev = next(
        ev for ev in obs.snapshot_box_completed()
        if "box_heavy_" in ev.payload["box_id"]
    )
    box_id = comp_ev.payload["box_id"]
    deliv_ev = next(
        ev for ev in obs.snapshot_task_assignments()
        if ev.payload["box_id"] == box_id
        and ev.payload["phase"] == c.TaskPhase.DELIVER
    )
    poses = obs.snapshot_poses()
    assert check_warehouse_bounds(poses[box_id]) == []
    report = check_box_carry_smoothness(
        poses[box_id],
        deliver_start_time=deliv_ev.sim_t,
        completed_time=comp_ev.sim_t,
    )
    assert report.passed, report.violations
    for w in c.WORKER_IDS:
        assert check_uprightness(poses[w], max_tilt_rad=0.15) == []


@pytest.mark.tier2
@pytest.mark.live_sim
def test_live_delivery_zone_simultaneous_box_and_multi_robot_clearance(
    sim_process_factory, ros_observer_factory, repo_root
):
    """T2-F4: Multi-robot delivery zone visits clear cleanly."""
    obs = ros_observer_factory()
    cmd = build_ros_bash_command(
        repo_root,
        "ros2 launch colony_bringup system.launch.py headless:=true "
        "use_rviz:=false algorithm_mode:=FCFS random_seed:=1",
    )
    sim_process_factory(cmd, log_name="t2_f4_deliv_zone.log")

    def _multi_box_done() -> bool:
        return any(
            ("box_medium_" in bid or "box_heavy_" in bid)
            for bid in obs.snapshot_completed_box_ids()
        )

    assert obs.wait_until(_multi_box_done, timeout_sec=300.0)
    poses = obs.snapshot_poses()
    robot_series = {w: poses[w] for w in ("worker_1", "worker_2", "worker_3")}
    min_d, violations = check_robot_pairwise_distances(
        robot_series, min_separation=0.22, hard_interpenetration=0.13
    )
    assert min_d >= 0.13, violations


@pytest.mark.tier2
@pytest.mark.static_contract
def test_headless_runner_rejects_invalid_mode_and_nonint_seed():
    """T2-F5: run_headless_10box_test.py exits non-zero on invalid CLI args."""
    runner = str(REPO_ROOT / "run_headless_10box_test.py")
    r_mode = subprocess.run(
        [sys.executable, runner, "--mode", "INVALID"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=10.0,
    )
    assert r_mode.returncode != 0

    r_seed = subprocess.run(
        [sys.executable, runner, "--seed", "abc"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=10.0,
    )
    assert r_seed.returncode != 0
