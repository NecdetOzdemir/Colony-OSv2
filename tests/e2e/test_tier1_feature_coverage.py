"""Tier 1 — Feature Coverage E2E & Contract Tests (33 tests, Areas A-F)."""

import importlib
import inspect
import math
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
from tests.e2e.helpers.process_manager import build_ros_bash_command
from tests.e2e.helpers.sim_vision_hook import (
    SIM_VISION_SCRIPT,
    run_sim_vision_capture,
    validate_vision_artifacts,
)
from tests.e2e.helpers.spec_parsers import (
    extract_forwarded_launch_args,
    parse_box_sdf,
    parse_burger_sdf,
    parse_burger_urdf,
    parse_launch_declared_args,
    parse_map_yaml_and_pgm,
    parse_msg_file,
    parse_nav2_yaml,
    parse_package_xml,
    parse_shell_launch_flags,
    parse_warehouse_sdf,
)
from tests.e2e.helpers.telemetry_checks import check_uprightness


# ==============================================================================
# AREA A: Package, Interface & Config Contracts (6 static_contract tests)
# ==============================================================================


@pytest.mark.tier1
@pytest.mark.static_contract
def test_eight_packages_and_build_types():
    """T1-A1: Exactly 8 Section 1.2 packages exist with exact build types."""
    expected = {
        "colony_interfaces": "ament_cmake",
        "colony_description": "ament_cmake",
        "colony_navigation": "ament_cmake",
        "colony_bringup": "ament_cmake",
        "colony_config": "ament_python",
        "colony_queen": "ament_python",
        "colony_worker": "ament_python",
        "colony_logger": "ament_python",
    }
    pkg_dirs = sorted(p.name for p in SRC_ROOT.iterdir() if p.is_dir())
    assert pkg_dirs == sorted(expected.keys())

    for pkg_name, exp_type in expected.items():
        manifest = parse_package_xml(SRC_ROOT / pkg_name / "package.xml")
        assert manifest.name == pkg_name
        assert manifest.build_type == exp_type
        assert "gazebo_ros" not in manifest.depends


@pytest.mark.tier1
@pytest.mark.static_contract
def test_five_msg_schemas_exact():
    """T1-A2: 5 immutable .msg schemas in colony_interfaces match Section 1."""
    msg_dir = SRC_ROOT / "colony_interfaces" / "msg"
    expected_schemas = {
        "BoxDiscovery.msg": [
            ("string", "box_id"),
            ("uint8", "box_type"),
            ("float64", "x"),
            ("float64", "y"),
            ("string", "discovered_by"),
        ],
        "WorkerStatus.msg": [
            ("string", "worker_id"),
            ("string", "state"),
            ("float64", "current_x"),
            ("float64", "current_y"),
        ],
        "BidRequest.msg": [
            ("string", "task_id"),
            ("string", "box_id"),
            ("float64", "target_x"),
            ("float64", "target_y"),
        ],
        "BidResponse.msg": [
            ("string", "task_id"),
            ("string", "worker_id"),
            ("float64", "cost_distance"),
        ],
        "TaskAssignment.msg": [
            ("string", "task_id"),
            ("string", "box_id"),
            ("uint8", "box_type"),
            ("string", "phase"),
            ("string[]", "assigned_workers"),
            ("float64[]", "target_x_list"),
            ("float64[]", "target_y_list"),
        ],
    }
    actual_files = sorted(p.name for p in msg_dir.glob("*.msg"))
    assert actual_files == sorted(expected_schemas.keys())
    for fname, exp_fields in expected_schemas.items():
        assert parse_msg_file(msg_dir / fname) == exp_fields


@pytest.mark.tier1
@pytest.mark.static_contract
def test_config_topics_and_logger_csv_columns():
    """T1-A3: Core topics, WORKER_IDS, and Phase 6-7 CSV_COLUMNS match spec."""
    c = import_colony_config()
    assert c.TOPIC_BOX_DISCOVERED == "/box_discovered"
    assert c.TOPIC_WORKER_STATUS == "/worker_status"
    assert c.TOPIC_BID_REQUEST == "/bid_request"
    assert c.TOPIC_BID_RESPONSE == "/bid_response"
    assert c.TOPIC_TASK_ASSIGNMENT == "/task_assignment"
    assert c.WORKER_IDS == ["worker_1", "worker_2", "worker_3"]
    assert c.CSV_COLUMNS == [
        "run_id",
        "algorithm_mode",
        "task_id",
        "box_id",
        "box_type",
        "assigned_workers",
        "discovery_time_sec",
        "gather_complete_time_sec",
        "delivery_complete_time_sec",
        "total_task_duration_sec",
        "coalition_wait_time_sec",
        "total_distance_traveled_m",
        "decision_time_ms",
    ]
    logger_pkg = parse_package_xml(SRC_ROOT / "colony_logger" / "package.xml")
    assert logger_pkg.name == "colony_logger"
    assert logger_pkg.build_type == "ament_python"
    setup_txt = (SRC_ROOT / "colony_logger" / "setup.py").read_text(
        encoding="utf-8"
    )
    assert "logger_node" in setup_txt


@pytest.mark.tier1
@pytest.mark.static_contract
def test_box_specs_invariant():
    """T1-A4: 10-box specification table matches Section 1.4."""
    c = import_colony_config()
    assert c.TOTAL_BOX_COUNT == 10
    assert sum(spec["count"] for spec in c.BOX_SPECS.values()) == 10
    assert c.BOX_SPECS[1]["model_prefix"] == "box_light"
    assert c.BOX_SPECS[1]["size"] == 0.3
    assert c.BOX_SPECS[1]["mass"] == 5.0
    assert c.BOX_SPECS[1]["required_robots"] == 1
    assert c.BOX_SPECS[1]["count"] == 4

    assert c.BOX_SPECS[2]["model_prefix"] == "box_medium"
    assert c.BOX_SPECS[2]["size"] == 0.4
    assert c.BOX_SPECS[2]["mass"] == 15.0
    assert c.BOX_SPECS[2]["required_robots"] == 2
    assert c.BOX_SPECS[2]["count"] == 4

    assert c.BOX_SPECS[3]["model_prefix"] == "box_heavy"
    assert c.BOX_SPECS[3]["size"] == 0.5
    assert c.BOX_SPECS[3]["mass"] == 30.0
    assert c.BOX_SPECS[3]["required_robots"] == 3
    assert c.BOX_SPECS[3]["count"] == 2


@pytest.mark.tier1
@pytest.mark.static_contract
def test_deterministic_box_positions_seed_1():
    """T1-A5: get_ground_truth_box_positions(seed=1) is deterministic."""
    c = import_colony_config()
    p1 = c.get_ground_truth_box_positions(seed=1)
    p2 = c.get_ground_truth_box_positions(seed=1)
    assert p1 == p2
    assert len(p1) == 10

    expected_ids = {
        "box_light_1", "box_light_2", "box_light_3", "box_light_4",
        "box_medium_1", "box_medium_2", "box_medium_3", "box_medium_4",
        "box_heavy_1", "box_heavy_2",
    }
    assert set(p1.keys()) == expected_ids

    coords = [(x, y, btype) for x, y, btype in p1.values()]
    for x, y, btype in coords:
        assert -1.5 <= x <= 6.5
        half = c.BOX_SPECS[btype]["size"] / 2.0
        assert not c.is_point_inside_shelf(x, y, margin=half + 0.14)
        assert not c.is_point_outside_warehouse(x, y, margin=half + 0.29)

    for i in range(len(coords)):
        for j in range(i + 1, len(coords)):
            dist = math.hypot(
                coords[i][0] - coords[j][0], coords[i][1] - coords[j][1]
            )
            assert dist >= c.MIN_BOX_DISTANCE - 1e-6


@pytest.mark.tier1
@pytest.mark.static_contract
def test_k5_safe_gather_and_delivery_offsets():
    """T1-A6: K5 offset helpers return distinct collision-free coordinates."""
    c = import_colony_config()
    gx, gy = c.DELIVERY_GOAL
    assert gx <= -4.0 and abs(gy) <= 2.8

    for n in (1, 2, 3):
        safe = c.get_safe_target_offsets(1.0, 2.0, n)
        assert len(safe) == n
        assert len(set(safe)) == n
        for x, y in safe:
            assert not c.is_point_inside_shelf(x, y)
            assert not c.is_point_outside_warehouse(x, y)

        workers = [f"worker_{i + 1}" for i in range(n)]
        poses = {w: (-1.0 + i * 0.5, 2.0) for i, w in enumerate(workers)}
        smart = c.get_smart_gather_offsets(1.0, 2.0, workers, poses)
        assert len(smart) == n
        assert len(set(smart)) == n
        for x, y in smart:
            assert not c.is_point_inside_shelf(x, y)
            assert not c.is_point_outside_warehouse(x, y)

        deliv = c.get_safe_delivery_target_offsets(gx, gy, n)
        assert len(deliv) == n
        assert len(set(deliv)) == n
        for x, y in deliv:
            assert not c.is_point_inside_shelf(x, y)
            assert not c.is_point_outside_warehouse(x, y)


# ==============================================================================
# AREA B: Simulation World, Models, Map & Spawners (4 static + 2 live_sim)
# ==============================================================================


@pytest.mark.tier1
@pytest.mark.static_contract
def test_warehouse_sdf_geometry_and_plugins():
    """T1-B1: warehouse.sdf defines 15x10 world, 4 shelves, plugins."""
    sdf_path = SRC_ROOT / "colony_description" / "worlds" / "warehouse.sdf"
    world = parse_warehouse_sdf(sdf_path)
    assert world["world_name"] == "warehouse"
    assert world["physics"]["max_step_size"] > 0.0
    assert world["physics"]["real_time_factor"] > 0.0

    plugin_names = {p["name"] for p in world["plugins"]}
    expected_plugins = {
        "ignition::gazebo::systems::Physics",
        "ignition::gazebo::systems::UserCommands",
        "ignition::gazebo::systems::SceneBroadcaster",
        "ignition::gazebo::systems::Sensors",
    }
    assert expected_plugins.issubset(plugin_names)
    sensors_pl = next(
        p for p in world["plugins"]
        if p["name"] == "ignition::gazebo::systems::Sensors"
    )
    assert sensors_pl["render_engine"] == "ogre2"

    models = world["models"]
    floor_vis = models["ground_plane"]["links"]["link"]["visuals"][0]
    assert floor_vis["box_size"][:2] == (15.0, 10.0)

    dz = models["delivery_zone"]
    assert dz["pose"][:2] == (-6.0, 0.0)
    dz_link = dz["links"]["link"]
    assert dz_link["collisions"] == []
    assert dz_link["visuals"][0]["box_size"][:2] == (1.5, 1.5)

    for idx, y_c in enumerate((3.0, 1.0, -1.0, -3.0), start=1):
        shelf = models[f"shelf_{idx}"]
        assert shelf["pose"][:2] == (1.0, y_c)
        col = shelf["links"]["link"]["collisions"][0]
        assert col["box_size"] == (6.0, 0.6, 1.5)

    walls = models["outer_walls"]
    assert walls["static"] is True
    wall_cols = {
        c["name"]: c for c in walls["links"]["link"]["collisions"]
    }
    assert set(wall_cols.keys()) == {
        "north_wall_col",
        "south_wall_col",
        "east_wall_col",
        "west_wall_col",
    }
    assert math.isclose(
        wall_cols["north_wall_col"]["pose"][1], 5.1, abs_tol=1e-4
    )
    assert math.isclose(
        wall_cols["south_wall_col"]["pose"][1], -5.1, abs_tol=1e-4
    )
    assert math.isclose(
        wall_cols["east_wall_col"]["pose"][0], 7.6, abs_tol=1e-4
    )
    assert math.isclose(
        wall_cols["west_wall_col"]["pose"][0], -7.6, abs_tol=1e-4
    )
    assert wall_cols["north_wall_col"]["box_size"][1] == 0.2
    assert wall_cols["south_wall_col"]["box_size"][1] == 0.2
    assert wall_cols["east_wall_col"]["box_size"][0] == 0.2
    assert wall_cols["west_wall_col"]["box_size"][0] == 0.2


@pytest.mark.tier1
@pytest.mark.static_contract
def test_box_sdf_models_match_spec():
    """T1-B2: box_{light,medium,heavy}/model.sdf match size, mass, RGB."""
    models_dir = SRC_ROOT / "colony_description" / "models"
    expected = {
        "box_light": (
            0.3, 5.0, lambda rgb: rgb[1] > rgb[0] and rgb[1] > rgb[2]
        ),
        "box_medium": (
            0.4,
            15.0,
            lambda rgb: rgb[0] > 0.7 and rgb[1] > 0.7 and rgb[2] < 0.3,
        ),
        "box_heavy": (
            0.5, 30.0, lambda rgb: rgb[0] > rgb[1] and rgb[0] > rgb[2]
        ),
    }
    for name, (sz, mass, color_pred) in expected.items():
        info = parse_box_sdf(models_dir / name / "model.sdf")
        assert math.isclose(info["mass"], mass, abs_tol=1e-6)
        assert info["collision_size"] == (sz, sz, sz)
        assert info["visual_size"] == (sz, sz, sz)
        assert color_pred(info["diffuse"])


@pytest.mark.tier1
@pytest.mark.static_contract
def test_burger_sdf_and_urdf_valid():
    """T1-B3: Burger SDF and URDF generate valid namespaced XML & sensors."""
    ensure_src_python_paths()
    burger = importlib.import_module("burger_model")
    sdf_xml = burger.get_burger_sdf("worker_1")
    urdf_xml = burger.get_burger_urdf("worker_1")

    sdf = parse_burger_sdf(sdf_xml)
    urdf = parse_burger_urdf(urdf_xml)
    assert sdf["model_name"] == "worker_1"
    assert urdf["robot_name"] == "worker_1"

    lidar = next(s for s in sdf["sensors"] if s["type"] == "gpu_lidar")
    assert lidar["topic"] == "/worker_1/scan"
    assert lidar["samples"] == 360
    assert math.isclose(lidar["range_min"], 0.12, abs_tol=1e-4)
    assert math.isclose(lidar["range_max"], 3.5, abs_tol=1e-4)

    diff = sdf["plugins"]["ignition::gazebo::systems::DiffDrive"]
    assert math.isclose(float(diff["wheel_separation"]), 0.160, abs_tol=1e-4)
    assert math.isclose(float(diff["wheel_radius"]), 0.033, abs_tol=1e-4)
    assert diff["topic"] == "/worker_1/cmd_vel"
    assert diff["odom_topic"] == "/worker_1/odom"
    assert diff["tf_topic"] == "/worker_1/tf"

    jsp = sdf["plugins"]["ignition::gazebo::systems::JointStatePublisher"]
    assert jsp["topic"] == "/worker_1/joint_states"

    assert "worker_1/base_footprint" in urdf["links"]
    assert "worker_1/base_link" in urdf["links"]
    assert "worker_1/base_scan" in urdf["links"]


@pytest.mark.tier1
@pytest.mark.static_contract
def test_static_map_pgm_yaml_matches_warehouse():
    """T1-B4: map.yaml + map.pgm align shelves & corridors in world coords."""
    c = import_colony_config()
    map_yaml = SRC_ROOT / "colony_description" / "maps" / "map.yaml"
    gmap = parse_map_yaml_and_pgm(map_yaml)
    assert math.isclose(gmap.resolution, 0.05, abs_tol=1e-6)
    assert gmap.origin_x <= -7.5 + 1e-6
    assert gmap.origin_y <= -5.0 + 1e-6

    for shelf in c.SHELVES:
        sx = (shelf["x_bounds"][0] + shelf["x_bounds"][1]) / 2.0
        sy = shelf["y_center"]
        assert gmap.sample_world_pixel(sx, sy) == 0

    for cy in c.CORRIDORS_Y:
        for cx in (-4.0, 0.0, 5.5):
            assert gmap.sample_world_pixel(cx, cy) >= 250

    gx, gy = c.DELIVERY_GOAL
    assert gmap.sample_world_pixel(gx, gy) >= 250


@pytest.mark.tier1
@pytest.mark.live_sim
def test_live_gazebo_spawn_3_robots_10_boxes(
    sim_process_factory, ros_observer_factory, repo_root
):
    """T1-B5: gazebo.launch.py spawns 3 robots & 10 boxes at seed=1 poses."""
    c = import_colony_config()
    obs = ros_observer_factory()
    cmd = build_ros_bash_command(
        repo_root,
        "ros2 launch colony_bringup gazebo.launch.py "
        "headless:=true random_seed:=1",
    )
    sim_process_factory(cmd, log_name="t1_b5_gazebo.log")

    assert obs.wait_for_clock(min_sim_time=0.5, timeout_sec=35.0)
    gt_boxes = c.get_ground_truth_box_positions(seed=1)
    expected_entities = list(c.WORKER_IDS) + list(gt_boxes.keys())
    assert obs.wait_for_entities(expected_entities, timeout_sec=45.0)

    poses = obs.snapshot_poses()
    for box_id, (gx, gy, _) in gt_boxes.items():
        latest = poses[box_id][-1]
        assert math.hypot(latest.x - gx, latest.y - gy) <= 0.10


@pytest.mark.tier1
@pytest.mark.live_sim
def test_per_worker_cmd_vel_and_sensors_isolated(
    sim_process_factory, ros_observer_factory, repo_root
):
    """T1-B6: /worker_1/cmd_vel drives only worker_1; all 3 scans active."""
    c = import_colony_config()
    obs = ros_observer_factory()
    cmd = build_ros_bash_command(
        repo_root,
        "ros2 launch colony_bringup gazebo.launch.py "
        "headless:=true random_seed:=1",
    )
    sim_process_factory(cmd, log_name="t1_b6_isolation.log")
    assert obs.wait_for_entities(c.WORKER_IDS, timeout_sec=40.0)
    assert obs.wait_until(
        lambda: all(
            v >= 2 for v in obs.snapshot_scan_counts().values()
        )
        and all(
            len(obs.snapshot_odom()[w]) >= 2 for w in c.WORKER_IDS
        ),
        timeout_sec=20.0,
    )

    last_scans = obs.snapshot_last_scan_len()
    for w in c.WORKER_IDS:
        assert last_scans[w] == 360

    odom_snap_before = obs.snapshot_odom()
    odom_before = {w: odom_snap_before[w][-1] for w in c.WORKER_IDS}
    for _ in range(10):
        obs.send_cmd_vel("worker_1", linear_x=0.20, angular_z=0.0)
        time.sleep(0.1)
    obs.send_cmd_vel("worker_1", linear_x=0.0, angular_z=0.0)
    time.sleep(0.3)

    odom_snap_after = obs.snapshot_odom()
    odom_after = {w: odom_snap_after[w][-1] for w in c.WORKER_IDS}
    d1 = math.hypot(
        odom_after["worker_1"].x - odom_before["worker_1"].x,
        odom_after["worker_1"].y - odom_before["worker_1"].y,
    )
    d2 = math.hypot(
        odom_after["worker_2"].x - odom_before["worker_2"].x,
        odom_after["worker_2"].y - odom_before["worker_2"].y,
    )
    d3 = math.hypot(
        odom_after["worker_3"].x - odom_before["worker_3"].x,
        odom_after["worker_3"].y - odom_before["worker_3"].y,
    )
    assert d1 >= 0.08
    assert d2 <= 0.02
    assert d3 <= 0.02


# ==============================================================================
# AREA C: Multi-Robot Navigation & Launch Infrastructure (2 static + 3 live)
# ==============================================================================


@pytest.mark.tier1
@pytest.mark.static_contract
def test_nav2_params_all_workers_valid_and_synced():
    """T1-C1: nav2_params_worker_{1..3}.yaml valid, consistent, & synced."""
    c = import_colony_config()
    ensure_src_python_paths()
    gen = importlib.import_module("generate_nav2_params")
    nav_cfg_dir = SRC_ROOT / "colony_navigation" / "config"

    for wid in c.WORKER_IDS:
        yaml_path = nav_cfg_dir / f"nav2_params_{wid}.yaml"
        assert yaml_path.exists()
        data = parse_nav2_yaml(yaml_path)

        amcl = data["amcl"]["ros__parameters"]
        assert amcl["base_frame_id"] == f"{wid}/base_footprint"
        assert amcl["odom_frame_id"] == f"{wid}/odom"
        exp_x, exp_y, exp_yaw = c.ROBOT_START_POSITIONS[wid]
        init_pose = amcl["initial_pose"]
        assert math.isclose(init_pose["x"], exp_x, abs_tol=1e-4)
        assert math.isclose(init_pose["y"], exp_y, abs_tol=1e-4)
        assert math.isclose(init_pose["yaw"], exp_yaw, abs_tol=1e-4)

        bt = data["bt_navigator"]["ros__parameters"]
        assert bt["robot_base_frame"] == f"{wid}/base_link"

        ctrl = data["controller_server"]["ros__parameters"]
        fp = ctrl["FollowPath"]
        gc = ctrl["general_goal_checker"]
        assert gc["xy_goal_tolerance"] <= c.ARRIVAL_TOLERANCE
        if "desired_linear_vel" in fp:
            assert 0.0 < fp["min_approach_linear_velocity"] <= fp["desired_linear_vel"]
        else:
            assert fp["xy_goal_tolerance"] <= c.ARRIVAL_TOLERANCE
            assert fp["trans_stopped_velocity"] <= fp["max_vel_x"]

        gen_text = gen.get_nav2_yaml_content(wid, exp_x, exp_y, exp_yaw)
        gen_data = __import__("yaml").safe_load(gen_text)
        assert data == gen_data


@pytest.mark.tier1
@pytest.mark.static_contract
def test_launch_files_declare_required_args():
    """T1-C2: Launch files declare required args and forward random_seed."""
    bringup_launch = SRC_ROOT / "colony_bringup" / "launch"
    sys_launch = bringup_launch / "system.launch.py"
    nav_launch = bringup_launch / "navigation.launch.py"
    gz_launch = bringup_launch / "gazebo.launch.py"
    workers_launch = (
        SRC_ROOT / "colony_worker" / "launch" / "workers.launch.py"
    )

    sys_args = parse_launch_declared_args(sys_launch)
    for req in (
        "headless", "random_seed", "use_rviz", "algorithm_mode", "queen"
    ):
        assert req in sys_args

    forwarded = extract_forwarded_launch_args(sys_launch)
    assert "navigation.launch.py" in forwarded
    assert "random_seed" in forwarded["navigation.launch.py"]
    assert "workers.launch.py" in forwarded
    assert "random_seed" in forwarded["workers.launch.py"]

    nav_args = parse_launch_declared_args(nav_launch)
    assert "random_seed" in nav_args
    assert "headless" in nav_args
    assert "use_rviz" in nav_args

    gz_args = parse_launch_declared_args(gz_launch)
    assert "random_seed" in gz_args
    assert "headless" in gz_args

    worker_args = parse_launch_declared_args(workers_launch)
    assert "random_seed" in worker_args

    gui_flags = parse_shell_launch_flags(REPO_ROOT / "run_gui.sh")
    assert gui_flags.get("headless") == "false"
    assert gui_flags.get("use_rviz") == "true"


@pytest.mark.tier1
@pytest.mark.live_sim
def test_live_tf_relay_global_frames(
    sim_process_factory, ros_observer_factory, repo_root
):
    """T1-C3: tf_relay publishes full TF chain for all 3 workers."""
    c = import_colony_config()
    obs = ros_observer_factory()
    cmd = build_ros_bash_command(
        repo_root,
        "ros2 launch colony_bringup navigation.launch.py "
        "headless:=true use_rviz:=false random_seed:=1",
    )
    sim_process_factory(cmd, log_name="t1_c3_tf_relay.log")

    def _tf_complete() -> bool:
        edges = obs.snapshot_tf_edges()
        for wid in c.WORKER_IDS:
            required = {
                ("map", f"{wid}/odom"),
                (f"{wid}/odom", f"{wid}/base_footprint"),
                (f"{wid}/base_footprint", f"{wid}/base_link"),
                (f"{wid}/base_link", f"{wid}/base_scan"),
            }
            if not required.issubset(edges):
                return False
        return True

    assert obs.wait_until(_tf_complete, timeout_sec=50.0)


@pytest.mark.tier1
@pytest.mark.live_sim
def test_live_nav2_three_robots_concurrent_goals(
    sim_process_factory, ros_observer_factory, repo_root
):
    """T1-C4: All 3 robots reach parallel NavigateToPose goals."""
    from action_msgs.msg import GoalStatus

    obs = ros_observer_factory()
    cmd = build_ros_bash_command(
        repo_root,
        "ros2 launch colony_bringup navigation.launch.py "
        "headless:=true use_rviz:=false random_seed:=1",
    )
    sim_process_factory(cmd, log_name="t1_c4_parallel_nav.log")
    assert obs.wait_for_clock(min_sim_time=5.0, timeout_sec=40.0)

    goals = {
        "worker_1": (-2.5, 4.0),
        "worker_2": (-2.5, 0.0),
        "worker_3": (-2.5, -4.0),
    }
    handles = {}
    for wid, (gx, gy) in goals.items():
        gh, res_fut = obs.send_navigate_to_pose_async(
            wid, gx, gy, timeout_sec=35.0
        )
        assert gh is not None and res_fut is not None
        handles[wid] = res_fut

    assert obs.wait_until(
        lambda: all(fut.done() for fut in handles.values()),
        timeout_sec=90.0,
    )
    for wid, fut in handles.items():
        assert fut.result().status == GoalStatus.STATUS_SUCCEEDED, wid


@pytest.mark.tier1
@pytest.mark.live_sim
def test_live_nav2_compute_path_to_pose(
    sim_process_factory, ros_observer_factory, repo_root
):
    """T1-C5: /worker_1/compute_path_to_pose returns valid non-empty Path."""
    from action_msgs.msg import GoalStatus

    obs = ros_observer_factory()
    cmd = build_ros_bash_command(
        repo_root,
        "ros2 launch colony_bringup navigation.launch.py "
        "headless:=true use_rviz:=false random_seed:=1",
    )
    sim_process_factory(cmd, log_name="t1_c5_compute_path.log")
    assert obs.wait_for_clock(min_sim_time=5.0, timeout_sec=40.0)

    status, length = obs.call_compute_path_to_pose(
        "worker_1", 1.0, 2.0, timeout_sec=30.0
    )
    assert status == GoalStatus.STATUS_SUCCEEDED
    assert length > 2.0


# ==============================================================================
# AREA D: Worker Detection, Exploration & FSM (2 static + 3 live_sim)
# ==============================================================================


@pytest.mark.tier1
@pytest.mark.static_contract
def test_compute_path_length_happy_path():
    """T1-D1: compute_path_length returns exact cumulative Euclidean sum."""
    ensure_src_python_paths()
    from types import SimpleNamespace
    wn = importlib.import_module("colony_worker.worker_node")

    def _p(x: float, y: float):
        return SimpleNamespace(
            pose=SimpleNamespace(position=SimpleNamespace(x=x, y=y))
        )

    poses = [_p(0.0, 0.0), _p(3.0, 4.0), _p(3.0, 6.0)]
    assert math.isclose(wn.compute_path_length(poses), 7.0, rel_tol=1e-6)


@pytest.mark.tier1
@pytest.mark.live_sim
def test_live_worker_status_2hz_and_initial_explore(
    sim_process_factory, ros_observer_factory, repo_root
):
    """T1-D2: /worker_status publishes ~2 Hz per worker with valid bounds."""
    c = import_colony_config()
    obs = ros_observer_factory()
    cmd = build_ros_bash_command(
        repo_root,
        "ros2 launch colony_bringup system.launch.py headless:=true "
        "use_rviz:=false queen:=false random_seed:=1",
    )
    sim_process_factory(cmd, log_name="t1_d2_worker_status.log")

    assert obs.wait_until(
        lambda: all(
            len(v) >= 6
            for v in (obs.snapshot_worker_statuses()[w] for w in c.WORKER_IDS)
        ),
        timeout_sec=50.0,
    )
    valid_states = {
        c.WorkerState.EXPLORING,
        c.WorkerState.WAITING,
        c.WorkerState.BUSY,
        c.WorkerState.IDLE,
    }
    statuses = obs.snapshot_worker_statuses()
    for wid in c.WORKER_IDS:
        events = statuses[wid]
        assert events[0].payload["state"] == c.WorkerState.EXPLORING
        for ev in events:
            assert ev.payload["state"] in valid_states
            assert -7.5 <= ev.payload["x"] <= 7.5
            assert -5.0 <= ev.payload["y"] <= 5.0
        dt_sim = events[-1].sim_t - events[0].sim_t
        if dt_sim > 0.5:
            hz = (len(events) - 1) / dt_sim
            assert 1.0 <= hz <= 4.0


@pytest.mark.tier1
@pytest.mark.static_contract
def test_box_detector_respects_active_seed():
    """T1-D3: BoxDetector honors active random_seed=2 rather than seed=1."""
    c = import_colony_config()
    ensure_src_python_paths()
    bd_mod = importlib.import_module("colony_worker.box_detector")
    from tests.e2e.helpers.fake_ros_node import FakeRosNode

    node = FakeRosNode(params={"random_seed": 2})
    sig = inspect.signature(bd_mod.BoxDetector.__init__)
    kwargs = {"node": node, "worker_id": "worker_1"}
    if "seed" in sig.parameters:
        kwargs["seed"] = 2
    elif "random_seed" in sig.parameters:
        kwargs["random_seed"] = 2

    detector = bd_mod.BoxDetector(**kwargs)
    gt_seed2 = c.get_ground_truth_box_positions(seed=2)
    gt_seed1 = c.get_ground_truth_box_positions(seed=1)
    assert gt_seed2 != gt_seed1

    actual_xy = {
        bid: (round(vals[0], 3), round(vals[1], 3), vals[2])
        for bid, vals in detector.known_boxes.items()
    }
    assert actual_xy == gt_seed2


@pytest.mark.tier1
@pytest.mark.live_sim
def test_live_worker_detects_box_and_waits(
    sim_process_factory, ros_observer_factory, repo_root
):
    """T1-D4: Worker detects spawned box and transitions to WAITING."""
    c = import_colony_config()
    obs = ros_observer_factory()
    cmd = build_ros_bash_command(
        repo_root,
        "ros2 launch colony_bringup system.launch.py headless:=true "
        "use_rviz:=false queen:=false random_seed:=1",
    )
    sim_process_factory(cmd, log_name="t1_d4_detect_wait.log")

    assert obs.wait_until(
        lambda: len(obs.snapshot_box_discoveries()) >= 1, timeout_sec=75.0
    )
    disc = obs.snapshot_box_discoveries()[0].payload
    assert disc["box_id"].startswith("box_")
    assert disc["box_type"] in (1, 2, 3)
    finder = disc["discovered_by"]
    assert finder in c.WORKER_IDS

    assert obs.wait_until(
        lambda: any(
            ev.payload["state"] == c.WorkerState.WAITING
            for ev in obs.snapshot_worker_statuses()[finder]
        ),
        timeout_sec=10.0,
    )


@pytest.mark.tier1
@pytest.mark.live_sim
def test_live_worker_resumes_exploring_after_box_completed(
    sim_process_factory, ros_observer_factory, repo_root
):
    """T1-D5: Worker transitions IDLE -> EXPLORING ~1s after completion."""
    c = import_colony_config()
    obs = ros_observer_factory()
    cmd = build_ros_bash_command(
        repo_root,
        "ros2 launch colony_bringup system.launch.py headless:=true "
        "use_rviz:=false algorithm_mode:=FCFS random_seed:=1",
    )
    sim_process_factory(cmd, log_name="t1_d5_k3_resume.log")

    assert obs.wait_until(
        lambda: len(obs.snapshot_box_completed()) >= 1, timeout_sec=180.0
    )
    comp_ev = obs.snapshot_box_completed()[0]
    comp_box_id = comp_ev.payload["box_id"]
    comp_sim_t = comp_ev.sim_t

    assigns = [
        ev.payload["assigned_workers"]
        for ev in obs.snapshot_task_assignments()
        if ev.payload["box_id"] == comp_box_id
    ]
    assert assigns
    workers = assigns[-1]

    def _all_resumed() -> bool:
        statuses = obs.snapshot_worker_statuses()
        for wid in workers:
            post = [
                ev for ev in statuses[wid]
                if ev.sim_t >= comp_sim_t + 0.5
                and ev.payload["state"] == c.WorkerState.EXPLORING
            ]
            if not post:
                return False
        return True

    assert obs.wait_until(_all_resumed, timeout_sec=15.0)
    statuses = obs.snapshot_worker_statuses()
    for wid in workers:
        resumed = [
            ev for ev in statuses[wid]
            if ev.sim_t > comp_sim_t
            and ev.payload["state"] == c.WorkerState.EXPLORING
        ]
        delay = resumed[0].sim_t - comp_sim_t
        assert 0.5 <= delay <= 3.0


# ==============================================================================
# AREA E: Queen Coordination, Dual-Mode Allocation & Transport (4+2)
# ==============================================================================


@pytest.mark.tier1
@pytest.mark.static_contract
def test_box1_direct_dispatch_both_modes():
    """T1-E1: Box-1 dispatches immediately in both FCFS and AUCTION modes."""
    c = import_colony_config()
    CoalitionManager, _ = import_coalition_manager()

    for mode in (c.AlgorithmMode.FCFS, c.AlgorithmMode.AUCTION):
        cm = CoalitionManager(algorithm_mode=mode)
        ev = cm.on_box_discovered(
            "box_light_1", 1, 2.0, 4.0, "worker_1", timestamp=10.0
        )
        assert ev is not None
        assert ev["action"] == "ASSIGN_TASK"
        assert ev["phase"] == c.TaskPhase.GATHER
        assert ev["assigned_workers"] == ["worker_1"]
        assert len(cm.auction_allocator.open_auctions) == 0


@pytest.mark.tier1
@pytest.mark.static_contract
def test_fcfs_box2_and_box3_coalition_dispatch():
    """T1-E2: FCFS Box-2 recruits 2 workers; Box-3 recruits all 3."""
    c = import_colony_config()
    CoalitionManager, _ = import_coalition_manager()

    cm2 = CoalitionManager(algorithm_mode=c.AlgorithmMode.FCFS)
    ev2 = cm2.on_box_discovered(
        "box_medium_1", 2, 3.0, 0.0, "worker_2", timestamp=10.0
    )
    assert ev2 is not None
    assert ev2["assigned_workers"] == ["worker_2", "worker_1"]
    assert cm2.worker_states["worker_3"] == c.WorkerState.EXPLORING

    cm3 = CoalitionManager(algorithm_mode=c.AlgorithmMode.FCFS)
    ev3 = cm3.on_box_discovered(
        "box_heavy_1", 3, 4.0, -2.0, "worker_3", timestamp=20.0
    )
    assert ev3 is not None
    assert ev3["assigned_workers"] == ["worker_3", "worker_1", "worker_2"]


@pytest.mark.tier1
@pytest.mark.static_contract
def test_auction_box2_box3_lowest_cost_early_close():
    """T1-E3: Auction closes early when all eligible bid, picks lowest cost."""
    c = import_colony_config()
    CoalitionManager, _ = import_coalition_manager()

    cm = CoalitionManager(algorithm_mode=c.AlgorithmMode.AUCTION)
    req = cm.on_box_discovered(
        "box_medium_1", 2, 3.0, 0.0, "worker_1", timestamp=10.0
    )
    assert req is not None and req["action"] == "BID_REQUEST"
    tid = req["task_id"]
    assert cm.on_bid_received(tid, "worker_2", 7.4, timestamp=10.1) == []
    evs = cm.on_bid_received(tid, "worker_3", 2.1, timestamp=10.2)
    assert len(evs) == 1
    assert evs[0]["action"] == "ASSIGN_TASK"
    assert evs[0]["assigned_workers"] == ["worker_1", "worker_3"]
    assert evs[0]["auction_summary"]["reason"] == "all_bids_received"

    cm3 = CoalitionManager(algorithm_mode=c.AlgorithmMode.AUCTION)
    req3 = cm3.on_box_discovered(
        "box_heavy_1", 3, 2.0, -2.0, "worker_3", timestamp=30.0
    )
    tid3 = req3["task_id"]
    assert cm3.on_bid_received(tid3, "worker_1", 6.0, timestamp=30.1) == []
    evs3 = cm3.on_bid_received(tid3, "worker_2", 2.5, timestamp=30.2)
    assert len(evs3) == 1
    assert evs3[0]["assigned_workers"] == ["worker_3", "worker_2", "worker_1"]


@pytest.mark.tier1
@pytest.mark.static_contract
def test_coalition_full_phase_lifecycle():
    """T1-E4: CoalitionManager transitions GATHER -> DELIVER -> COMPLETE."""
    c = import_colony_config()
    CoalitionManager, _ = import_coalition_manager()

    cm = CoalitionManager(algorithm_mode=c.AlgorithmMode.FCFS)
    task = cm.on_box_discovered(
        "box_light_1", 1, 2.0, 4.0, "worker_1", timestamp=10.0
    )
    tx, ty = task["targets"][0]
    evs = cm.on_worker_status_update(
        "worker_1", c.WorkerState.BUSY, tx, ty, timestamp=20.0
    )
    assert len(evs) == 1
    assert evs[0]["phase"] == c.TaskPhase.DELIVER

    dx, dy = evs[0]["targets"][0]
    cm.update_box_pose("box_light_1", dx, dy)
    done = cm.on_worker_status_update(
        "worker_1", c.WorkerState.IDLE, dx, dy, timestamp=30.0
    )
    assert len(done) == 1
    assert done[0]["action"] == "COMPLETE_TASK"
    assert done[0]["box_id"] == "box_light_1"
    assert cm.worker_states["worker_1"] == c.WorkerState.IDLE


@pytest.mark.tier1
@pytest.mark.live_sim
def test_live_queen_publishes_markers_and_removes_box(
    sim_process_factory, ros_observer_factory, repo_root
):
    """T1-E5: Queen publishes ADD/DELETE markers & removes box from Gazebo."""
    obs = ros_observer_factory()
    cmd = build_ros_bash_command(
        repo_root,
        "ros2 launch colony_bringup system.launch.py headless:=true "
        "use_rviz:=false algorithm_mode:=FCFS random_seed:=1",
    )
    sim_process_factory(cmd, log_name="t1_e5_queen_markers.log")

    assert obs.wait_until(
        lambda: len(obs.snapshot_box_completed()) >= 1, timeout_sec=180.0
    )
    box_id = obs.snapshot_box_completed()[0].payload["box_id"]
    marker_events = obs.snapshot_marker_events()
    add_seen = any(
        m["action"] == 0
        for ev in marker_events
        for m in ev.payload["markers"]
    )
    del_seen = any(
        m["action"] == 2
        for ev in marker_events
        for m in ev.payload["markers"]
    )
    assert add_seen
    assert del_seen

    def _box_pose_stopped() -> bool:
        poses_now = obs.snapshot_poses()
        if box_id not in poses_now or not poses_now[box_id]:
            return False
        return (obs.get_sim_time() - poses_now[box_id][-1].t) >= 0.5

    assert obs.wait_until(_box_pose_stopped, timeout_sec=10.0)
    poses = obs.snapshot_poses()
    assert box_id in poses and poses[box_id]
    assert obs.get_sim_time() - poses[box_id][-1].t >= 0.5


@pytest.mark.tier1
@pytest.mark.live_sim
def test_live_auction_bid_exchange_and_winner(
    sim_process_factory, ros_observer_factory, repo_root
):
    """T1-E6: Live AUCTION mode publishes BidRequest & awards lowest bid."""
    obs = ros_observer_factory()
    cmd = build_ros_bash_command(
        repo_root,
        "ros2 launch colony_bringup system.launch.py headless:=true "
        "use_rviz:=false algorithm_mode:=AUCTION random_seed:=1",
    )
    sim_process_factory(cmd, log_name="t1_e6_live_auction.log")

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

    assert obs.wait_until(
        lambda: _correlated_task_id() is not None, timeout_sec=165.0
    )
    tid = _correlated_task_id()
    bids = [
        ev.payload for ev in obs.snapshot_bid_responses()
        if ev.payload["task_id"] == tid
    ]
    assert bids
    for b in bids:
        assert math.isfinite(b["cost_distance"]) and b["cost_distance"] >= 0.0
    assign = next(
        ev.payload for ev in obs.snapshot_task_assignments()
        if ev.payload["task_id"] == tid
    )
    best_bidder = min(
        bids, key=lambda b: (b["cost_distance"], b["worker_id"])
    )["worker_id"]
    assert best_bidder in assign["assigned_workers"]


# ==============================================================================
# AREA F: Visual & Physics Verification (2 static + 3 live_sim)
# ==============================================================================


@pytest.mark.tier1
@pytest.mark.static_contract
def test_sim_vision_script_supports_no_focus_and_display():
    """T1-F1: record_sim.py CLI supports --display and --no-focus."""
    assert SIM_VISION_SCRIPT.exists()
    res = subprocess.run(
        [sys.executable, str(SIM_VISION_SCRIPT), "--help"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=10.0,
    )
    assert res.returncode == 0
    for flag in (
        "--duration",
        "--output-dir",
        "--framerate",
        "--display",
        "--no-focus",
    ):
        assert flag in res.stdout


@pytest.mark.tier1
@pytest.mark.live_sim
@pytest.mark.sim_vision
def test_live_sim_vision_captures_4frame_grid_on_display1(
    sim_process_factory, ros_observer_factory, repo_root, tmp_path
):
    """T1-F2: sim-vision captures valid .mp4 & 2x2 sim_verify.png."""
    obs = ros_observer_factory()
    env = build_sim_env(display=":1")
    cmd = build_ros_bash_command(
        repo_root,
        "ros2 launch colony_bringup system.launch.py headless:=false "
        "use_rviz:=true random_seed:=1",
    )
    sim_process_factory(cmd, log_name="t1_f2_vision.log", env=env)
    assert obs.wait_for_clock(min_sim_time=5.0, timeout_sec=50.0)
    time.sleep(5.0)

    rc, _out, err, video_path, grid_path = run_sim_vision_capture(
        output_dir=tmp_path / "vision",
        duration=4.0,
        display=":1",
        focus_sim=True,
    )
    assert rc == 0, err
    assert validate_vision_artifacts(video_path, grid_path) is None


@pytest.mark.tier1
@pytest.mark.live_sim
def test_live_robots_no_tipping_or_wheel_slip(
    sim_process_factory, ros_observer_factory, repo_root
):
    """T1-F3: Robots stay upright (<0.15 rad tilt) and drive cleanly."""
    c = import_colony_config()
    obs = ros_observer_factory()
    cmd = build_ros_bash_command(
        repo_root,
        "ros2 launch colony_bringup gazebo.launch.py "
        "headless:=true random_seed:=1",
    )
    sim_process_factory(cmd, log_name="t1_f3_upright.log")
    assert obs.wait_for_entities(c.WORKER_IDS, timeout_sec=40.0)

    for _ in range(15):
        for w in c.WORKER_IDS:
            obs.send_cmd_vel(w, linear_x=0.18, angular_z=0.3)
        time.sleep(0.1)
    for w in c.WORKER_IDS:
        obs.send_cmd_vel(w, linear_x=0.0, angular_z=0.0)
    time.sleep(0.3)

    poses = obs.snapshot_poses()
    odom = obs.snapshot_odom()
    for w in c.WORKER_IDS:
        violations = check_uprightness(poses[w], max_tilt_rad=0.15)
        assert violations == [], violations
        assert len(odom[w]) >= 5
        disp = math.hypot(
            odom[w][-1].x - odom[w][0].x,
            odom[w][-1].y - odom[w][0].y,
        )
        assert disp >= 0.08


@pytest.mark.tier1
@pytest.mark.live_sim
@pytest.mark.sim_vision
def test_live_rviz_lidar_map_alignment(
    sim_process_factory, ros_observer_factory, repo_root, tmp_path
):
    """T1-F4: RViz2 + Gazebo render aligned LiDAR, map, and 3-robot TF."""
    c = import_colony_config()
    obs = ros_observer_factory()
    env = build_sim_env(display=":1")
    cmd = build_ros_bash_command(
        repo_root,
        "ros2 launch colony_bringup navigation.launch.py "
        "headless:=false use_rviz:=true random_seed:=1",
    )
    sim_process_factory(cmd, log_name="t1_f4_rviz_align.log", env=env)
    assert obs.wait_for_clock(min_sim_time=8.0, timeout_sec=50.0)
    assert obs.wait_until(
        lambda: all(
            obs.snapshot_scan_counts()[w] >= 5 for w in c.WORKER_IDS
        )
        and all(
            len(obs.snapshot_amcl()[w]) >= 1 for w in c.WORKER_IDS
        ),
        timeout_sec=30.0,
    )

    rc, _out, err, video_path, grid_path = run_sim_vision_capture(
        output_dir=tmp_path / "rviz_align",
        duration=4.0,
        display=":1",
        focus_sim=True,
    )
    assert rc == 0, err
    assert validate_vision_artifacts(video_path, grid_path) is None


@pytest.mark.tier1
@pytest.mark.static_contract
def test_headless_runner_cli_flags():
    """T1-F5: run_headless_10box_test.py --help exposes --mode and --seed."""
    runner = REPO_ROOT / "run_headless_10box_test.py"
    res = subprocess.run(
        [sys.executable, str(runner), "--help"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=10.0,
    )
    assert res.returncode == 0
    assert "--mode" in res.stdout
    assert "FCFS" in res.stdout
    assert "AUCTION" in res.stdout
    assert "--seed" in res.stdout
