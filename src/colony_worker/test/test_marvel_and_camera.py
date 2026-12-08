"""Unit tests for MARVEL PolicyNet graph planning and RGB-D CameraBoxDetector."""

import math
import os
from pathlib import Path
import sys

from geometry_msgs.msg import PoseStamped
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from colony_config import config as c  # noqa: E402
from colony_worker.camera_box_detector import (  # noqa: E402
    CameraBoxDetector,
    detect_boxes_in_rgbd,
)
from colony_worker.marvel.graph_manager import (  # noqa: E402
    MARVEL_FREE,
    MARVEL_OCCUPIED,
    MARVEL_UNKNOWN,
    MarvelMultiRobotPlanner,
    extract_frontiers_marvel,
    ros_occupancy_to_marvel_belief,
)
from colony_worker.marvel.marvel_planner_node import (  # noqa: E402
    ExplorationCompletionTracker,
    compute_goal_commit_timeout,
    is_goal_oscillating,
    resolve_default_checkpoint_path,
    should_replan_worker,
)
from tests.e2e.helpers.fake_ros_node import FakeRosNode  # noqa: E402


def test_ros_occupancy_to_marvel_belief_scale_and_wall_preservation():
    """ROS int8 OccupancyGrid converts cleanly to MARVEL 255/1/127 with conservative walls."""
    grid = np.full((40, 60), -1, dtype=np.int8)
    grid[10:30, 10:50] = 0
    grid[20, 25] = 100

    belief, ox, oy, cell = ros_occupancy_to_marvel_belief(
        grid, resolution=0.10, origin_x=-14.4, origin_y=-10.4, scale=2.0
    )
    assert belief.shape == (20, 30)
    assert math.isclose(cell, 0.4, abs_tol=1e-6)
    assert math.isclose(ox, -28.8, abs_tol=1e-6)
    assert math.isclose(oy, -20.8, abs_tol=1e-6)
    assert belief[0, 0] == MARVEL_UNKNOWN
    assert belief[6, 6] == MARVEL_FREE
    assert belief[10, 12] == MARVEL_OCCUPIED


def test_marvel_planner_runs_pretrained_policy_and_deconflicts_fleet():
    """MARVEL PolicyNet plans cooperative, deconflicted (x, y, yaw) goals on a dark map."""
    ckpt = resolve_default_checkpoint_path()
    planner = MarvelMultiRobotPlanner(checkpoint_path=ckpt if os.path.isfile(ckpt) else None, device='cpu')
    if os.path.isfile(ckpt):
        assert planner.weights_loaded is True

    # Simulate partially opened Western bay (X in [-13.5, -5.5], Y in [-6.5, 6.5]) inside 28x20m dark map
    res = 0.10
    ox, oy = -14.4, -10.4
    grid = np.full((208, 288), -1, dtype=np.int8)
    # Free opened patch
    grid[40:168, 10:90] = 0
    # West outer wall occupied
    grid[38:170, 6:10] = 100

    poses = {
        'worker_1': (-10.0, 2.0, 0.0),
        'worker_2': (-10.0, 0.0, 0.0),
        'worker_3': (-10.0, -2.0, 0.0),
    }
    for wid, (x, y, yaw) in poses.items():
        planner.mark_robot_observation(x, y, yaw)

    plans = planner.plan_for_workers(
        ros_grid=grid,
        resolution=res,
        origin_x=ox,
        origin_y=oy,
        robot_poses_world=poses,
        exploring_workers=['worker_1', 'worker_2', 'worker_3'],
        greedy=True,
    )

    assert set(plans.keys()) == {'worker_1', 'worker_2', 'worker_3'}
    targets = []
    for wid, (tx, ty, tyaw, util, mode) in plans.items():
        assert math.isfinite(tx) and math.isfinite(ty) and math.isfinite(tyaw)
        assert -14.0 <= tx <= 14.0 and -10.0 <= ty <= 10.0
        assert -math.pi <= tyaw <= math.pi
        if planner.weights_loaded:
            assert mode == 'marvel_nn'
        targets.append((round(tx, 2), round(ty, 2)))

    # Cooperative deconfliction: exploring workers spread to distinct waypoints
    assert len(set(targets)) == 3


def test_marvel_m5_hybrid_5x5_graph_and_finetuned_weights():
    """Pure verbatim MARVEL PolicyNet uses 2-hop LOS edges, rejects ghost frontiers, and honors reserved peers."""
    ckpt = resolve_default_checkpoint_path()
    planner = MarvelMultiRobotPlanner(
        checkpoint_path=ckpt if os.path.isfile(ckpt) else None,
        device='cpu',
        edge_hop_radius=2.90,
        mask_peer_fov_frontiers=True,
        fast_guidepost_commute=True,
        utility_prior_weight=0.0,
        guidepost_prior_weight=0.0,
        min_utility=2,
    )
    if os.path.isfile(ckpt):
        assert planner.weights_loaded is True

    res = 0.10
    ox, oy = -14.4, -10.4
    grid = np.full((208, 288), -1, dtype=np.int8)
    grid[30:178, 10:140] = 0
    grid[28:180, 6:10] = 100
    # Inject a 1-cell diagonal wall crack inside already-explored West bay (must be rejected as ghost frontier)
    grid[100:102, 20:22] = -1

    poses = {
        'worker_1': (-10.0, 2.0, 0.0),
        'worker_2': (-10.0, 0.0, 0.0),
        'worker_3': (-10.0, -2.0, 0.0),
    }
    for wid, (x, y, yaw) in poses.items():
        planner.mark_robot_observation(x, y, yaw)

    # Reserve worker_1's active target and ensure worker_2 & worker_3 never duplicate it
    reserved = {'worker_1': (-6.0, 2.0, 0.0)}
    plans = planner.plan_for_workers(
        ros_grid=grid,
        resolution=res,
        origin_x=ox,
        origin_y=oy,
        robot_poses_world=poses,
        exploring_workers=['worker_2', 'worker_3'],
        greedy=True,
        reserved_targets_world=reserved,
    )
    assert set(plans.keys()) == {'worker_2', 'worker_3'}
    targets = [(round(plans[w][0], 2), round(plans[w][1], 2)) for w in ('worker_2', 'worker_3')]
    assert len(set(targets)) == 2
    assert (-6.0, 2.0) not in targets
    # Verified zero-utility explored node gets MARVEL's exact -360 deg (-1.0) encoding, never chases West crack
    assert planner.get_utility_near_world(-12.0, 0.0) == 0.0
    if planner.weights_loaded:
        assert all(plans[w][4] == 'marvel_nn' for w in ('worker_2', 'worker_3'))
        assert all(planner.last_action_probs[w] > 0.0 for w in ('worker_2', 'worker_3'))


def test_marvel_planner_coverage_sweep_when_map_fully_open():
    """Once all frontiers are gone, MARVEL switches smoothly to least-scanned coverage sweep."""
    planner = MarvelMultiRobotPlanner(checkpoint_path=None, device='cpu')
    grid = np.zeros((120, 120), dtype=np.int8)  # Fully open, zero UNKNOWN cells
    poses = {'worker_1': (-2.0, 0.0, 0.0), 'worker_2': (2.0, 0.0, 0.0)}
    plans = planner.plan_for_workers(
        ros_grid=grid,
        resolution=0.10,
        origin_x=-6.0,
        origin_y=-6.0,
        robot_poses_world=poses,
        exploring_workers=['worker_1', 'worker_2'],
    )
    assert plans['worker_1'][4] == 'coverage_sweep'
    assert plans['worker_2'][4] == 'coverage_sweep'
    assert (round(plans['worker_1'][0], 2), round(plans['worker_1'][1], 2)) != (
        round(plans['worker_2'][0], 2), round(plans['worker_2'][1], 2)
    )


def test_rgbd_box_detector_localizes_green_yellow_red_and_rejects_background():
    """Synthetic 320x240 RGB-D detects Box-1/2/3 within 0.15m and produces zero wall false positives."""
    h, w = 240, 320
    # Neutral grey warehouse background + dark slate camera bar + cyan delivery pad (NO boxes)
    rgb_empty = np.full((h, w, 3), (180, 185, 192), dtype=np.uint8)
    rgb_empty[160:220, 40:120] = (0, 165, 215)   # Cyan delivery zone
    rgb_empty[60:140, 200:260] = (65, 72, 82)    # Dark grey divider wall
    depth_empty = np.full((h, w), 2.5, dtype=np.float32)

    assert detect_boxes_in_rgbd(rgb_empty, depth_empty, robot_pose=(0.0, 2.0, 0.0)) == []

    # Place a Green Box-1 dead ahead at depth 2.0m (center at x = 0.0 + 0.05 + 2.0 + 0.15 = 2.20, y = 2.0)
    for b_type, rgb_color in (
        (1, (25, 205, 25)),     # Green
        (2, (240, 215, 25)),    # Yellow
        (3, (230, 25, 25)),     # Red
    ):
        rgb = rgb_empty.copy()
        depth = np.full((h, w), 4.8, dtype=np.float32)
        rgb[100:145, 145:175] = rgb_color
        depth[100:145, 145:175] = 2.0

        hits = detect_boxes_in_rgbd(rgb, depth, robot_pose=(0.0, 2.0, 0.0))
        assert len(hits) == 1
        det_type, wx, wy, z_front, area = hits[0]
        assert det_type == b_type
        exp_x = 0.05 + 2.0 + c.BOX_SPECS[b_type]['size'] / 2.0
        assert abs(wx - exp_x) < 0.08
        assert abs(wy - 2.0) < 0.08
        assert math.isclose(z_front, 2.0 + c.BOX_SPECS[b_type]['size'] / 2.0, abs_tol=0.05)
        assert area >= 110

    # Off-axis box at planar z=2.5m near FoV edge (u~35px -> radial ~4.0m > 3.0m) MUST be rejected
    rgb_far = rgb_empty.copy()
    depth_far = np.full((h, w), 4.8, dtype=np.float32)
    rgb_far[100:145, 20:50] = (25, 205, 25)
    depth_far[100:145, 20:50] = 2.5
    assert detect_boxes_in_rgbd(rgb_far, depth_far, robot_pose=(0.0, 2.0, 0.0)) == []


def test_camera_box_detector_blocks_dark_unknown_map_cells():
    """CameraBoxDetector never emits BoxDiscovery while the box's /map cell is still dark (-1)."""
    node = FakeRosNode()
    detected = []
    det = CameraBoxDetector(
        node=node,
        worker_id='worker_1',
        on_box_detected_cb=lambda bid, bt, x, y: detected.append((bid, bt, x, y)),
    )
    det._latest_map = np.full((208, 288), -1, dtype=np.int8)
    det._map_res = 0.10
    det._map_ox = -14.4
    det._map_oy = -10.4

    h, w = 240, 320
    rgb = np.full((h, w, 3), (180, 185, 192), dtype=np.uint8)
    rgb[100:145, 145:175] = (25, 205, 25)
    depth = np.full((h, w), 4.8, dtype=np.float32)
    depth[100:145, 145:175] = 2.0
    det._latest_rgb = rgb
    det._latest_depth = depth

    # While /map around (2.20, 2.0) is still dark (-1), even 3 frames must produce zero detections
    for seq in (1, 2, 3):
        det._frame_seq = seq
        assert det.check_nearby_boxes(0.0, 2.0, 0.0) is None
    assert len(detected) == 0

    # Once Fog-of-War illuminates that area (0), 2 frames confirm the box cleanly
    det._latest_map[118:130, 160:172] = 0
    det._frame_seq = 4
    assert det.check_nearby_boxes(0.0, 2.0, 0.0) is None
    det._frame_seq = 5
    hit = det.check_nearby_boxes(0.0, 2.0, 0.0)
    assert hit is not None and hit[1] == 1
    assert len(detected) == 1


def test_camera_box_detector_two_frame_confirmation_and_suppression():
    """CameraBoxDetector requires 2 consistent frames before emitting BoxDiscovery."""
    node = FakeRosNode()
    detected = []
    det = CameraBoxDetector(
        node=node,
        worker_id='worker_1',
        on_box_detected_cb=lambda bid, bt, x, y: detected.append((bid, bt, x, y)),
    )

    h, w = 240, 320
    rgb = np.full((h, w, 3), (180, 185, 192), dtype=np.uint8)
    rgb[100:145, 145:175] = (25, 205, 25)
    depth = np.full((h, w), 4.8, dtype=np.float32)
    depth[100:145, 145:175] = 2.0

    # Frame 1 -> pending only (not yet published)
    det._latest_rgb = rgb
    det._latest_depth = depth
    det._frame_seq = 1
    assert det.check_nearby_boxes(0.0, 2.0, 0.0) is None
    assert len(detected) == 0

    # Frame 2 -> confirmed & published once
    det._frame_seq = 2
    hit = det.check_nearby_boxes(0.0, 2.0, 0.0)
    assert hit is not None
    assert hit[1] == 1
    assert len(detected) == 1

    # Frame 3 on same box -> suppressed by spatial zone
    det._frame_seq = 3
    assert det.check_nearby_boxes(0.0, 2.0, 0.0) is None
    assert len(detected) == 1


def test_marvel_anti_ping_pong_and_branch_commit():
    """Avoid-nodes blocks A<->B ping-pong, dead-ends still exit, and oscillation commits to a branch."""
    planner = MarvelMultiRobotPlanner(
        checkpoint_path=None,
        device='cpu',
        utility_prior_weight=0.0,
        guidepost_prior_weight=0.0,
    )

    # 1. Open crossroads with symmetric unexplored North/South/East frontiers
    res = 0.10
    ox, oy = -6.0, -6.0
    grid = np.full((120, 120), -1, dtype=np.int8)
    grid[30:90, 35:85] = 0
    poses = {'worker_1': (0.0, 0.0, 0.0)}
    planner.mark_robot_observation(0.0, 0.0, 0.0)

    plans_avoid = planner.plan_for_workers(
        ros_grid=grid,
        resolution=res,
        origin_x=ox,
        origin_y=oy,
        robot_poses_world=poses,
        exploring_workers=['worker_1'],
        avoid_nodes_world={'worker_1': [(0.0, -2.0)]},
    )
    tx_a, ty_a, *_ = plans_avoid['worker_1']
    assert math.hypot(tx_a - 0.0, ty_a - (-2.0)) > 0.5

    # 2. Pick a concrete branch target and verify deterministic Dijkstra branch_commit
    branch_target = planner.pick_branch_target_world(poses['worker_1'])
    assert branch_target is not None
    plans_commit = planner.plan_for_workers(
        ros_grid=grid,
        resolution=res,
        origin_x=ox,
        origin_y=oy,
        robot_poses_world=poses,
        exploring_workers=['worker_1'],
        committed_targets_world={'worker_1': branch_target},
    )
    assert plans_commit['worker_1'][4] == 'branch_commit'

    # 3. Inside a one-way dead-end, avoid_nodes MUST NOT block exiting via West (-2.0, 0.0)
    grid_de = np.full((120, 120), -1, dtype=np.int8)
    grid_de[48:72, 25:75] = 0
    grid_de[72:76, 30:78] = 100  # North wall
    grid_de[44:48, 30:78] = 100  # South wall
    grid_de[44:76, 75:79] = 100  # East dead-end wall
    planner_de = MarvelMultiRobotPlanner(checkpoint_path=None, device='cpu')
    planner_de.mark_robot_observation(0.0, 0.0, math.pi)
    plans_de = planner_de.plan_for_workers(
        ros_grid=grid_de,
        resolution=res,
        origin_x=ox,
        origin_y=oy,
        robot_poses_world={'worker_1': (0.0, 0.0, math.pi)},
        exploring_workers=['worker_1'],
        avoid_nodes_world={'worker_1': [(-2.0, 0.0)]},
    )
    assert plans_de['worker_1'][0] < -1.0

    # 4. Oscillation detector & arrival+heading-sweep gate unit contracts
    assert is_goal_oscillating([(0.0, 2.0), (0.0, -2.0), (0.0, 2.0), (0.0, -2.0)])
    assert is_goal_oscillating([(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0), (0.0, 0.0), (2.0, 0.0)])
    assert not is_goal_oscillating([(0.0, 0.0), (2.0, 0.0), (4.0, 0.0), (6.0, 0.0)])

    # Do NOT replan mid-transit at dist=0.65m; DO replan after arrival+sweep or dwell timeout
    assert not should_replan_worker(0.65, 0.1, 0.0, 4.0, 12.0, 8.0, True)
    assert should_replan_worker(0.30, 0.15, 0.5, 4.0, 12.0, 8.0, True)
    assert should_replan_worker(0.45, 1.50, 2.3, 4.0, 12.0, 8.0, True)


def test_marvel_adapter_progress_timeout_and_peer_pose_discount():
    """Progress-aware timeouts protect 2-hop targets and active peer pose discounts prevent luring."""
    dyn_t = compute_goal_commit_timeout(4.5)
    assert dyn_t >= 22.0
    # Smoothly progressing at t=14s must NOT trigger mid-transit cutoff
    assert not should_replan_worker(
        1.8, 0.2, 0.0, 14.0, 18.0, 10.0, True,
        commit_timeout_sec=dyn_t, no_progress_sec=0.5,
    )
    # Genuine stall (>= 8.0s without progress) MUST trigger replanning
    assert should_replan_worker(
        1.8, 0.2, 0.0, 10.0, 18.0, 10.0, True,
        commit_timeout_sec=dyn_t, no_progress_sec=8.5,
    )

    # Peer-pose discount steers worker_1 to its West frontier instead of worker_2's East area
    planner = MarvelMultiRobotPlanner(checkpoint_path=None, device='cpu')
    grid = np.full((120, 200), -1, dtype=np.int8)
    grid[40:80, 20:180] = 0
    poses = {'worker_1': (-2.0, 0.0, math.pi), 'worker_2': (2.0, 0.0, 0.0)}
    for wid, (px, py, pyaw) in poses.items():
        planner.mark_robot_observation(px, py, pyaw)
    plans = planner.plan_for_workers(
        ros_grid=grid,
        resolution=0.10,
        origin_x=-10.0,
        origin_y=-6.0,
        robot_poses_world=poses,
        exploring_workers=['worker_1'],
        reserved_targets_world={'worker_2': (6.0, 0.0, 0.0)},
    )
    assert plans['worker_1'][0] < 0.0


def test_marvel_explorer_new_goal_during_align_sweep_never_poisons_completed_goal(monkeypatch):
    """A new goal arriving during align_heading sweep must never be poisoned into _completed_goal."""
    from colony_worker import marvel_explorer

    sent_goals = []

    class _DummyFuture:
        def add_done_callback(self, _cb):
            pass

    class _DummyNavClient:
        def __init__(self, *_args, **_kwargs):
            pass

        def server_is_ready(self):
            return True

        def send_goal_async(self, goal_msg):
            sent_goals.append((
                float(goal_msg.pose.pose.position.x),
                float(goal_msg.pose.pose.position.y),
            ))
            return _DummyFuture()

    monkeypatch.setattr(marvel_explorer, 'ActionClient', _DummyNavClient)

    node = FakeRosNode()
    pose = [0.0, 0.0, 0.0]
    explorer = marvel_explorer.MarvelExplorer(
        node=node,
        worker_id='worker_3',
        get_pose_cb=lambda: tuple(pose),
        publish_vel_cb=lambda _t: None,
    )
    explorer.is_active = True
    explorer._initial_sweep_done = True

    def _make_pose_msg(x: float, y: float, yaw: float) -> PoseStamped:
        msg = PoseStamped()
        msg.pose.position.x = float(x)
        msg.pose.position.y = float(y)
        msg.pose.orientation.z = math.sin(yaw / 2.0)
        msg.pose.orientation.w = math.cos(yaw / 2.0)
        return msg

    # 1. Nearby goal enters align_heading with _dispatched_goal=None
    g_old = (0.0, 0.0, 1.0)
    explorer._marvel_goal_callback(_make_pose_msg(*g_old))
    assert explorer._sweep_mode == 'align_heading'
    assert explorer._sweeping_goal == g_old

    # 2. Distant goal arrives mid-sweep
    g_new = (2.8, -2.0, -0.5)
    explorer._marvel_goal_callback(_make_pose_msg(*g_new))
    assert explorer._latest_marvel_goal == g_new

    # 3. Align sweep finishes -> _completed_goal records g_old, NOT g_new
    pose[2] = 1.0
    explorer._sweep_tick()
    assert explorer._completed_goal == g_old
    assert explorer._sweep_mode == ''

    # 4. Next send dispatches g_new to Nav2 immediately
    explorer._on_delay_send()
    assert len(sent_goals) == 1
    assert sent_goals[0] == (2.8, -2.0)


def test_extract_frontiers_rejects_wall_backed_seams_and_specks():
    """Real doorways produce frontiers, whereas 1-cell wall-backed seams and tiny specks yield zero."""
    # 1. Real room doorway (>= 6 cells wide leading into deep UNKNOWN volume)
    belief_room = np.full((30, 30), MARVEL_UNKNOWN, dtype=np.uint8)
    belief_room[5:25, 5:15] = MARVEL_FREE
    pts_room = extract_frontiers_marvel(belief_room, origin_x=0.0, origin_y=0.0, cell_size=0.4)
    assert pts_room.shape[0] > 0

    # 2. Fully explored arena leaving ONLY a 1-cell wall-backed seam & isolated 2-cell corner speck
    belief_done = np.full((30, 30), MARVEL_FREE, dtype=np.uint8)
    belief_done[0, :] = MARVEL_OCCUPIED
    belief_done[-1, :] = MARVEL_OCCUPIED
    belief_done[:, 0] = MARVEL_OCCUPIED
    belief_done[:, -1] = MARVEL_OCCUPIED
    # 1-cell-thick dark sliver directly along mapped north wall
    belief_done[1, 4:14] = MARVEL_UNKNOWN
    # Isolated 2-cell corner speck
    belief_done[25, 25:27] = MARVEL_UNKNOWN
    pts_done = extract_frontiers_marvel(belief_done, origin_x=0.0, origin_y=0.0, cell_size=0.4)
    assert pts_done.shape[0] == 0


def test_exploration_completion_tracker_box_agnostic_triggers():
    """Completion tracker triggers solely from zero-frontier debounce or high-coverage plateau."""
    # 1. Zero-frontier trigger after min_elapsed, min_explored_cells, and 4.0s hold
    tr = ExplorationCompletionTracker()
    assert not tr.update(5.0, 0.0, 5000, 86400, 0, 0.0, 3)      # < 15s startup guard
    assert not tr.update(20.0, 0.0, 1200, 86400, 0, 0.0, 3)     # < 2500 cells guard
    assert not tr.update(25.0, 0.0, 10000, 86400, 0, 0.0, 3)    # starts 4s debounce
    assert not tr.update(28.5, 0.0, 10000, 86400, 0, 0.0, 3)    # 3.5s < 4.0s
    assert tr.update(29.2, 0.0, 10000, 86400, 0, 0.0, 3)        # >= 4.0s -> complete!
    assert tr.update(35.0, 0.0, 10000, 86400, 5, 10.0, 3)       # latched True

    # 2. Plateau trigger resets on real growth, then completes after 25s stall at >=85% & low utility
    tr2 = ExplorationCompletionTracker()
    assert not tr2.update(40.0, 0.0, 76000, 86400, 4, 2.5, 2)   # starts plateau timer (~88%)
    assert not tr2.update(60.0, 0.0, 77000, 86400, 4, 2.5, 2)   # grew +1000 cells -> resets timer!
    assert not tr2.update(70.0, 0.0, 77050, 86400, 4, 2.5, 2)   # only 10s since reset
    assert tr2.update(86.0, 0.0, 77060, 86400, 4, 2.5, 2)       # >= 25s stagnation -> complete!
