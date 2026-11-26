"""Unit tests for Colony-OS worker detection, LOS, path computation, and timer cleanup."""

import math
from pathlib import Path
import sys
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[3]
E2E_HELPERS_PARENT = str(REPO_ROOT)
if E2E_HELPERS_PARENT not in sys.path:
    sys.path.insert(0, E2E_HELPERS_PARENT)

from colony_config import config as c  # noqa: E402
from colony_worker.box_detector import BoxDetector, _is_blocked_by_shelf  # noqa: E402
from colony_worker.explorer import pick_least_visited_waypoint  # noqa: E402
from colony_worker.worker_node import (  # noqa: E402
    compute_path_length,
    delivery_progress_remaining,
    evaluate_convoy_pacing,
)
from tests.e2e.helpers.fake_ros_node import FakeRosNode  # noqa: E402


def test_box_detector_honors_seed_and_param():
    """BoxDetector resolves active seed cleanly from explicit arg or ROS param."""
    det1 = BoxDetector(FakeRosNode(params={'random_seed': 1}), 'worker_1')
    det2 = BoxDetector(FakeRosNode(params={'random_seed': 2}), 'worker_1')

    xy1 = {k: (round(v[0], 3), round(v[1], 3), v[2]) for k, v in det1.known_boxes.items()}
    xy2 = {k: (round(v[0], 3), round(v[1], 3), v[2]) for k, v in det2.known_boxes.items()}

    assert xy1 == c.get_ground_truth_box_positions(seed=1)
    assert xy2 == c.get_ground_truth_box_positions(seed=2)
    assert xy1 != xy2


def test_box_detector_shelf_los_vs_open_staging():
    """LOS is blocked across shelves in X=[-2,4] and allowed in East/West open staging."""
    assert _is_blocked_by_shelf(1.0, 3.7, 1.0, 2.3) is True
    assert _is_blocked_by_shelf(5.5, 3.2, 5.5, 2.0) is False
    assert _is_blocked_by_shelf(-3.5, 3.2, -3.5, 2.0) is False

    det = BoxDetector(FakeRosNode(params={'random_seed': 1}), 'worker_1', seed=1)
    det.known_boxes = {'box_light_1': (1.0, 2.3, 1, 0.0)}
    assert det.check_nearby_boxes(1.0, 3.7) is None

    det.known_boxes = {'box_light_1': (5.5, 2.0, 1, 0.0)}
    hit = det.check_nearby_boxes(5.5, 3.2)
    assert hit is not None and hit[0] == 'box_light_1'


def test_box_detector_radius_and_unmark_semantics():
    """Detection respects radius boundary and unmark_box_discovered preserves completed boxes."""
    det = BoxDetector(FakeRosNode(), 'worker_1', seed=1)
    det.known_boxes = {
        'box_light_1': (0.0, 2.0, 1, 0.0),
        'box_light_2': (5.5, 0.0, 1, 0.0),
    }

    assert det.check_nearby_boxes(c.DETECTION_RADIUS + 0.01, 2.0) is None
    assert det.check_nearby_boxes(c.DETECTION_RADIUS - 0.01, 2.0) is not None
    assert 'box_light_1' in det.discovered_boxes

    det.unmark_box_discovered('box_light_1')
    assert 'box_light_1' not in det.discovered_boxes

    det.mark_box_completed('box_light_2')
    det.unmark_box_discovered('box_light_2')
    assert 'box_light_2' in det.discovered_boxes


def test_compute_path_length_cases():
    """Path helper handles empty, singleton, and multi-point paths accurately."""
    def _p(x, y):
        return SimpleNamespace(pose=SimpleNamespace(position=SimpleNamespace(x=x, y=y)))

    assert compute_path_length([]) == -1.0
    assert compute_path_length([_p(2.0, -1.0)]) == 0.0
    assert math.isclose(
        compute_path_length([_p(0.0, 0.0), _p(3.0, 4.0), _p(3.0, 6.0)]),
        7.0,
        rel_tol=1e-6,
    )


def test_delivery_progress_remaining_monotonic_and_continuous():
    """Corridor progress ignores lateral Y jitter and joins Euclidean distance smoothly."""
    gx, gy = c.DELIVERY_GOAL
    rem_front = delivery_progress_remaining(1.0, 4.2, gx, gy, corridor_y=4.0)
    rem_back = delivery_progress_remaining(1.5, 3.6, gx, gy, corridor_y=4.0)
    assert rem_back > rem_front

    rem_at_exit = delivery_progress_remaining(-2.15, 4.0, gx, gy, corridor_y=4.0)
    rem_open = delivery_progress_remaining(-2.16, 4.0, gx, gy, corridor_y=4.0)
    assert abs(rem_at_exit - rem_open) < 0.02


def test_evaluate_convoy_pacing_never_deadlocks_three_robots():
    """Rearmost robot never holds; timeout triggers cooldown and delivery zone releases."""
    poses = {
        'worker_1': (1.0, 4.0),   # Front
        'worker_2': (1.8, 4.0),   # Middle (0.8m behind front)
        'worker_3': (2.6, 4.0),   # Rearmost (1.6m behind front, 0.8m behind middle)
    }
    coalition = ['worker_1', 'worker_2', 'worker_3']

    act_1, sep_1 = evaluate_convoy_pacing(
        'worker_1', coalition, poses, c.DELIVERY_GOAL, 4.0, False, 0.0, False
    )
    act_2, _ = evaluate_convoy_pacing(
        'worker_2', coalition, poses, c.DELIVERY_GOAL, 4.0, False, 0.0, False
    )
    act_3, _ = evaluate_convoy_pacing(
        'worker_3', coalition, poses, c.DELIVERY_GOAL, 4.0, False, 0.0, False
    )
    assert act_1 == 'HOLD' and math.isclose(sep_1, 1.6, rel_tol=1e-5)
    assert act_2 == 'HOLD'
    assert act_3 == 'NONE'  # Rearmost always advances!

    # Timeout resumes and in_cooldown blocks immediate re-hold
    act_to, _ = evaluate_convoy_pacing(
        'worker_1', coalition, poses, c.DELIVERY_GOAL, 4.0, True, 2.0, False
    )
    assert act_to == 'RESUME_TIMEOUT'
    act_cd, _ = evaluate_convoy_pacing(
        'worker_1', coalition, poses, c.DELIVERY_GOAL, 4.0, False, 0.0, True
    )
    assert act_cd == 'NONE'

    # Modest 0.70m separation does not trigger unnecessary hold
    close_poses = {
        'worker_1': (1.0, 4.0),
        'worker_2': (1.70, 4.0),
    }
    act_close, _ = evaluate_convoy_pacing(
        'worker_1', ['worker_1', 'worker_2'], close_poses, c.DELIVERY_GOAL, 4.0, False, 0.0, False
    )
    assert act_close == 'NONE'

    # Inside delivery zone always releases hold
    zone_poses = {
        'worker_1': (-5.0, -0.5),
        'worker_2': (-5.0, 0.5),
        'worker_3': (-4.2, 0.0),
    }
    act_zone, _ = evaluate_convoy_pacing(
        'worker_1', coalition, zone_poses, c.DELIVERY_GOAL, 4.0, True, 0.2, False
    )
    assert act_zone == 'RESUME'

    # Corridor robot never holds for a peer that already cleared further west despite lateral swing
    exit_poses = {
        'worker_1': (-4.70, 0.0),
        'worker_2': (-1.68, 3.96),
        'worker_3': (-2.40, 4.54),
    }
    act_rear, _ = evaluate_convoy_pacing(
        'worker_2', coalition, exit_poses, c.DELIVERY_GOAL, 4.0, False, 0.0, False
    )
    assert act_rear == 'NONE'


def test_explorer_selects_least_visited_nearest_waypoint():
    """Resuming from delivery zone prioritizes unvisited corridor waypoints nearby."""
    waypoints = c.WORKER_WAYPOINTS['worker_3']
    visits = [1, 3, 0, 0]
    idx = pick_least_visited_waypoint(waypoints, visits, -5.2, 0.0)
    assert idx == 3  # (-1.5, -4.0) is closest unvisited to delivery zone
    visits[3] = 1
    next_idx = pick_least_visited_waypoint(
        waypoints, visits, waypoints[3][0], waypoints[3][1], exclude_idx=3
    )
    assert next_idx == 2  # Sweeps east along Y=-4.0 to (5.5, -4.0)


def test_explorer_expands_to_global_corridors_after_sector_sweep():
    """Once all regional waypoints are reached once, explorer expands to unvisited corridors."""
    from colony_worker.explorer import RegionalExplorer

    orig_len = len(c.WORKER_WAYPOINTS['worker_1'])
    explorer = RegionalExplorer.__new__(RegionalExplorer)
    explorer.worker_id = 'worker_1'
    explorer.waypoints = list(c.WORKER_WAYPOINTS['worker_1'])
    explorer.visit_attempts = [1] * len(explorer.waypoints)
    explorer.current_idx = 0
    explorer._expanded_to_global = False

    chosen = explorer.select_least_visited_waypoint(5.5, 2.0, exclude_idx=2)
    assert explorer._expanded_to_global is True
    assert len(explorer.waypoints) > orig_len
    assert len(c.WORKER_WAYPOINTS['worker_1']) == orig_len
    assert explorer.visit_attempts[chosen] == 0


def test_leader_trail_follower_bypasses_floor_box_on_same_side():
    """Follower tracks curved leader trail around a floor box instead of cutting through it."""
    from colony_worker.convoy_controller import LeaderTrail, compute_follower_cmd

    trail = LeaderTrail(sample_dist=0.04)
    # Leader curves north around box_light_2 at (2.46, 3.88) via Y=4.50
    waypoints = [
        (3.10, 3.90), (2.95, 4.10), (2.75, 4.35), (2.50, 4.50),
        (2.25, 4.50), (2.00, 4.30), (1.80, 4.05),
    ]
    t = 0.0
    for x, y in waypoints:
        trail.update(x, y, t)
        t += 0.5

    # Follower entering bend at (3.00, 3.95) facing west (pi) must steer north (+wz) along curve
    vx, wz, reached, is_direct = compute_follower_cmd(
        mx=3.00, my=3.95, myaw=math.pi,
        rank=1, coalition_size=2, trail=trail,
        coalition_peer_poses={'worker_3': (1.80, 4.05)},
        predecessor_id='worker_3',
        final_target=(-5.2, 0.45),
        leader_pose=(1.80, 4.05),
        leader_in_delivery_zone=False,
        lidar_clearances=(3.5, 3.5, 3.5),
        is_direct_final=False,
    )
    assert not reached and not is_direct
    assert vx > 0.10
    assert wz < 0.0  # Facing west (pi), steering north (+Y) is clockwise (negative wz)


def test_follower_lidar_ignores_coalition_peer_but_shields_floor_box():
    """Non-peer lidar clearance masks teammate hits while detecting floor boxes."""
    from colony_worker.convoy_controller import compute_non_peer_lidar_clearance

    # 360 rays [-pi, +pi], ray 180 points dead ahead (0 rad)
    ranges = [3.5] * 360
    angle_min = -math.pi
    angle_inc = (2.0 * math.pi) / 360.0
    # Put a teammate 0.45 m dead ahead at (1.45, 0.0) when robot is at (1.0, 0.0, yaw=0)
    ranges[180] = 0.45
    # Put an actual box 0.30 m to the front-right (-30 deg -> index 150)
    ranges[150] = 0.30

    d_center, d_left, d_right = compute_non_peer_lidar_clearance(
        ranges=ranges, angle_min=angle_min, angle_increment=angle_inc,
        range_min=0.12, range_max=3.5,
        robot_pose=(1.0, 0.0, 0.0),
        coalition_peer_poses=[(1.45, 0.0)],
    )
    assert d_center == 3.5  # Teammate filtered out
    assert math.isclose(d_right, 0.30, abs_tol=1e-3)  # Floor box detected
    assert d_left == 3.5


def test_leader_speed_limit_smooth_ramp_and_never_zero_in_corridor():
    """Leader smoothly scales speed down when followers lag without cancelling Nav2."""
    from colony_worker.convoy_controller import compute_leader_speed_limit

    # Cohesive 2-robot pair -> 0.0 (unlimited / full 0.30 m/s)
    assert compute_leader_speed_limit((1.0, 4.0), [(1.50, 4.0)], c.DELIVERY_GOAL, 2) == 0.0
    # Moderate lag -> intermediate reduced speed
    v_mid = compute_leader_speed_limit((1.0, 4.0), [(1.77, 4.0)], c.DELIVERY_GOAL, 2)
    assert 0.05 < v_mid < 0.30
    # Large lag -> slow crawl (still > 0 so Nav2 never cancels or blocks exit)
    v_crawl = compute_leader_speed_limit((1.0, 4.0), [(2.10, 4.0)], c.DELIVERY_GOAL, 2)
    assert v_crawl == 0.05
    # Inside delivery zone -> full speed restored
    assert compute_leader_speed_limit((-4.5, 0.0), [(-3.2, 0.0)], c.DELIVERY_GOAL, 2) == 0.0


def test_follower_switches_to_direct_final_delivery_west_of_shelves():
    """Follower transitions cleanly to final offset west of X=-3.15 and stops on arrival."""
    from colony_worker.convoy_controller import LeaderTrail, compute_follower_cmd

    trail = LeaderTrail()
    trail.reset(-4.5, 0.0, 0.0)

    vx, wz, reached, is_direct = compute_follower_cmd(
        mx=-3.40, my=0.80, myaw=math.pi,
        rank=1, coalition_size=2, trail=trail,
        coalition_peer_poses={'worker_1': (-5.20, -0.45)},
        predecessor_id='worker_1',
        final_target=(-5.20, 0.45),
        leader_pose=(-5.20, -0.45),
        leader_in_delivery_zone=True,
        lidar_clearances=(3.5, 3.5, 3.5),
        is_direct_final=False,
    )
    assert is_direct is True
    assert reached is False
    assert vx > 0.10

    vx2, wz2, reached2, _ = compute_follower_cmd(
        mx=-5.10, my=0.40, myaw=math.pi,
        rank=1, coalition_size=2, trail=trail,
        coalition_peer_poses={'worker_1': (-5.20, -0.45)},
        predecessor_id='worker_1',
        final_target=(-5.20, 0.45),
        leader_pose=(-5.20, -0.45),
        leader_in_delivery_zone=True,
        lidar_clearances=(3.5, 3.5, 3.5),
        is_direct_final=True,
    )
    assert reached2 is True
    assert vx2 == 0.0 and wz2 == 0.0
