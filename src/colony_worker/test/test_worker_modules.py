"""Unit tests for Colony-OS worker path computation, convoy trail, and pacing."""

import math
from pathlib import Path
import sys
from types import SimpleNamespace

from action_msgs.msg import GoalStatus
from std_msgs.msg import Bool

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from colony_config import config as c  # noqa: E402
from colony_worker.convoy_controller import (  # noqa: E402
    LeaderTrail,
    compute_follower_cmd,
    compute_leader_speed_limit,
    compute_non_peer_lidar_clearance,
    should_fallback_convoy_to_nav2,
)
from colony_worker.worker_node import (  # noqa: E402
    WorkerNode,
    compute_path_length,
    delivery_progress_remaining,
    evaluate_convoy_pacing,
)
from tests.e2e.helpers.fake_ros_node import FakeRosNode  # noqa: E402


def test_compute_path_length_cases():
    def _p(x, y):
        return SimpleNamespace(pose=SimpleNamespace(position=SimpleNamespace(x=x, y=y)))

    assert compute_path_length([]) == -1.0
    assert compute_path_length([_p(2.0, -1.0)]) == 0.0
    assert math.isclose(
        compute_path_length([_p(0.0, 0.0), _p(3.0, 4.0), _p(3.0, 6.0)]),
        7.0,
        rel_tol=1e-6,
    )


def test_delivery_progress_remaining_and_convoy_pacing():
    gx, gy = c.DELIVERY_GOAL
    rem_front = delivery_progress_remaining(-3.0, 2.0, gx, gy)
    rem_back = delivery_progress_remaining(2.0, 2.0, gx, gy)
    assert rem_back > rem_front

    poses = {
        'worker_1': (-2.0, 2.0),
        'worker_2': (-1.2, 2.0),
        'worker_3': (-0.4, 2.0),
    }
    coalition = ['worker_1', 'worker_2', 'worker_3']
    act_1, sep_1 = evaluate_convoy_pacing('worker_1', coalition, poses, c.DELIVERY_GOAL, 0.0, False, 0.0, False)
    act_3, _ = evaluate_convoy_pacing('worker_3', coalition, poses, c.DELIVERY_GOAL, 0.0, False, 0.0, False)
    assert act_1 == 'HOLD' and math.isclose(sep_1, 1.6, rel_tol=1e-5)
    assert act_3 == 'NONE'

    # Inside delivery zone always releases hold
    zone_poses = {
        'worker_1': (gx, gy - 0.5),
        'worker_2': (gx, gy + 0.5),
        'worker_3': (gx + 0.5, gy),
    }
    act_zone, _ = evaluate_convoy_pacing('worker_1', coalition, zone_poses, c.DELIVERY_GOAL, 0.0, True, 0.2, False)
    assert act_zone == 'RESUME'


def test_leader_trail_follower_tracks_curved_bypass():
    trail = LeaderTrail(sample_dist=0.04)
    waypoints = [
        (3.10, 3.90), (2.95, 4.10), (2.75, 4.35), (2.50, 4.50),
        (2.25, 4.50), (2.00, 4.30), (1.80, 4.05),
    ]
    t = 0.0
    for x, y in waypoints:
        trail.update(x, y, t)
        t += 0.5

    vx, wz, reached, is_direct = compute_follower_cmd(
        mx=3.00, my=3.95, myaw=math.pi,
        rank=1, coalition_size=2, trail=trail,
        coalition_peer_poses={'worker_3': (1.80, 4.05)},
        predecessor_id='worker_3',
        final_target=(c.DELIVERY_GOAL[0], 0.50),
        leader_pose=(1.80, 4.05),
        leader_in_delivery_zone=False,
        lidar_clearances=(5.0, 5.0, 5.0),
        is_direct_final=False,
    )
    assert not reached and not is_direct
    assert vx > 0.10
    assert wz < 0.0


def test_follower_depth_scan_ignores_peer_but_shields_obstacle():
    # 120-degree depth_scan [-pi/3, +pi/3] with 121 rays
    n_rays = 121
    angle_min = -math.pi / 3.0
    angle_inc = (2.0 * math.pi / 3.0) / (n_rays - 1)
    ranges = [5.0] * n_rays
    # Peer dead ahead at 0.45m (index 60) -> world (1.50, 0.0)
    ranges[60] = 0.45
    # Obstacle at -45 deg (index 15) at 0.30m -> well outside peer mask radius
    ranges[15] = 0.30

    d_center, d_left, d_right = compute_non_peer_lidar_clearance(
        ranges=ranges, angle_min=angle_min, angle_increment=angle_inc,
        range_min=0.15, range_max=5.0,
        robot_pose=(1.0, 0.0, 0.0),
        coalition_peer_poses=[(1.50, 0.0)],
    )
    assert d_center == 5.0
    assert math.isclose(d_right, 0.30, abs_tol=1e-3)
    assert d_left == 5.0


def test_leader_speed_limit_and_direct_final_delivery():
    gx, gy = c.DELIVERY_GOAL
    # 2-robot pair within natural 1.15m span -> 0.0 (full cruise speed)
    assert compute_leader_speed_limit((1.0, 4.0), [(2.05, 4.0)], c.DELIVERY_GOAL, 2) == 0.0
    # 3-robot heavy coalition at gather-triangle span 1.20m -> 0.0 (no startup crawl!)
    assert compute_leader_speed_limit((1.0, 4.0), [(1.6, 4.0), (2.2, 4.0)], c.DELIVERY_GOAL, 3) == 0.0
    # Moderate lag beyond s_full -> smooth reduced speed >= 0.20 m/s
    v_mid = compute_leader_speed_limit((1.0, 4.0), [(2.60, 4.0)], c.DELIVERY_GOAL, 2)
    assert 0.20 < v_mid < 0.44
    v_heavy_far = compute_leader_speed_limit((1.0, 4.0), [(2.0, 4.0), (4.0, 4.0)], c.DELIVERY_GOAL, 3)
    assert math.isclose(v_heavy_far, 0.20, abs_tol=1e-4)
    # Inside Home Base -> full speed restored
    assert compute_leader_speed_limit((gx + 0.5, gy), [(gx + 3.0, gy)], c.DELIVERY_GOAL, 2) == 0.0

    # Verify Rank-2 clean wakeup queuing behind Rank-1 when trail < 0.70m
    short_trail = LeaderTrail()
    short_trail.reset(1.0, 2.0, 0.0)
    short_trail.update(1.3, 2.0, 0.5)
    vx_r2, wz_r2, reached_r2, _ = compute_follower_cmd(
        mx=2.2, my=2.0, myaw=math.pi,
        rank=2, coalition_size=3, trail=short_trail,
        coalition_peer_poses={'worker_1': (1.3, 2.0), 'worker_2': (1.6, 2.0)},
        predecessor_id='worker_2',
        final_target=(gx, gy),
        leader_pose=(1.3, 2.0),
        leader_in_delivery_zone=False,
        lidar_clearances=(4.5, 4.5, 4.5),
        is_direct_final=False,
    )
    assert not reached_r2
    assert vx_r2 > 0.15

    trail = LeaderTrail()
    trail.reset(gx, gy - 0.5, 0.0)
    vx, wz, reached, is_direct = compute_follower_cmd(
        mx=gx + 0.10, my=gy + 0.45, myaw=math.pi,
        rank=1, coalition_size=2, trail=trail,
        coalition_peer_poses={'worker_1': (gx, gy - 0.5)},
        predecessor_id='worker_1',
        final_target=(gx, gy + 0.5),
        leader_pose=(gx, gy - 0.5),
        leader_in_delivery_zone=True,
        lidar_clearances=(4.5, 4.5, 4.5),
        is_direct_final=True,
    )
    assert is_direct is True
    assert reached is True
    assert vx == 0.0 and wz == 0.0


def test_worker_return_home_and_park_transitions():
    """Exploring worker returns to configured start pose and parks IDLE upon exploration complete."""
    assert c.TOPIC_EXPLORATION_COMPLETE == '/exploration_complete'

    w = WorkerNode.__new__(WorkerNode)
    fake_clock = FakeRosNode()._clock
    fake_clock.sim_time_sec = 50.0
    w.worker_id = 'worker_2'
    w.state = c.WorkerState.EXPLORING
    w.has_valid_pose = True
    w.current_x = 4.0
    w.current_y = 3.0
    w.current_yaw = 0.0
    w.active_box_id = ''
    w.current_task_id = ''
    w.current_phase = ''
    w.is_recovering = False
    w.exploration_complete = False
    w.is_returning_home = False
    w.is_parked_home = False
    w.task_goal_handle = None
    w._nav_goal_seq = 0
    w._convoy_follower_active = False
    w._leader_speed_limit_last = 0.0
    w.coalition_workers = []
    w.delivery_idle_start_time = 0.0
    w.waiting_start_time = 0.0

    nav_calls = []
    patrol_calls = []
    w.get_clock = lambda: fake_clock
    w.get_logger = lambda: FakeRosNode()._logger
    w._cancel_timer = lambda _name: None
    w._cancel_recovery_timers = lambda: None
    w._reset_convoy_state = lambda: None
    w._cancel_task_goal = lambda: None
    w._stop_motion = lambda: None
    w._publish_status = lambda: None
    w.explorer = SimpleNamespace(
        stop_patrol=lambda: patrol_calls.append('stop'),
        start_patrol=lambda **_kw: patrol_calls.append('start'),
    )
    w._navigate_to_target = lambda tx, ty, phase, **_kw: nav_calls.append((tx, ty, phase))

    w._exploration_complete_callback(Bool(data=True))
    hx, hy, _ = c.ROBOT_START_POSITIONS['worker_2']
    assert w.exploration_complete is True
    assert w.is_returning_home is True
    assert w.is_parked_home is False
    assert nav_calls == [(hx, hy, 'RETURN_HOME')]
    assert patrol_calls == ['stop']

    # Arrival at start pose finishes parking cleanly in IDLE
    w.current_x, w.current_y = hx, hy
    fut = SimpleNamespace(result=lambda: SimpleNamespace(status=GoalStatus.STATUS_SUCCEEDED))
    w._task_result_callback('RETURN_HOME', hx, hy, w._nav_goal_seq, fut)
    assert w.is_returning_home is False
    assert w.is_parked_home is True
    assert w.state == c.WorkerState.IDLE

    # Calling resume_exploration after a late task must route back home, not restart MARVEL patrol
    w.current_x, w.current_y = 2.0, 1.0
    w.is_parked_home = False
    w.resume_exploration()
    assert len(nav_calls) == 2
    assert patrol_calls.count('start') == 0


def test_convoy_follower_net_progress_nav2_fallback():
    """Follower making <0.45m net progress over 15s (e.g., oscillating) triggers Nav2 fallback."""
    # Uninitialized anchor requests reset without fallback
    assert should_fallback_convoy_to_nav2((2.0, 3.0), None, 0.0, True) == (False, True)

    # Normal net progress >= 0.45m resets anchor without fallback
    assert should_fallback_convoy_to_nav2((2.6, 3.0), (2.0, 3.0), 4.0, True) == (False, True)

    # Local +/-0.12m oscillation before timeout keeps monitoring
    assert should_fallback_convoy_to_nav2((2.12, 3.0), (2.0, 3.0), 10.0, True) == (False, False)

    # Local +/-0.12m oscillation reaching >= 15s triggers Nav2 fallback
    assert should_fallback_convoy_to_nav2((1.88, 3.0), (2.0, 3.0), 16.0, True) == (True, True)

    # Paused convoy (expects_motion=False) resets anchor without false-positive fallback
    assert should_fallback_convoy_to_nav2((2.05, 3.0), (2.0, 3.0), 25.0, False) == (False, True)
