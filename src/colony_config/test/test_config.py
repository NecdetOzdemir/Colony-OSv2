"""Unit tests for colony_config.config invariants, MARVEL arena, box placement, and K5 offsets."""

import math
import pytest

from colony_config import config as c


def test_section1_fleet_and_topic_invariants():
    assert c.WORKER_IDS == ['worker_1', 'worker_2', 'worker_3']
    assert c.ROBOT_START_POSITIONS == {
        'worker_1': (-14.0, 2.0, 0.0),
        'worker_2': (-14.0, 0.0, 0.0),
        'worker_3': (-14.0, -2.0, 0.0),
    }

    assert c.TOPIC_BOX_DISCOVERED == '/box_discovered'
    assert c.TOPIC_WORKER_STATUS == '/worker_status'
    assert c.TOPIC_BID_REQUEST == '/bid_request'
    assert c.TOPIC_BID_RESPONSE == '/bid_response'
    assert c.TOPIC_TASK_ASSIGNMENT == '/task_assignment'
    assert c.TOPIC_MAP == '/map'
    assert c.TOPIC_FOV_MARKERS == '/fov_cones'
    assert c.TOPIC_MARVEL_MARKERS == '/marvel_markers'

    assert c.CSV_COLUMNS == [
        'run_id',
        'algorithm_mode',
        'task_id',
        'box_id',
        'box_type',
        'assigned_workers',
        'discovery_time_sec',
        'gather_complete_time_sec',
        'delivery_complete_time_sec',
        'total_task_duration_sec',
        'coalition_wait_time_sec',
        'total_distance_traveled_m',
        'decision_time_ms',
    ]
    assert len(c.CSV_COLUMNS) == 13


def test_section1_warehouse_camera_and_box_invariants():
    assert c.WAREHOUSE_X_BOUNDS == (-18.0, 18.0)
    assert c.WAREHOUSE_Y_BOUNDS == (-12.0, 12.0)
    assert c.WAREHOUSE_WIDTH == 36.0
    assert c.WAREHOUSE_HEIGHT == 24.0
    assert c.DELIVERY_GOAL == (-15.0, 0.0)
    assert c.CAMERA_HFOV_DEG == 120.0
    assert c.MARVEL_SCALE == 2.0
    assert c.ROBOT_MAX_LINEAR_VEL == 0.50
    assert c.ALGORITHM_MODE == c.AlgorithmMode.AUCTION
    assert c.MIN_BOX_DISTANCE == 2.5
    assert c.TOTAL_BOX_COUNT == 10

    assert len(c.OBSTACLES) == 23
    assert c.SHELVES == c.OBSTACLES
    for obs in c.OBSTACLES:
        assert obs['x_bounds'][0] < obs['x_bounds'][1]
        assert obs['y_bounds'][0] < obs['y_bounds'][1]
    for wid, wps in c.WORKER_WAYPOINTS.items():
        assert len(wps) >= 3, f'{wid} missing waypoints'
        for wx, wy in wps:
            assert not c.is_point_inside_obstacle(wx, wy)
            assert not c.is_point_outside_warehouse(wx, wy)

    assert c.BOX_SPECS[1]['size'] == 0.3
    assert c.BOX_SPECS[1]['mass'] == 5.0
    assert c.BOX_SPECS[1]['required_robots'] == 1
    assert c.BOX_SPECS[1]['count'] == 4

    assert c.BOX_SPECS[2]['size'] == 0.4
    assert c.BOX_SPECS[2]['mass'] == 15.0
    assert c.BOX_SPECS[2]['required_robots'] == 2
    assert c.BOX_SPECS[2]['count'] == 4

    assert c.BOX_SPECS[3]['size'] == 0.5
    assert c.BOX_SPECS[3]['mass'] == 30.0
    assert c.BOX_SPECS[3]['required_robots'] == 3
    assert c.BOX_SPECS[3]['count'] == 2

    assert sum(spec['count'] for spec in c.BOX_SPECS.values()) == c.TOTAL_BOX_COUNT


def test_ground_truth_box_positions_deterministic_and_valid():
    positions_a = c.get_ground_truth_box_positions(seed=1)
    positions_b = c.get_ground_truth_box_positions(seed=1)
    positions_other = c.get_ground_truth_box_positions(seed=2)

    assert positions_a == positions_b
    assert positions_a != positions_other

    yaws_a = c.get_ground_truth_box_yaws(seed=1)
    yaws_b = c.get_ground_truth_box_yaws(seed=1)
    yaws_other = c.get_ground_truth_box_yaws(seed=2)
    assert yaws_a == yaws_b
    assert yaws_a != yaws_other
    assert set(yaws_a.keys()) == set(positions_a.keys())
    assert all(-math.pi <= yaw <= math.pi for yaw in yaws_a.values())

    x_min, x_max = c.BOX_SPAWN_X_BOUNDS
    y_min, y_max = c.BOX_SPAWN_Y_BOUNDS
    wx_min, wx_max = c.WAREHOUSE_X_BOUNDS
    wy_min, wy_max = c.WAREHOUSE_Y_BOUNDS

    for seed in range(1, 21):
        positions = c.get_ground_truth_box_positions(seed=seed)
        assert len(positions) == c.TOTAL_BOX_COUNT

        items = list(positions.items())
        for idx, (box_name, (bx, by, b_type)) in enumerate(items):
            assert x_min <= bx <= x_max
            assert y_min <= by <= y_max
            half_size = c.BOX_SPECS[b_type]['size'] / 2.0
            wall_margin = half_size + 0.55

            assert wx_min + wall_margin <= bx <= wx_max - wall_margin
            assert wy_min + wall_margin <= by <= wy_max - wall_margin
            assert not c.is_point_inside_obstacle(bx, by, margin=half_size + 0.45)

            for other_name, (ox, oy, _) in items[idx + 1:]:
                assert math.hypot(bx - ox, by - oy) >= c.MIN_BOX_DISTANCE, (
                    f'Seed {seed}: {box_name} too close to {other_name}'
                )


def test_is_box_position_valid_exact_boundaries():
    placed = {'box_light_1': (0.0, 7.5, 1)}
    half_size = 0.20

    # Inter-box distance boundary (MIN_BOX_DISTANCE == 2.5) in wide-open North avenue
    assert not c.is_box_position_valid(2.49, 7.5, half_size, placed)
    assert c.is_box_position_valid(2.51, 7.5, half_size, placed)

    # Obstacle margin boundary around hub_center (x in [-1.2, 1.2], y in [-1.2, 1.2])
    obs_margin = half_size + 0.45
    assert not c.is_box_position_valid(0.0, 1.2 + obs_margin, half_size, {})
    assert c.is_box_position_valid(0.0, 1.2 + obs_margin + 0.05, half_size, {})

    # Outer wall margin boundary
    wall_margin = half_size + 0.55
    wx_min, wx_max = c.WAREHOUSE_X_BOUNDS
    wy_min, wy_max = c.WAREHOUSE_Y_BOUNDS
    assert c.is_box_position_valid(wx_max - wall_margin, 3.0, half_size, {})
    assert not c.is_box_position_valid(wx_max - wall_margin + 0.01, 3.0, half_size, {})
    assert not c.is_box_position_valid(3.0, wy_max - wall_margin + 0.01, half_size, {})


def test_ground_truth_box_positions_raises_on_exhausted_attempts(monkeypatch):
    with pytest.raises(RuntimeError, match='Failed to safely place box_light_1 after 0 attempts'):
        c.get_ground_truth_box_positions(seed=1, max_attempts_per_box=0)

    # Restrict spawn bounds directly inside hub_center [-1.2, 1.2] x [-1.2, 1.2]
    monkeypatch.setattr(c, 'BOX_SPAWN_X_BOUNDS', (-0.5, 0.5))
    monkeypatch.setattr(c, 'BOX_SPAWN_Y_BOUNDS', (-0.5, 0.5))
    with pytest.raises(RuntimeError, match='Random seed: 7'):
        c.get_ground_truth_box_positions(seed=7, max_attempts_per_box=10)


def test_safe_target_offsets_and_delivery_offsets():
    offsets = c.get_safe_target_offsets(center_x=2.0, center_y=2.5, required_robots=4)
    assert len(offsets) == 4
    assert len(set(offsets)) == 4
    for ox, oy in offsets:
        assert not c.is_point_inside_obstacle(ox, oy)
        assert not c.is_point_outside_warehouse(ox, oy)

    gx, gy = c.DELIVERY_GOAL
    assert c.get_safe_delivery_target_offsets(gx, gy, 0) == []
    assert c.get_safe_delivery_target_offsets(gx, gy, 1) == [(-15.0, 0.0)]
    assert c.get_safe_delivery_target_offsets(gx, gy, 2) == [(-15.0, -0.5), (-15.0, 0.5)]
    assert c.get_safe_delivery_target_offsets(gx, gy, 3) == [
        (-15.0, -0.55),
        (-15.0, 0.55),
        (-14.45, 0.0),
    ]


def test_smart_gather_offsets_approach_direction_and_safety():
    poses = {
        'worker_1': (-2.0, 2.5),
        'worker_2': (4.0, 2.5),
        'worker_3': (2.0, 4.0),
    }
    offsets = c.get_smart_gather_offsets(2.0, 2.5, ['worker_1', 'worker_2', 'worker_3'], poses)
    assert len(offsets) == 3
    assert len(set(offsets)) == 3
    for ox, oy in offsets:
        assert not c.is_point_inside_obstacle(ox, oy)
        assert not c.is_point_outside_warehouse(ox, oy)
    # West worker gets west-side slot, East worker gets east-side slot
    assert offsets[0][0] < 2.0
    assert offsets[1][0] > 2.0


def test_smart_gather_offsets_enforce_teammate_separation():
    poses = {
        'worker_1': (-1.0, 2.5),
        'worker_2': (-1.2, 2.4),
    }
    offsets = c.get_smart_gather_offsets(2.0, 2.5, ['worker_1', 'worker_2'], poses)
    assert len(offsets) == 2
    sep = math.hypot(offsets[0][0] - offsets[1][0], offsets[0][1] - offsets[1][1])
    assert sep >= 0.72 - 1e-6
