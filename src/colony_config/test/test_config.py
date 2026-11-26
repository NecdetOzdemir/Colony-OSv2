"""Unit tests for colony_config.config invariants, box placement, and K5 offsets."""

import math
import pytest

from colony_config import config as c


def test_section1_fleet_and_topic_invariants():
    assert c.WORKER_IDS == ['worker_1', 'worker_2', 'worker_3']
    assert c.ROBOT_START_POSITIONS == {
        'worker_1': (-5.0, 1.5, 0.0),
        'worker_2': (-5.0, 0.0, 0.0),
        'worker_3': (-5.0, -1.5, 0.0),
    }

    assert c.TOPIC_BOX_DISCOVERED == '/box_discovered'
    assert c.TOPIC_WORKER_STATUS == '/worker_status'
    assert c.TOPIC_BID_REQUEST == '/bid_request'
    assert c.TOPIC_BID_RESPONSE == '/bid_response'
    assert c.TOPIC_TASK_ASSIGNMENT == '/task_assignment'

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


def test_section1_warehouse_and_box_invariants():
    assert c.WAREHOUSE_X_BOUNDS == (-7.5, 7.5)
    assert c.WAREHOUSE_Y_BOUNDS == (-5.0, 5.0)
    assert c.WAREHOUSE_WIDTH == 15.0
    assert c.WAREHOUSE_HEIGHT == 10.0
    assert c.DELIVERY_GOAL == (-5.2, 0.0)
    assert c.DETECTION_RADIUS == 2.5
    assert c.MIN_BOX_DISTANCE == 1.5
    assert c.TOTAL_BOX_COUNT == 10

    assert len(c.SHELVES) == 4
    expected_y = [3.0, 1.0, -1.0, -3.0]
    for shelf, y_center in zip(c.SHELVES, expected_y):
        assert shelf['x_bounds'] == (-2.0, 4.0)
        assert shelf['thickness'] == 0.6
        assert shelf['y_center'] == y_center
        assert shelf['y_bounds'] == pytest.approx((y_center - 0.3, y_center + 0.3))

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
    wx_min, wx_max = c.WAREHOUSE_X_BOUNDS
    wy_min, wy_max = c.WAREHOUSE_Y_BOUNDS

    for seed in range(1, 11):
        positions = c.get_ground_truth_box_positions(seed=seed)
        assert len(positions) == c.TOTAL_BOX_COUNT

        items = list(positions.items())
        for idx, (box_name, (bx, by, b_type)) in enumerate(items):
            assert x_min <= bx <= x_max
            half_size = c.BOX_SPECS[b_type]['size'] / 2.0
            wall_margin = half_size + 0.30

            assert wx_min + wall_margin <= bx <= wx_max - wall_margin
            assert wy_min + wall_margin <= by <= wy_max - wall_margin
            assert not c.is_point_inside_shelf(bx, by, margin=half_size + 0.15)

            for other_name, (ox, oy, _) in items[idx + 1:]:
                assert math.hypot(bx - ox, by - oy) >= c.MIN_BOX_DISTANCE, (
                    f'Seed {seed}: {box_name} too close to {other_name}'
                )


def test_is_box_position_valid_exact_boundaries():
    placed = {'box_light_1': (5.0, 0.0, 1)}
    half_size = 0.20  # box_medium half-size

    # Inter-box distance boundary (MIN_BOX_DISTANCE == 1.5)
    assert not c.is_box_position_valid(6.499, 0.0, half_size, placed)
    assert c.is_box_position_valid(6.500, 0.0, half_size, placed)

    # Shelf margin boundary (half_size + 0.15 = 0.35 around shelf_1 x=[-2.0, 4.0], y=[2.7, 3.3])
    shelf_margin = half_size + 0.15
    assert not c.is_box_position_valid(-2.0 - shelf_margin, 3.0, half_size, {})
    assert not c.is_box_position_valid(1.0, 3.3 + shelf_margin, half_size, {})
    assert c.is_box_position_valid(-2.0 - shelf_margin - 0.001, 3.0, half_size, {})

    # Outer wall margin boundary (half_size + 0.30 = 0.50; inclusive inside warehouse)
    wall_margin = half_size + 0.30
    wx_min, wx_max = c.WAREHOUSE_X_BOUNDS
    wy_min, wy_max = c.WAREHOUSE_Y_BOUNDS
    assert c.is_box_position_valid(wx_min + wall_margin, 0.0, half_size, {})
    assert c.is_box_position_valid(wx_max - wall_margin, 0.0, half_size, {})
    assert c.is_box_position_valid(-5.0, wy_min + wall_margin, half_size, {})
    assert c.is_box_position_valid(-5.0, wy_max - wall_margin, half_size, {})

    assert not c.is_box_position_valid(wx_min + wall_margin - 0.001, 0.0, half_size, {})
    assert not c.is_box_position_valid(wx_max - wall_margin + 0.001, 0.0, half_size, {})
    assert not c.is_box_position_valid(-5.0, wy_min + wall_margin - 0.001, half_size, {})
    assert not c.is_box_position_valid(-5.0, wy_max - wall_margin + 0.001, half_size, {})


def test_ground_truth_box_positions_raises_on_exhausted_attempts(monkeypatch):
    with pytest.raises(RuntimeError, match='Failed to safely place box_light_1 after 0 attempts'):
        c.get_ground_truth_box_positions(seed=1, max_attempts_per_box=0)

    # Restrict spawn bounds directly into shelf_2 interior so every candidate fails
    monkeypatch.setattr(c, 'BOX_SPAWN_X_BOUNDS', (0.0, 2.0))
    monkeypatch.setattr(c, 'CORRIDORS_Y', [1.0])
    monkeypatch.setattr(c, 'BOX_SPAWN_CORRIDOR_DEVIATION', 0.0)
    with pytest.raises(RuntimeError, match='Random seed: 7'):
        c.get_ground_truth_box_positions(seed=7, max_attempts_per_box=10)


def test_safe_target_offsets_and_four_robot_guard():
    # Near shelf_1 without crashing on >3 robots and without duplicate targets
    offsets = c.get_safe_target_offsets(center_x=1.0, center_y=2.0, required_robots=4)
    assert len(offsets) == 4
    assert len(set(offsets)) == 4
    for ox, oy in offsets:
        assert not c.is_point_inside_shelf(ox, oy)
        assert not c.is_point_outside_warehouse(ox, oy)


def test_safe_delivery_target_offsets():
    gx, gy = c.DELIVERY_GOAL
    assert c.get_safe_delivery_target_offsets(gx, gy, 0) == []
    assert c.get_safe_delivery_target_offsets(gx, gy, 1) == [(-5.2, 0.0)]
    assert c.get_safe_delivery_target_offsets(gx, gy, 2) == [(-5.2, -0.45), (-5.2, 0.45)]
    assert c.get_safe_delivery_target_offsets(gx, gy, 3) == [
        (-5.2, -0.5),
        (-5.2, 0.5),
        (-4.7, 0.0),
    ]

    offsets_4 = c.get_safe_delivery_target_offsets(gx, gy, 4)
    assert len(offsets_4) == 4
    assert len(set(offsets_4)) == 4
    for ox, oy in offsets_4:
        assert not c.is_point_inside_shelf(ox, oy)
        assert not c.is_point_outside_warehouse(ox, oy)


def test_smart_gather_offsets_approach_side_and_fallback():
    # Without poses falls back to get_safe_target_offsets
    assert c.get_smart_gather_offsets(2.0, 0.0, ['worker_1', 'worker_2'], None) == (
        c.get_safe_target_offsets(2.0, 0.0, 2)
    )

    # worker_1 approaches from West, worker_2 and worker_3 from East (worker_2 closer)
    poses = {
        'worker_1': (0.0, 0.0),
        'worker_2': (3.0, 0.0),
        'worker_3': (5.0, 0.0),
    }
    offsets = c.get_smart_gather_offsets(
        2.0,
        0.0,
        ['worker_1', 'worker_2', 'worker_3'],
        poses,
    )
    assert offsets == [
        (1.55, 0.0),  # West closest: box_x - 0.45
        (2.45, 0.0),  # East closest: box_x + 0.45
        (2.90, 0.0),  # East second: box_x + 0.90
    ]


def test_smart_gather_offsets_near_walls_shelves_and_symmetry():
    # Real seed 2 box_heavy_1 near East wall with 3 East-approaching workers
    pos = c.get_ground_truth_box_positions(2)
    bx, by, _ = pos['box_heavy_1']
    seed2_offsets = c.get_smart_gather_offsets(
        bx,
        by,
        ['worker_1', 'worker_2', 'worker_3'],
        {
            'worker_1': (bx + 0.5, by),
            'worker_2': (bx + 1.0, by),
            'worker_3': (bx + 1.5, by),
        },
    )
    assert len(seed2_offsets) == 3
    assert len(set(seed2_offsets)) == 3
    for ox, oy in seed2_offsets:
        assert not c.is_point_inside_shelf(ox, oy)
        assert not c.is_point_outside_warehouse(ox, oy)

    # West wall (-6.5, 0.0) with 2 West workers
    west_wall_offsets = c.get_smart_gather_offsets(
        -6.5,
        0.0,
        ['worker_1', 'worker_2'],
        {'worker_1': (-6.8, 0.0), 'worker_2': (-7.0, 0.0)},
    )
    assert len(west_wall_offsets) == 2
    assert len(set(west_wall_offsets)) == 2
    for ox, oy in west_wall_offsets:
        assert not c.is_point_inside_shelf(ox, oy)
        assert not c.is_point_outside_warehouse(ox, oy)

    # Near West wall (-7.0, 0.0) with West + East workers
    near_wall_offsets = c.get_smart_gather_offsets(
        -7.0,
        0.0,
        ['worker_1', 'worker_2'],
        {'worker_1': (-7.2, 0.0), 'worker_2': (-5.0, 0.0)},
    )
    assert len(near_wall_offsets) == 2
    assert len(set(near_wall_offsets)) == 2
    for ox, oy in near_wall_offsets:
        assert not c.is_point_inside_shelf(ox, oy)
        assert not c.is_point_outside_warehouse(ox, oy)

    # Near shelf_1 (-2.4, 3.0) with 2 East workers
    near_shelf_offsets = c.get_smart_gather_offsets(
        -2.4,
        3.0,
        ['worker_1', 'worker_2'],
        {'worker_1': (-1.0, 3.0), 'worker_2': (0.0, 3.0)},
    )
    assert len(near_shelf_offsets) == 2
    assert len(set(near_shelf_offsets)) == 2
    for ox, oy in near_shelf_offsets:
        assert not c.is_point_inside_shelf(ox, oy)
        assert not c.is_point_outside_warehouse(ox, oy)

    # Open corridor (1.0, 0.0) West/East mirror symmetry
    west_pair = c.get_smart_gather_offsets(
        1.0,
        0.0,
        ['worker_1', 'worker_2'],
        {'worker_1': (0.0, 0.0), 'worker_2': (-1.0, 0.0)},
    )
    east_pair = c.get_smart_gather_offsets(
        1.0,
        0.0,
        ['worker_1', 'worker_2'],
        {'worker_1': (2.0, 0.0), 'worker_2': (3.0, 0.0)},
    )
    assert [round(1.0 - x, 3) for x, _ in west_pair] == [round(x - 1.0, 3) for x, _ in east_pair]
    assert [y for _, y in west_pair] == [0.0, 0.0]
    assert [y for _, y in east_pair] == [0.0, 0.0]
