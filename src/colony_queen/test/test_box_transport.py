"""Unit tests for Colony Queen SmoothBoxCarrier and shelf non-penetration."""

import math
from colony_config import config as c
from colony_queen.box_transport import SmoothBoxCarrier, project_outside_shelves_and_bounds


def test_project_outside_all_shelves_and_walls():
    """Points inside any shelf or near outer walls are pushed cleanly into free space."""
    for shelf in c.SHELVES:
        sx_mid = sum(shelf['x_bounds']) / 2.0
        sy_mid = shelf['y_center']
        px, py = project_outside_shelves_and_bounds(sx_mid, sy_mid, box_size=0.4)
        assert not c.is_point_inside_shelf(px, py, margin=0.20)

    px, py = project_outside_shelves_and_bounds(-10.0, 12.0, box_size=0.5)
    assert px >= c.WAREHOUSE_X_BOUNDS[0] + 0.30 - 1e-6
    assert py <= c.WAREHOUSE_Y_BOUNDS[1] - 0.30 + 1e-6

    # Multi-wall L-corner / T-junction intersections must project clear of ALL walls
    for corner_x, corner_y in [(-11.0, 5.0), (5.0, -9.0), (13.0, 5.0), (9.0, -3.0), (9.0, -7.0)]:
        cx, cy = project_outside_shelves_and_bounds(corner_x, corner_y, box_size=0.5)
        assert not c.is_point_inside_shelf(cx, cy, margin=0.25)
        assert not c.is_point_outside_warehouse(cx, cy, margin=0.25)


def test_smooth_box_carrier_rate_limits_and_z_lift():
    """Step length, implied XY speed, and lift Z stay bounded within smoothness limits."""
    carrier = SmoothBoxCarrier()
    carrier.init_box('box_heavy_1', 3.0, 2.5, box_size=0.5, t_now=10.0)

    t = 10.0
    prev_x, prev_y = 3.0, 2.5
    z_vals = []
    for _ in range(25):
        t += 0.05
        nx, ny, nz = carrier.step('box_heavy_1', -15.0, 0.0, box_size=0.5, t_now=t)
        step = math.hypot(nx - prev_x, ny - prev_y)
        assert step <= 0.100001
        assert (step / 0.05) <= 1.0001
        assert not c.is_point_inside_shelf(nx, ny, margin=0.25)
        z_vals.append(nz)
        prev_x, prev_y = nx, ny

    # Should reach >= 0.55m within ~0.35s and settle at 0.36 + 0.25 = 0.61m
    assert z_vals[7] >= 0.55
    assert math.isclose(z_vals[-1], 0.61, abs_tol=1e-4)

    carrier.remove_box('box_heavy_1')
    assert 'box_heavy_1' not in carrier._states


def test_smooth_box_carrier_escapes_wall_pinning():
    """Virtual box escapes L-wall projection pinning once coalition centroid pulls away."""
    carrier = SmoothBoxCarrier()
    carrier.init_box('box_medium_3', 13.55, 5.55, box_size=0.4, t_now=0.0)

    t = 0.0
    nx, ny = 13.55, 5.55
    for _ in range(15):
        t += 0.05
        nx, ny, _ = carrier.step('box_medium_3', -15.0, 0.0, box_size=0.4, t_now=t)
        assert not c.is_point_inside_shelf(nx, ny, margin=0.20)

    assert math.isclose(nx, -15.0, abs_tol=1e-3)
    assert math.isclose(ny, 0.0, abs_tol=1e-3)
