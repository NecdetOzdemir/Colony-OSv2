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

    px, py = project_outside_shelves_and_bounds(-10.0, 10.0, box_size=0.5)
    assert px >= c.WAREHOUSE_X_BOUNDS[0] + 0.30 - 1e-6
    assert py <= c.WAREHOUSE_Y_BOUNDS[1] - 0.30 + 1e-6


def test_smooth_box_carrier_rate_limits_and_z_lift():
    """Step length, implied XY speed, and lift Z stay bounded within smoothness limits."""
    carrier = SmoothBoxCarrier()
    carrier.init_box('box_heavy_1', 3.0, 0.0, box_size=0.5, t_now=10.0)

    t = 10.0
    prev_x, prev_y = 3.0, 0.0
    z_vals = []
    for _ in range(25):
        t += 0.05
        nx, ny, nz = carrier.step('box_heavy_1', -5.2, 0.0, box_size=0.5, t_now=t)
        step = math.hypot(nx - prev_x, ny - prev_y)
        assert step <= 0.060001
        assert (step / 0.05) <= 0.6001
        assert not c.is_point_inside_shelf(nx, ny, margin=0.25)
        z_vals.append(nz)
        prev_x, prev_y = nx, ny

    # Should reach >= 0.43m within ~0.35s (8 steps of 0.05s = 0.40s) and settle at 0.53m
    assert z_vals[7] >= 0.43
    assert math.isclose(z_vals[-1], 0.53, abs_tol=1e-4)

    carrier.remove_box('box_heavy_1')
    assert 'box_heavy_1' not in carrier._states
