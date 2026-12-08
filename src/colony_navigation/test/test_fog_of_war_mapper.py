"""Unit tests for the Dynamic Fog-of-War OccupancyGrid mapper and drift-free TF math."""

import importlib.util
import math
import os

import numpy as np


def _load_fow_module():
    script_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), '..', 'scripts', 'fog_of_war_mapper.py')
    )
    spec = importlib.util.spec_from_file_location('fog_of_war_mapper', script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fog_of_war_starts_completely_dark():
    """Initial /map starts 100% UNKNOWN (-1) before any camera sweep."""
    fow_mod = _load_fow_module()
    fow = fow_mod.FogOfWarMap()
    grid = fow.to_occupancy_grid_array()
    assert grid.shape == (fow.height, fow.width)
    assert np.all(grid == -1)
    assert fow.explored_ratio() == 0.0


def test_fog_of_war_120deg_planar_depth_opens_straight_wall_and_masks_peers():
    """Planar Z-depth maps flat wall without distortion and suppresses peer robot hits."""
    fow_mod = _load_fow_module()
    fow = fow_mod.FogOfWarMap()

    # Robot at (-10.0, 0.0) facing East (+X); flat vertical wall at X = -7.45 (Z = 2.50m from cam at -9.95)
    # Log-odds requires 2 consistent depth frames to confirm a wall pixel (rejects single-frame speckles)
    width = 320
    depth_row = np.full(width, 2.50, dtype=np.float32)
    for _ in range(2):
        fow.integrate_depth_row(
            robot_x=-10.0,
            robot_y=0.0,
            robot_yaw=0.0,
            depth_row=depth_row,
            hfov_rad=math.radians(120.0),
            max_range=4.6,
        )

    grid = fow.to_occupancy_grid_array()
    assert fow.explored_ratio() > 0.01

    # Free space directly ahead at (-8.5, 0.0)
    c_free, r_free = fow.world_to_cell(-8.5, 0.0)
    assert grid[r_free, c_free] == 0

    # Straight wall occupied at (-7.45, 0.0) AND off-axis (-7.45, +1.2)
    c_w0, r_w0 = fow.world_to_cell(-7.45, 0.0)
    c_w1, r_w1 = fow.world_to_cell(-7.45, 1.2)
    assert grid[r_w0, c_w0] == 100
    assert grid[r_w1, c_w1] == 100

    # Area behind the robot (-11.5, 0.0) must remain completely dark UNKNOWN (-1)
    c_back, r_back = fow.world_to_cell(-11.5, 0.0)
    assert grid[r_back, c_back] == -1

    # Teammate standing at (-8.5, 0.0) must NOT be painted as a wall on a fresh map
    fow_peer = fow_mod.FogOfWarMap()
    peer_depth = np.full(width, 5.5, dtype=np.float32)
    peer_depth[150:170] = 1.45  # Hit right at (-8.5, 0.0)
    fow_peer.integrate_depth_row(
        robot_x=-10.0,
        robot_y=0.0,
        robot_yaw=0.0,
        depth_row=peer_depth,
        peer_positions=[(-8.5, 0.0)],
    )
    grid_peer = fow_peer.to_occupancy_grid_array()
    cp, rp = fow_peer.world_to_cell(-8.5, 0.0)
    assert grid_peer[rp, cp] != 100


def test_map_to_odom_transform_exact_composition():
    """T(map->odom) * T(odom->base) reconstructs Gazebo world pose exactly."""
    fow_mod = _load_fow_module()
    world_pose = (-8.25, 3.40, 1.15)
    odom_pose = (2.10, -0.75, 0.40)
    tx, ty, dyaw = fow_mod.compute_map_to_odom_transform(world_pose, odom_pose)

    rec_x = tx + odom_pose[0] * math.cos(dyaw) - odom_pose[1] * math.sin(dyaw)
    rec_y = ty + odom_pose[0] * math.sin(dyaw) + odom_pose[1] * math.cos(dyaw)
    rec_yaw = math.atan2(math.sin(dyaw + odom_pose[2]), math.cos(dyaw + odom_pose[2]))

    assert math.isclose(rec_x, world_pose[0], abs_tol=1e-6)
    assert math.isclose(rec_y, world_pose[1], abs_tol=1e-6)
    assert math.isclose(rec_yaw, world_pose[2], abs_tol=1e-6)


def test_pose_history_interpolation_eliminates_yaw_skew():
    """Timestamp interpolation returns exact mid-turn pose and angular velocity."""
    fow_mod = _load_fow_module()
    hist = [
        (10.0, 0.0, 0.0, 0.0),
        (10.1, 0.04, 0.0, 0.10),
    ]
    pose, abs_wz = fow_mod.interpolate_pose_from_history(hist, 10.05)
    assert pose is not None
    assert math.isclose(pose[0], 0.02, abs_tol=1e-6)
    assert math.isclose(pose[2], 0.05, abs_tol=1e-6)
    assert math.isclose(abs_wz, 1.0, abs_tol=1e-4)
