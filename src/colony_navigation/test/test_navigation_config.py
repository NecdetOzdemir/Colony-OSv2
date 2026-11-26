"""Unit and contract tests for Colony-OS Nav2 configuration generator."""

import importlib.util
import os
import yaml

from colony_config import config as c


def _load_generator_module():
    script_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), '..', 'scripts', 'generate_nav2_params.py')
    )
    spec = importlib.util.spec_from_file_location('generate_nav2_params', script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_nav2_yaml_matches_generator_for_all_workers():
    """Generated YAML matches checked-in config files across all workers."""
    gen = _load_generator_module()
    cfg_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config'))

    for wid, (ix, iy, iyaw) in c.ROBOT_START_POSITIONS.items():
        yaml_path = os.path.join(cfg_dir, f'nav2_params_{wid}.yaml')
        assert os.path.isfile(yaml_path)
        with open(yaml_path, 'r') as f:
            checked_in = yaml.safe_load(f)
        generated = yaml.safe_load(gen.get_nav2_yaml_content(wid, ix, iy, iyaw))
        assert checked_in == generated


def test_nav2_fluidity_velocity_and_costmap_invariants():
    """Verify DWB stopped velocity, lane clearance, behavior_server sim time, and global obstacle_layer."""
    cfg_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config'))

    for wid in c.WORKER_IDS:
        yaml_path = os.path.join(cfg_dir, f'nav2_params_{wid}.yaml')
        with open(yaml_path, 'r') as f:
            data = yaml.safe_load(f)

        ctrl = data['controller_server']['ros__parameters']
        fp = ctrl['FollowPath']
        gc = ctrl['general_goal_checker']
        assert fp['plugin'] == 'nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController'
        assert 0.0 < fp['min_approach_linear_velocity'] <= fp['desired_linear_vel']
        assert 0.0 < fp['regulated_linear_scaling_min_speed'] <= fp['desired_linear_vel']
        assert fp['allow_reversing'] is False
        assert fp['use_collision_detection'] is True
        assert gc['xy_goal_tolerance'] <= c.ARRIVAL_TOLERANCE

        beh = data['behavior_server']['ros__parameters']
        assert beh['use_sim_time'] is True

        for cmap in ('local_costmap', 'global_costmap'):
            params = data[cmap][cmap]['ros__parameters']
            r_robot = float(params['robot_radius'])
            r_infl = float(params['inflation_layer']['inflation_radius'])
            assert 2.0 * (r_robot + r_infl) < 1.4

        g_plugins = data['global_costmap']['global_costmap']['ros__parameters']['plugins']
        assert 'obstacle_layer' in g_plugins
