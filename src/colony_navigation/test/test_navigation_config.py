"""Unit and contract tests for Colony-OS MARVEL camera Nav2 configuration generator."""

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
        with open(yaml_path, 'r', encoding='utf-8') as f:
            checked_in = yaml.safe_load(f)
        generated = yaml.safe_load(gen.get_nav2_yaml_content(wid, ix, iy, iyaw))
        assert checked_in == generated


def test_nav2_dynamic_fog_of_war_and_depth_scan_invariants():
    """Verify AMCL-free dynamic /map, depth_scan observation source, RPP velocities, and A* unknown guard."""
    cfg_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config'))

    for wid in c.WORKER_IDS:
        yaml_path = os.path.join(cfg_dir, f'nav2_params_{wid}.yaml')
        with open(yaml_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)

        assert 'amcl' not in data

        ctrl = data['controller_server']['ros__parameters']
        fp = ctrl['FollowPath']
        gc = ctrl['general_goal_checker']
        assert fp['plugin'] == 'nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController'
        assert 0.0 < fp['min_approach_linear_velocity'] <= fp['desired_linear_vel'] <= c.ROBOT_MAX_LINEAR_VEL
        assert 0.0 < fp['regulated_linear_scaling_min_speed'] <= fp['desired_linear_vel']
        assert fp['allow_reversing'] is False
        assert fp['use_collision_detection'] is True
        assert gc['xy_goal_tolerance'] <= c.ARRIVAL_TOLERANCE

        planner = data['planner_server']['ros__parameters']['GridBased']
        assert planner['use_astar'] is True
        assert planner['allow_unknown'] is True

        gmap = data['global_costmap']['global_costmap']['ros__parameters']
        assert gmap['track_unknown_space'] is True
        assert gmap['static_layer']['subscribe_to_updates'] is True
        assert gmap['obstacle_layer']['depth_scan']['topic'] == f'/{wid}/depth_scan'

        lmap = data['local_costmap']['local_costmap']['ros__parameters']
        assert lmap['obstacle_layer']['depth_scan']['topic'] == f'/{wid}/depth_scan'
