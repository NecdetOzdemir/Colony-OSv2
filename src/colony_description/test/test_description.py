"""Unit and contract tests for colony_description models, worlds, maps, and spawners."""

import math
from pathlib import Path
import subprocess
import sys
from unittest.mock import MagicMock
import xml.etree.ElementTree as ET

import pytest
import yaml

from colony_config import config as c

PKG_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PKG_ROOT / 'scripts'
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import burger_model  # noqa: E402
import gazebo_utils  # noqa: E402
import generate_map  # noqa: E402


def _read_pgm(pgm_path: Path):
    raw = pgm_path.read_bytes()
    idx = 0
    tokens = []
    n = len(raw)
    while len(tokens) < 4 and idx < n:
        while idx < n and raw[idx:idx + 1] in (b' ', b'\t', b'\r', b'\n'):
            idx += 1
        if idx < n and raw[idx:idx + 1] == b'#':
            while idx < n and raw[idx:idx + 1] != b'\n':
                idx += 1
            continue
        start = idx
        while idx < n and raw[idx:idx + 1] not in (b' ', b'\t', b'\r', b'\n'):
            idx += 1
        if idx > start:
            tokens.append(raw[start:idx].decode('ascii'))

    if idx < n and raw[idx:idx + 1] in (b' ', b'\t', b'\r', b'\n'):
        idx += 1

    assert tokens[0] == 'P5'
    width, height, maxval = int(tokens[1]), int(tokens[2]), int(tokens[3])
    assert maxval == 255
    payload = raw[idx:]
    assert len(payload) == width * height
    grid = [list(payload[r * width:(r + 1) * width]) for r in range(height)]
    return width, height, grid


def _parse_pose(text: str):
    return [float(v) for v in text.strip().split()]


def _parse_vec3(text: str):
    return tuple(float(v) for v in text.strip().split())


def test_map_pgm_yaml_matches_warehouse_sdf_exactly(tmp_path):
    """Verify 308x208 grid, origin [-7.7, -5.2, 0.0], 4px outer walls, 15x10m free interior, and 120x12px shelves."""
    yaml_path = PKG_ROOT / 'maps' / 'map.yaml'
    pgm_path = PKG_ROOT / 'maps' / 'map.pgm'

    meta = yaml.safe_load(yaml_path.read_text(encoding='utf-8'))
    assert meta['image'] == 'map.pgm'
    assert meta['resolution'] == pytest.approx(0.05)
    assert meta['origin'] == pytest.approx([-7.7, -5.2, 0.0])

    width, height, grid = _read_pgm(pgm_path)
    assert (width, height) == (308, 208)

    # Outer 4-pixel walls (X in [-7.7, -7.5] / [7.5, 7.7], Y in [-5.2, -5.0] / [5.0, 5.2])
    for r in range(4):
        assert all(grid[r][col] == 0 for col in range(width))
        assert all(grid[height - 1 - r][col] == 0 for col in range(width))
    for col in range(4):
        assert all(grid[r][col] == 0 for r in range(height))
        assert all(grid[r][width - 1 - col] == 0 for r in range(height))

    # Expected shelf pixel boxes: X in [-2.0, 4.0] -> cols [114, 234), 120x12 px each
    expected_shelf_rows = [
        range(38, 50),    # shelf_1: Y in [2.7, 3.3]
        range(78, 90),    # shelf_2: Y in [0.7, 1.3]
        range(118, 130),  # shelf_3: Y in [-1.3, -0.7]
        range(158, 170),  # shelf_4: Y in [-3.3, -2.7]
    ]
    shelf_cols = range(114, 234)
    assert len(shelf_cols) == 120

    occupied_shelf_pixels = set()
    for row_range in expected_shelf_rows:
        assert len(row_range) == 12
        for r in row_range:
            for col in shelf_cols:
                occupied_shelf_pixels.add((r, col))
                assert grid[r][col] == 0

    # Every other interior pixel in [4..203] x [4..303] (15.0m x 10.0m) must be free (254)
    for r in range(4, height - 4):
        for col in range(4, width - 4):
            if (r, col) not in occupied_shelf_pixels:
                assert grid[r][col] == 254, f'Unexpected non-free pixel at ({r}, {col}): {grid[r][col]}'

    # Regenerating into tmp_path must match checked-in map.pgm and map.yaml identically
    gen_pgm, gen_yaml = generate_map.generate_warehouse_map(str(tmp_path))
    assert Path(gen_pgm).read_bytes() == pgm_path.read_bytes()
    assert Path(gen_yaml).read_text(encoding='utf-8') == yaml_path.read_text(encoding='utf-8')


def test_burger_urdf_sdf_zero_z_drift_and_physics():
    """Verify URDF cumulative link Z matches SDF Z exactly and SDF inertia/surface/dynamics are set."""
    sdf_root = ET.fromstring(burger_model.get_burger_sdf('worker_1'))
    urdf_root = ET.fromstring(burger_model.get_burger_urdf('worker_1'))

    sdf_model = sdf_root.find('model')
    assert sdf_model.attrib['name'] == 'worker_1'
    assert urdf_root.attrib['name'] == 'worker_1'

    sdf_links = {link.attrib['name']: link for link in sdf_model.findall('link')}
    sdf_joints = {joint.attrib['name']: joint for joint in sdf_model.findall('joint')}

    # Compute cumulative URDF Z from worker_1/base_footprint
    urdf_z = {'worker_1/base_footprint': 0.0}
    joints_by_child = {}
    for joint in urdf_root.findall('joint'):
        parent = joint.find('parent').attrib['link']
        child = joint.find('child').attrib['link']
        xyz = _parse_vec3(joint.find('origin').attrib['xyz'])
        joints_by_child[child] = (parent, xyz[2])

    def _resolve_urdf_z(link_name: str) -> float:
        if link_name in urdf_z:
            return urdf_z[link_name]
        parent, dz = joints_by_child[link_name]
        val = _resolve_urdf_z(parent) + dz
        urdf_z[link_name] = val
        return val

    for name in ('base_footprint', 'base_link', 'wheel_left_link', 'wheel_right_link', 'caster_back_link', 'base_scan'):
        sdf_z = _parse_pose(sdf_links[name].find('pose').text)[2]
        assert math.isclose(sdf_z, _resolve_urdf_z(f'worker_1/{name}'), abs_tol=1e-9), f'Z mismatch on {name}'

    # Base link cuboid inertia (1.0 kg, 0.14 x 0.14 x 0.12 m)
    inertia = sdf_links['base_link'].find('inertial/inertia')
    assert float(inertia.find('ixx').text) == pytest.approx(0.002833, abs=1e-6)
    assert float(inertia.find('iyy').text) == pytest.approx(0.002833, abs=1e-6)
    assert float(inertia.find('izz').text) == pytest.approx(0.003267, abs=1e-6)

    # Wheel surface friction, slip, contact & joint dynamics
    for wheel_link, col_name, joint_name in (
        ('wheel_left_link', 'wheel_left_collision', 'wheel_left_joint'),
        ('wheel_right_link', 'wheel_right_collision', 'wheel_right_joint'),
    ):
        col = sdf_links[wheel_link].find(f"collision[@name='{col_name}']")
        ode_fric = col.find('surface/friction/ode')
        assert float(ode_fric.find('mu').text) == pytest.approx(1.0)
        assert float(ode_fric.find('mu2').text) == pytest.approx(1.0)
        assert float(ode_fric.find('slip1').text) == pytest.approx(0.0)
        assert float(ode_fric.find('slip2').text) == pytest.approx(0.0)

        ode_contact = col.find('surface/contact/ode')
        assert float(ode_contact.find('kp').text) == pytest.approx(1000000.0)
        assert float(ode_contact.find('kd').text) == pytest.approx(100.0)
        assert float(ode_contact.find('min_depth').text) == pytest.approx(0.001)
        assert float(ode_contact.find('max_vel').text) == pytest.approx(0.01)

        dyn = sdf_joints[joint_name].find('axis/dynamics')
        assert float(dyn.find('damping').text) == pytest.approx(0.001)
        assert float(dyn.find('friction').text) == pytest.approx(0.0)

    # Caster friction=0.0 and contact parameters
    caster_col = sdf_links['caster_back_link'].find("collision[@name='caster_collision']")
    assert float(caster_col.find('surface/friction/ode/mu').text) == pytest.approx(0.0)
    assert float(caster_col.find('surface/friction/ode/mu2').text) == pytest.approx(0.0)
    caster_contact = caster_col.find('surface/contact/ode')
    assert float(caster_contact.find('kp').text) == pytest.approx(1000000.0)
    assert float(caster_contact.find('kd').text) == pytest.approx(100.0)
    assert float(caster_contact.find('min_depth').text) == pytest.approx(0.001)
    assert float(caster_contact.find('max_vel').text) == pytest.approx(0.01)


def test_box_models_preserve_section1_invariants_and_surface():
    """Verify box_{light,medium,heavy} Section 1 specs, static flag, and surface properties."""
    expected = {
        'box_light': (0.3, 5.0, 0.075, lambda rgb: rgb[1] > rgb[0] and rgb[1] > rgb[2]),
        'box_medium': (0.4, 15.0, 0.4, lambda rgb: rgb[0] > 0.7 and rgb[1] > 0.7 and rgb[2] < 0.3),
        'box_heavy': (0.5, 30.0, 1.25, lambda rgb: rgb[0] > rgb[1] and rgb[0] > rgb[2]),
    }

    for name, (size, mass, inertia_val, color_check) in expected.items():
        sdf = ET.parse(PKG_ROOT / 'models' / name / 'model.sdf').getroot()
        model = sdf.find('model')
        assert model.attrib['name'] == name
        assert model.find('static').text.strip() == 'true'

        link = model.find('link')
        assert float(link.find('inertial/mass').text) == pytest.approx(mass)
        for comp in ('ixx', 'iyy', 'izz'):
            assert float(link.find(f'inertial/inertia/{comp}').text) == pytest.approx(inertia_val)

        col_size = _parse_vec3(link.find('collision/geometry/box/size').text)
        vis_size = _parse_vec3(link.find('visual/geometry/box/size').text)
        assert col_size == pytest.approx((size, size, size))
        assert vis_size == pytest.approx((size, size, size))

        diffuse = _parse_pose(link.find('visual/material/diffuse').text)
        assert color_check(diffuse[:3])

        ode_fric = link.find('collision/surface/friction/ode')
        assert float(ode_fric.find('mu').text) == pytest.approx(0.8)
        assert float(ode_fric.find('mu2').text) == pytest.approx(0.8)
        ode_contact = link.find('collision/surface/contact/ode')
        assert float(ode_contact.find('kp').text) == pytest.approx(1000000.0)
        assert float(ode_contact.find('kd').text) == pytest.approx(100.0)


def test_warehouse_sdf_physics_and_geometry_invariants():
    """Verify warehouse.sdf DART 2ms physics and immutable Section 1 geometry/plugins."""
    world = ET.parse(PKG_ROOT / 'worlds' / 'warehouse.sdf').getroot().find('world')
    assert world.attrib['name'] == 'warehouse'

    physics = world.find('physics')
    assert physics.attrib['name'] == '2ms'
    assert physics.attrib['type'] == 'dart'
    assert float(physics.find('max_step_size').text) == pytest.approx(0.002)
    assert float(physics.find('real_time_factor').text) == pytest.approx(1.0)
    assert float(physics.find('real_time_update_rate').text) == pytest.approx(500.0)
    assert physics.find('dart/solver/solver_type').text.strip() == 'dantzig'

    plugins = {p.attrib['name'] for p in world.findall('plugin')}
    assert {
        'ignition::gazebo::systems::Physics',
        'ignition::gazebo::systems::UserCommands',
        'ignition::gazebo::systems::SceneBroadcaster',
        'ignition::gazebo::systems::Sensors',
    }.issubset(plugins)

    models = {m.attrib['name']: m for m in world.findall('model')}
    floor_size = _parse_vec3(models['ground_plane'].find('link/visual/geometry/box/size').text)
    assert floor_size[:2] == pytest.approx((15.0, 10.0))

    dz = models['delivery_zone']
    assert _parse_pose(dz.find('pose').text)[:2] == pytest.approx((-6.0, 0.0))
    assert dz.find('link/collision') is None
    assert _parse_vec3(dz.find('link/visual/geometry/box/size').text)[:2] == pytest.approx((1.5, 1.5))

    for idx, y_c in enumerate((3.0, 1.0, -1.0, -3.0), start=1):
        shelf = models[f'shelf_{idx}']
        assert _parse_pose(shelf.find('pose').text)[:2] == pytest.approx((1.0, y_c))
        assert _parse_vec3(shelf.find('link/collision/geometry/box/size').text) == pytest.approx((6.0, 0.6, 1.5))

    walls = {col.attrib['name']: col for col in models['outer_walls'].findall('link/collision')}
    assert _parse_pose(walls['north_wall_col'].find('pose').text)[1] == pytest.approx(5.1)
    assert _parse_pose(walls['south_wall_col'].find('pose').text)[1] == pytest.approx(-5.1)
    assert _parse_pose(walls['east_wall_col'].find('pose').text)[0] == pytest.approx(7.6)
    assert _parse_pose(walls['west_wall_col'].find('pose').text)[0] == pytest.approx(-7.6)


def test_wait_for_gazebo_ready_and_timeout(monkeypatch):
    """Verify gazebo_utils.wait_for_gazebo detects ready world and handles timeout cleanly."""
    logger = MagicMock()
    monkeypatch.setattr(gazebo_utils.time, 'sleep', lambda _sec: None)

    monkeypatch.setattr(
        gazebo_utils.subprocess,
        'run',
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args=args[0], returncode=0, stdout='/world/warehouse/set_pose\n', stderr=''
        ),
    )
    assert gazebo_utils.wait_for_gazebo('warehouse', max_wait_sec=5.0, logger=logger) is True
    assert logger.info.call_count >= 2

    # Simulate timeout with exception in subprocess.run
    times = iter([0.0, 0.5, 5.1])
    monkeypatch.setattr(gazebo_utils.time, 'time', lambda: next(times, 5.1))

    def _raise(*_args, **_kwargs):
        raise subprocess.TimeoutExpired(cmd='ign', timeout=3.0)

    monkeypatch.setattr(gazebo_utils.subprocess, 'run', _raise)
    logger_timeout = MagicMock()
    assert gazebo_utils.wait_for_gazebo('warehouse', max_wait_sec=5.0, logger=logger_timeout) is False
    logger_timeout.warn.assert_called_once()


def test_box_spawner_parity_with_config_and_no_dead_scripts(monkeypatch):
    """Verify box_spawner uses config positions, spawn_robots uses z=0.005, and dead scripts are gone."""
    assert not (SCRIPTS_DIR / 'delete_entity_service.py').exists()
    assert not (SCRIPTS_DIR / 'set_entity_pose_service.py').exists()

    import box_spawner
    import spawn_robots

    assert not hasattr(box_spawner.BoxSpawner, 'generate_valid_box_positions')
    assert not hasattr(box_spawner.BoxSpawner, 'wait_for_gazebo')
    assert not hasattr(spawn_robots.RobotSpawner, 'wait_for_gazebo')

    spawned_cmds = []
    monkeypatch.setattr(box_spawner, 'wait_for_gazebo', lambda *args, **kwargs: True)
    monkeypatch.setattr(
        box_spawner.subprocess,
        'run',
        lambda cmd, **_kw: spawned_cmds.append(cmd) or subprocess.CompletedProcess(cmd, 0, '', ''),
    )

    dummy_box_spawner = box_spawner.BoxSpawner.__new__(box_spawner.BoxSpawner)
    dummy_box_spawner.seed = 2
    dummy_box_spawner.world_name = 'warehouse'
    dummy_box_spawner.share_dir = str(PKG_ROOT)
    dummy_box_spawner.get_logger = lambda: MagicMock()
    dummy_box_spawner.spawn_all_boxes()

    gt = c.get_ground_truth_box_positions(2)
    gt_yaws = c.get_ground_truth_box_yaws(2)
    assert len(spawned_cmds) == len(gt) == 10
    for cmd in spawned_cmds:
        name = cmd[cmd.index('-name') + 1]
        x = float(cmd[cmd.index('-x') + 1])
        y = float(cmd[cmd.index('-y') + 1])
        z = float(cmd[cmd.index('-z') + 1])
        yaw = float(cmd[cmd.index('-Y') + 1])
        gx, gy, b_type = gt[name]
        assert (x, y) == pytest.approx((gx, gy))
        assert z == pytest.approx(c.BOX_SPECS[b_type]['size'] / 2.0)
        assert yaw == pytest.approx(gt_yaws[name])

    robot_cmds = []
    monkeypatch.setattr(spawn_robots, 'wait_for_gazebo', lambda *args, **kwargs: True)
    monkeypatch.setattr(
        spawn_robots.subprocess,
        'run',
        lambda cmd, **_kw: robot_cmds.append(cmd) or subprocess.CompletedProcess(cmd, 0, '', ''),
    )

    dummy_robot_spawner = spawn_robots.RobotSpawner.__new__(spawn_robots.RobotSpawner)
    dummy_robot_spawner.world_name = 'warehouse'
    dummy_robot_spawner.get_logger = lambda: MagicMock()
    dummy_robot_spawner.spawn_fleet()

    assert len(robot_cmds) == 3
    for cmd in robot_cmds:
        assert cmd[cmd.index('-z') + 1] == '0.005'
