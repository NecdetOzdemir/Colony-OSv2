"""Unit and contract tests for colony_description RGB-D robot model, 36x24m world, maps, and spawners."""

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
import generate_world  # noqa: E402


def _parse_pose(text: str):
    return [float(v) for v in text.strip().split()]


def _parse_vec3(text: str):
    return tuple(float(v) for v in text.strip().split())


def test_map_pgm_yaml_matches_config_exactly(tmp_path):
    """Reference map.pgm/map.yaml matches 36x24m config bounds and regenerates identically."""
    yaml_path = PKG_ROOT / 'maps' / 'map.yaml'
    pgm_path = PKG_ROOT / 'maps' / 'map.pgm'

    meta = yaml.safe_load(yaml_path.read_text(encoding='utf-8'))
    assert meta['image'] == 'map.pgm'
    assert meta['resolution'] == pytest.approx(0.05)
    assert meta['origin'] == pytest.approx([-18.2, -12.2, 0.0])

    gen_pgm, gen_yaml = generate_map.generate_warehouse_map(str(tmp_path))
    assert Path(gen_pgm).read_bytes() == pgm_path.read_bytes()
    assert Path(gen_yaml).read_text(encoding='utf-8') == yaml_path.read_text(encoding='utf-8')


def test_burger_rgbd_urdf_sdf_zero_z_drift_and_120deg_fov():
    """Burger model mounts 120-deg RGB-D camera (no LiDAR) with exact SDF/URDF Z alignment."""
    sdf_root = ET.fromstring(burger_model.get_burger_sdf('worker_1'))
    urdf_root = ET.fromstring(burger_model.get_burger_urdf('worker_1'))

    sdf_model = sdf_root.find('model')
    assert sdf_model.attrib['name'] == 'worker_1'
    assert urdf_root.attrib['name'] == 'worker_1'

    sdf_links = {link.attrib['name']: link for link in sdf_model.findall('link')}
    assert 'camera_link' in sdf_links
    assert 'base_scan' not in sdf_links

    cam_sensor = sdf_links['camera_link'].find('sensor')
    assert cam_sensor is not None
    assert cam_sensor.attrib['type'] == 'rgbd_camera'
    assert cam_sensor.find('topic').text.strip() == '/worker_1/camera'
    assert float(cam_sensor.find('camera/horizontal_fov').text) == pytest.approx(c.CAMERA_HFOV_RAD, abs=1e-3)
    assert int(cam_sensor.find('camera/image/width').text) == c.CAMERA_IMAGE_WIDTH
    assert int(cam_sensor.find('camera/image/height').text) == c.CAMERA_IMAGE_HEIGHT

    # Verify cumulative URDF Z matches SDF Z exactly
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

    check_links = (
        'base_footprint', 'base_link', 'wheel_left_link',
        'wheel_right_link', 'caster_back_link', 'camera_link',
    )
    for name in check_links:
        sdf_z = _parse_pose(sdf_links[name].find('pose').text)[2]
        assert math.isclose(sdf_z, _resolve_urdf_z(f'worker_1/{name}'), abs_tol=1e-9), f'Z mismatch on {name}'

    urdf_links = {link.attrib['name'] for link in urdf_root.findall('link')}
    assert 'worker_1/camera_optical_frame' in urdf_links


def test_box_models_preserve_section1_invariants_and_surface():
    """Verify box_{light,medium,heavy} specs, static flag, and RGB colors."""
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


def test_warehouse_sdf_matches_generate_world_and_config():
    """Checked-in warehouse.sdf matches generate_world.py and 36x24m OBSTACLES geometry."""
    sdf_path = PKG_ROOT / 'worlds' / 'warehouse.sdf'
    assert sdf_path.read_text(encoding='utf-8') == generate_world.render_warehouse_sdf()

    world = ET.parse(sdf_path).getroot().find('world')
    assert world.attrib['name'] == 'warehouse'
    models = {m.attrib['name']: m for m in world.findall('model')}

    floor_size = _parse_vec3(models['ground_plane'].find('link/visual/geometry/box/size').text)
    assert floor_size[:2] == pytest.approx((36.0, 24.0))

    dz = models['delivery_zone']
    assert _parse_pose(dz.find('pose').text)[:2] == pytest.approx(c.DELIVERY_ZONE_CENTER)
    assert dz.find('link/collision') is None

    for obs in c.OBSTACLES:
        m = models[obs['id']]
        ox_min, ox_max = obs['x_bounds']
        oy_min, oy_max = obs['y_bounds']
        assert _parse_pose(m.find('pose').text)[:2] == pytest.approx(((ox_min + ox_max) / 2.0, (oy_min + oy_max) / 2.0))
        assert _parse_vec3(m.find('link/collision/geometry/box/size').text)[:2] == pytest.approx(
            (ox_max - ox_min, oy_max - oy_min)
        )


def test_wait_for_gazebo_ready_and_timeout(monkeypatch):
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

    times = iter([0.0, 0.5, 5.1])
    monkeypatch.setattr(gazebo_utils.time, 'time', lambda: next(times, 5.1))
    monkeypatch.setattr(
        gazebo_utils.subprocess,
        'run',
        lambda *_a, **_kw: (_ for _ in ()).throw(subprocess.TimeoutExpired(cmd='ign', timeout=3.0)),
    )
    assert gazebo_utils.wait_for_gazebo('warehouse', max_wait_sec=5.0, logger=MagicMock()) is False


def test_box_spawner_parity_with_config(monkeypatch):
    import box_spawner
    import spawn_robots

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
    assert len(spawned_cmds) == len(gt) == 10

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
