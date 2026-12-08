"""Static specification parsers for Colony-OSv2 opaque-box E2E tests.

Parses package.xml, ROS 2 .msg files, Gazebo SDF, URDF, Nav2 YAML, Python
launch files (via AST), and binary P5 map.pgm + map.yaml in world coordinates.
"""

import ast
from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET

import yaml


@dataclass(frozen=True)
class PackageManifest:
    name: str
    build_type: str
    depends: Tuple[str, ...]


def parse_package_xml(path: Path) -> PackageManifest:
    """Parse a ROS 2 package.xml file into name, build_type, and depends."""
    root = ET.parse(str(path)).getroot()
    name = (root.findtext("name") or "").strip()
    build_type = ""
    export = root.find("export")
    if export is not None:
        bt = export.findtext("build_type")
        if bt:
            build_type = bt.strip()

    dep_tags = (
        "depend",
        "buildtool_depend",
        "build_depend",
        "exec_depend",
        "test_depend",
    )
    deps: List[str] = []
    for tag in dep_tags:
        for elem in root.findall(tag):
            if elem.text:
                deps.append(elem.text.strip())
    return PackageManifest(
        name=name,
        build_type=build_type,
        depends=tuple(deps),
    )


def parse_msg_file(path: Path) -> List[Tuple[str, str]]:
    """Parse ROS 2 .msg fields as [(field_type, field_name), ...]."""
    fields: List[Tuple[str, str]] = []
    for raw_line in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) >= 2:
            fields.append((parts[0], parts[1]))
    return fields


def _parse_pose(pose_text: Optional[str]) -> Tuple[float, ...]:
    if not pose_text:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    vals = [float(v) for v in pose_text.strip().split()]
    while len(vals) < 6:
        vals.append(0.0)
    return tuple(vals[:6])


def _parse_floats(text: Optional[str]) -> Tuple[float, ...]:
    if not text:
        return ()
    return tuple(float(v) for v in text.strip().split())


def parse_warehouse_sdf(path: Path) -> Dict[str, Any]:
    """Parse warehouse.sdf world geometry, plugins, and physics settings."""
    root = ET.parse(str(path)).getroot()
    world = root.find("world")
    if world is None:
        raise ValueError(f"No <world> element found in {path}")

    physics_el = world.find("physics")
    physics: Dict[str, Optional[float]] = {}
    if physics_el is not None:
        for tag in (
            "max_step_size",
            "real_time_factor",
            "real_time_update_rate",
        ):
            val = physics_el.findtext(tag)
            physics[tag] = float(val) if val is not None else None

    plugins: List[Dict[str, Optional[str]]] = []
    for pl in world.findall("plugin"):
        plugins.append({
            "filename": pl.get("filename"),
            "name": pl.get("name"),
            "render_engine": (
                pl.findtext("render_engine").strip()
                if pl.findtext("render_engine")
                else None
            ),
        })

    models: Dict[str, Dict[str, Any]] = {}
    for model in world.findall("model"):
        m_name = model.get("name", "")
        static_txt = (model.findtext("static") or "false").strip().lower()
        m_pose = _parse_pose(model.findtext("pose"))
        links: Dict[str, Dict[str, Any]] = {}
        for link in model.findall("link"):
            l_name = link.get("name", "")
            collisions = []
            for col in link.findall("collision"):
                box_sz = col.findtext("geometry/box/size")
                plane_sz = col.findtext("geometry/plane/size")
                collisions.append({
                    "name": col.get("name", ""),
                    "pose": _parse_pose(col.findtext("pose")),
                    "box_size": _parse_floats(box_sz),
                    "plane_size": _parse_floats(plane_sz),
                })
            visuals = []
            for vis in link.findall("visual"):
                box_sz = vis.findtext("geometry/box/size")
                visuals.append({
                    "name": vis.get("name", ""),
                    "pose": _parse_pose(vis.findtext("pose")),
                    "box_size": _parse_floats(box_sz),
                })
            links[l_name] = {
                "collisions": collisions,
                "visuals": visuals,
            }
        models[m_name] = {
            "static": static_txt == "true",
            "pose": m_pose,
            "links": links,
        }

    return {
        "world_name": world.get("name", ""),
        "physics": physics,
        "plugins": plugins,
        "models": models,
    }


def parse_box_sdf(path: Path) -> Dict[str, Any]:
    """Parse a box model.sdf for mass, inertia, geometry, and RGB color."""
    root = ET.parse(str(path)).getroot()
    model = root.find("model")
    if model is None:
        raise ValueError(f"No <model> element in {path}")
    link = model.find("link")
    if link is None:
        raise ValueError(f"No <link> element in {path}")

    mass_txt = link.findtext("inertial/mass")
    inertia_el = link.find("inertial/inertia")
    inertia = {}
    if inertia_el is not None:
        for comp in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz"):
            val = inertia_el.findtext(comp)
            if val is not None:
                inertia[comp] = float(val)

    col_size = _parse_floats(link.findtext("collision/geometry/box/size"))
    vis_size = _parse_floats(link.findtext("visual/geometry/box/size"))
    ambient = _parse_floats(link.findtext("visual/material/ambient"))
    diffuse = _parse_floats(link.findtext("visual/material/diffuse"))
    static_txt = (model.findtext("static") or "false").strip().lower()

    return {
        "model_name": model.get("name", ""),
        "static": static_txt == "true",
        "mass": float(mass_txt) if mass_txt is not None else 0.0,
        "inertia": inertia,
        "collision_size": col_size,
        "visual_size": vis_size,
        "ambient": ambient,
        "diffuse": diffuse,
    }


def _compose_poses(
    parent_pose: Tuple[float, ...], child_pose: Tuple[float, ...]
) -> Tuple[float, ...]:
    """Compose child_pose (in parent_pose frame) into model frame."""
    px, py, pz, pr, pp, pyaw = parent_pose
    cx, cy, cz, cr, cp, cyaw = child_pose
    if pr == 0.0 and pp == 0.0 and pyaw == 0.0:
        return (px + cx, py + cy, pz + cz, cr, cp, cyaw)
    cr_p, sr_p = math.cos(pr), math.sin(pr)
    cp_p, sp_p = math.cos(pp), math.sin(pp)
    cy_p, sy_p = math.cos(pyaw), math.sin(pyaw)
    # ZYX intrinsic rotation matrix R = Rz(yaw) * Ry(pitch) * Rx(roll)
    r00 = cy_p * cp_p
    r01 = cy_p * sp_p * sr_p - sy_p * cr_p
    r02 = cy_p * sp_p * cr_p + sy_p * sr_p
    r10 = sy_p * cp_p
    r11 = sy_p * sp_p * sr_p + cy_p * cr_p
    r12 = sy_p * sp_p * cr_p - cy_p * sr_p
    r20 = -sp_p
    r21 = cp_p * sr_p
    r22 = cp_p * cr_p
    wx = px + r00 * cx + r01 * cy + r02 * cz
    wy = py + r10 * cx + r11 * cy + r12 * cz
    wz = pz + r20 * cx + r21 * cy + r22 * cz
    return (wx, wy, wz, pr + cr, pp + cp, pyaw + cyaw)


def parse_burger_sdf(sdf_xml: str) -> Dict[str, Any]:
    """Parse TurtleBot3 Burger SDF string into links, sensors, and plugins."""
    root = ET.fromstring(sdf_xml)
    model = root.find("model")
    if model is None:
        raise ValueError("Missing <model> in Burger SDF")

    joints: Dict[str, Dict[str, str]] = {}
    for joint in model.findall("joint"):
        joints[joint.get("name", "")] = {
            "type": joint.get("type", ""),
            "parent": (joint.findtext("parent") or "").strip(),
            "child": (joint.findtext("child") or "").strip(),
        }

    raw_poses: Dict[str, Tuple[Tuple[float, ...], str]] = {}
    sensors: List[Dict[str, Any]] = []
    link_names: List[str] = []
    for link in model.findall("link"):
        l_name = link.get("name", "")
        link_names.append(l_name)
        pose_el = link.find("pose")
        pose_val = _parse_pose(pose_el.text if pose_el is not None else None)
        rel_to = (
            (pose_el.get("relative_to") or "").strip()
            if pose_el is not None
            else ""
        )
        raw_poses[l_name] = (pose_val, rel_to)
        for sensor in link.findall("sensor"):
            sensors.append({
                "name": sensor.get("name", ""),
                "type": sensor.get("type", ""),
                "link": l_name,
                "topic": (sensor.findtext("topic") or "").strip(),
                "samples": int(
                    sensor.findtext("ray/scan/horizontal/samples") or 0
                ),
                "range_min": float(
                    sensor.findtext("ray/range/min") or 0.0
                ),
                "range_max": float(
                    sensor.findtext("ray/range/max") or 0.0
                ),
                "horizontal_fov": float(
                    sensor.findtext("camera/horizontal_fov") or 0.0
                ),
                "image_width": int(
                    sensor.findtext("camera/image/width") or 0
                ),
                "image_height": int(
                    sensor.findtext("camera/image/height") or 0
                ),
            })

    resolved_poses: Dict[str, Tuple[float, ...]] = {}

    def _resolve_link_pose(name: str, seen: set) -> Tuple[float, ...]:
        if name in resolved_poses:
            return resolved_poses[name]
        if name not in raw_poses or name in seen:
            return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        seen.add(name)
        local_pose, rel_to = raw_poses[name]
        if not rel_to or rel_to == "__model__":
            resolved = local_pose
        else:
            ref_link = rel_to
            if ref_link not in raw_poses and ref_link in joints:
                ref_link = joints[ref_link]["parent"]
            parent_pose = _resolve_link_pose(ref_link, seen)
            resolved = _compose_poses(parent_pose, local_pose)
        resolved_poses[name] = resolved
        return resolved

    links: Dict[str, Dict[str, Any]] = {}
    for l_name in link_names:
        links[l_name] = {"pose": _resolve_link_pose(l_name, set())}

    plugins: Dict[str, Dict[str, str]] = {}
    for pl in model.findall("plugin"):
        pl_name = pl.get("name", "")
        fields = {
            child.tag: (child.text or "").strip()
            for child in pl
            if child.text
        }
        plugins[pl_name] = fields

    return {
        "model_name": model.get("name", ""),
        "links": links,
        "joints": joints,
        "sensors": sensors,
        "plugins": plugins,
    }


def parse_burger_urdf(urdf_xml: str) -> Dict[str, Any]:
    """Parse TurtleBot3 Burger URDF string and compute cumulative link XYZ."""
    root = ET.fromstring(urdf_xml)
    links = [link.get("name", "") for link in root.findall("link")]
    joints: List[Dict[str, Any]] = []
    parent_map: Dict[str, Tuple[str, Tuple[float, ...]]] = {}

    for joint in root.findall("joint"):
        parent_el = joint.find("parent")
        child_el = joint.find("child")
        origin_el = joint.find("origin")
        parent = parent_el.get("link", "") if parent_el is not None else ""
        child = child_el.get("link", "") if child_el is not None else ""
        raw_xyz = (
            list(_parse_floats(origin_el.get("xyz")))
            if origin_el is not None and origin_el.get("xyz")
            else [0.0, 0.0, 0.0]
        )
        while len(raw_xyz) < 3:
            raw_xyz.append(0.0)
        xyz = tuple(raw_xyz[:3])
        joints.append({
            "name": joint.get("name", ""),
            "type": joint.get("type", ""),
            "parent": parent,
            "child": child,
            "xyz": xyz,
        })
        parent_map[child] = (parent, xyz)

    cumulative_xyz: Dict[str, Tuple[float, float, float]] = {}
    for link_name in links:
        cx, cy, cz = 0.0, 0.0, 0.0
        cur = link_name
        visited = set()
        while cur in parent_map and cur not in visited:
            visited.add(cur)
            p_name, xyz = parent_map[cur]
            cx += xyz[0]
            cy += xyz[1]
            cz += xyz[2]
            cur = p_name
        cumulative_xyz[link_name] = (cx, cy, cz)

    return {
        "robot_name": root.get("name", ""),
        "links": links,
        "joints": joints,
        "cumulative_xyz": cumulative_xyz,
    }


@dataclass
class OccupancyGridMap:
    resolution: float
    origin_x: float
    origin_y: float
    origin_yaw: float
    width: int
    height: int
    pixels: List[List[int]]

    def world_to_pixel(self, x: float, y: float) -> Tuple[int, int]:
        """Map world (x, y) to (col, row) in PGM image coordinates."""
        dx = x - self.origin_x
        dy = y - self.origin_y
        if self.origin_yaw != 0.0:
            cos_y = math.cos(-self.origin_yaw)
            sin_y = math.sin(-self.origin_yaw)
            lx = cos_y * dx - sin_y * dy
            ly = sin_y * dx + cos_y * dy
        else:
            lx, ly = dx, dy
        col_f = lx / self.resolution
        # Row 0 is top (y_max = origin_y + height * resolution)
        row_f = (self.height * self.resolution - ly) / self.resolution
        col = int(round(col_f))
        row = int(round(row_f))
        if -1e-6 <= col_f <= self.width + 1e-6:
            col = max(0, min(self.width - 1, col))
        if -1e-6 <= row_f <= self.height + 1e-6:
            row = max(0, min(self.height - 1, row))
        return col, row

    def is_in_bounds(self, col: int, row: int) -> bool:
        return 0 <= col < self.width and 0 <= row < self.height

    def sample_world_pixel(self, x: float, y: float) -> int:
        """Return PGM value (0=occupied, 254=free) at world (x, y)."""
        col, row = self.world_to_pixel(x, y)
        if not self.is_in_bounds(col, row):
            raise IndexError(
                f"World ({x}, {y}) -> pixel ({col}, {row}) out of bounds "
                f"{self.width}x{self.height}"
            )
        return self.pixels[row][col]


def parse_map_yaml_and_pgm(yaml_path: Path) -> OccupancyGridMap:
    """Load map.yaml and binary P5 map.pgm into a world-coordinate map."""
    yaml_path = Path(yaml_path)
    meta = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    img_rel = meta["image"]
    pgm_path = (yaml_path.parent / img_rel).resolve()
    raw = pgm_path.read_bytes()

    # Parse P5 header: magic, width height, maxval (ignoring # comment lines)
    idx = 0
    tokens: List[str] = []
    n = len(raw)
    while len(tokens) < 4 and idx < n:
        while idx < n and raw[idx:idx + 1] in (b" ", b"\t", b"\r", b"\n"):
            idx += 1
        if idx < n and raw[idx:idx + 1] == b"#":
            while idx < n and raw[idx:idx + 1] != b"\n":
                idx += 1
            continue
        start = idx
        while idx < n and raw[idx:idx + 1] not in (
            b" ", b"\t", b"\r", b"\n"
        ):
            idx += 1
        if idx > start:
            tokens.append(raw[start:idx].decode("ascii"))

    if len(tokens) < 4 or tokens[0] != "P5":
        raise ValueError(f"Unsupported PGM header in {pgm_path}: {tokens}")
    # Skip single whitespace byte separating header from binary raster
    if idx < n and raw[idx:idx + 1] in (b" ", b"\t", b"\r", b"\n"):
        idx += 1

    width = int(tokens[1])
    height = int(tokens[2])
    maxval = int(tokens[3])
    if maxval <= 0 or maxval > 255:
        raise ValueError(
            f"Unsupported PGM maxval={maxval} in {pgm_path} (only 8-bit <=255)"
        )
    payload = raw[idx:idx + width * height]
    if len(payload) != width * height:
        raise ValueError(
            f"PGM payload mismatch: expected {width * height}, "
            f"got {len(payload)}"
        )

    pixels = [
        list(payload[r * width:(r + 1) * width]) for r in range(height)
    ]
    origin = meta["origin"]
    return OccupancyGridMap(
        resolution=float(meta["resolution"]),
        origin_x=float(origin[0]),
        origin_y=float(origin[1]),
        origin_yaw=float(origin[2]),
        width=width,
        height=height,
        pixels=pixels,
    )


def parse_nav2_yaml(path: Path) -> Dict[str, Any]:
    """Load a Nav2 YAML parameter file safely."""
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def parse_launch_declared_args(path: Path) -> Dict[str, Optional[str]]:
    """Extract DeclareLaunchArgument(name, default_value=...) from Python."""
    src_text = Path(path).read_text(encoding="utf-8")
    tree = ast.parse(src_text, filename=str(path))
    declared: Dict[str, Optional[str]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        func_name = (
            func.id if isinstance(func, ast.Name)
            else func.attr if isinstance(func, ast.Attribute)
            else ""
        )
        if func_name != "DeclareLaunchArgument":
            continue
        arg_name = None
        if node.args and isinstance(node.args[0], ast.Constant):
            arg_name = str(node.args[0].value)
        default_val = None
        for kw in node.keywords:
            if kw.arg == "name" and isinstance(kw.value, ast.Constant):
                arg_name = str(kw.value.value)
            elif kw.arg == "default_value" and isinstance(
                kw.value, ast.Constant
            ):
                default_val = str(kw.value.value)
        if arg_name:
            declared[arg_name] = default_val
    return declared


def extract_forwarded_launch_args(path: Path) -> Dict[str, List[str]]:
    """Inspect IncludeLaunchDescription targets and forwarded arg keys."""
    src = Path(path).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))
    forwarded: Dict[str, List[str]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        func_name = (
            func.id if isinstance(func, ast.Name)
            else func.attr if isinstance(func, ast.Attribute)
            else ""
        )
        if func_name != "IncludeLaunchDescription":
            continue
        target_label = "unknown"
        for sub in ast.walk(node):
            if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                if sub.value.endswith(".launch.py"):
                    target_label = sub.value
                    break
        keys: List[str] = []
        for kw in node.keywords:
            if kw.arg == "launch_arguments":
                arg_node = kw.value
                if isinstance(arg_node, ast.Call) and isinstance(
                    arg_node.func, ast.Attribute
                ):
                    arg_node = arg_node.func.value
                if isinstance(arg_node, ast.Dict):
                    for k in arg_node.keys:
                        if isinstance(k, ast.Constant) and isinstance(
                            k.value, str
                        ):
                            keys.append(k.value)
                elif isinstance(arg_node, (ast.List, ast.Tuple)):
                    for item in arg_node.elts:
                        if (
                            isinstance(item, (ast.Tuple, ast.List))
                            and item.elts
                        ):
                            k = item.elts[0]
                            if isinstance(k, ast.Constant) and isinstance(
                                k.value, str
                            ):
                                keys.append(k.value)
        forwarded[target_label] = keys
    return forwarded


def parse_shell_launch_flags(path: Path) -> Dict[str, str]:
    """Extract key:=value ROS 2 launch flags from a shell script."""
    text = Path(path).read_text(encoding="utf-8")
    flags: Dict[str, str] = {}
    for key, val in re.findall(r"([a-zA-Z0-9_]+):=([^\s]+)", text):
        flags[key] = val
    return flags
