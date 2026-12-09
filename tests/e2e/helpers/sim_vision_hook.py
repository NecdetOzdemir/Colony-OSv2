"""Visual verification (sim-vision) X11 window focus & capture helper."""

import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image


SIM_VISION_SCRIPT = Path(
    os.environ.get(
        "SIM_VISION_SCRIPT",
        str(Path.home() / ".gemini/config/skills/sim-vision/scripts/record_sim.py"),
    )
)
IDE_EXCLUDES = ("Antigravity IDE", "Colony-OSv2 -", "Visual Studio Code")
SIM_TITLE_KEYWORDS = ("gazebo", "gz ", "ignition", "rviz")


def list_x11_windows(display: str = ":1") -> List[Tuple[str, str]]:
    """Return [(window_id, title), ...] from `wmctrl -l` on X11 display."""
    env = os.environ.copy()
    env["DISPLAY"] = display
    res = subprocess.run(
        ["wmctrl", "-l"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        timeout=5.0,
    )
    if res.returncode != 0:
        return []
    windows: List[Tuple[str, str]] = []
    for line in res.stdout.splitlines():
        parts = line.split(None, 3)
        if len(parts) >= 4:
            windows.append((parts[0], parts[3]))
    return windows


def find_sim_window_ids(display: str = ":1") -> List[str]:
    """Return Gazebo/RViz2 window IDs excluding IDE windows."""
    matched: List[str] = []
    for win_id, title in list_x11_windows(display=display):
        if any(excl.lower() in title.lower() for excl in IDE_EXCLUDES):
            continue
        title_l = title.lower()
        if any(kw in title_l for kw in SIM_TITLE_KEYWORDS):
            matched.append(win_id)
    return matched


def find_ide_window_ids(display: str = ":1") -> List[int]:
    """Return integer X11 window IDs for known IDE windows."""
    matched: List[int] = []
    for win_id, title in list_x11_windows(display=display):
        if any(excl.lower() in title.lower() for excl in IDE_EXCLUDES):
            try:
                matched.append(int(win_id, 16))
            except ValueError:
                continue
    return matched


def get_x11_stacking_order(display: str = ":1") -> List[int]:
    """Return X11 window IDs in bottom-to-top stacking order via xprop."""
    env = os.environ.copy()
    env["DISPLAY"] = display
    res = subprocess.run(
        ["xprop", "-root", "_NET_CLIENT_LIST_STACKING"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        timeout=5.0,
    )
    if res.returncode != 0:
        return []
    return [int(tok, 16) for tok in re.findall(r"0x[0-9a-fA-F]+", res.stdout)]


def focus_sim_windows_by_id(display: str = ":1") -> List[str]:
    """Focus Gazebo/RViz2 windows via `wmctrl -i -a <id>`."""
    env = os.environ.copy()
    env["DISPLAY"] = display
    win_ids = find_sim_window_ids(display=display)
    focused: List[str] = []
    for win_id in win_ids:
        res = subprocess.run(
            ["wmctrl", "-i", "-a", win_id],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
            timeout=3.0,
        )
        if res.returncode == 0:
            focused.append(win_id)
    if focused:
        time.sleep(0.5)
    return focused


def run_sim_vision_capture(
    output_dir: Path,
    duration: float = 4.0,
    display: str = ":1",
    framerate: int = 15,
    focus_sim: bool = True,
    script_path: Path = SIM_VISION_SCRIPT,
) -> Tuple[int, str, str, Path, Path]:
    """Focus simulation windows by ID and run record_sim.py --no-focus."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if focus_sim:
        focus_sim_windows_by_id(display=display)

    cmd = [
        sys.executable,
        str(script_path),
        "--display", display,
        "--duration", str(duration),
        "--framerate", str(framerate),
        "--output-dir", str(out_dir),
        "--no-focus",
    ]
    res = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=max(20.0, duration + 20.0),
    )
    return (
        res.returncode,
        res.stdout,
        res.stderr,
        out_dir / "sim_record.mp4",
        out_dir / "sim_verify.png",
    )


def validate_vision_artifacts(
    video_path: Path, grid_path: Path
) -> Optional[str]:
    """Validate non-empty MP4 video and non-blank 2x2 sim_verify.png."""
    if not video_path.exists() or video_path.stat().st_size <= 1024:
        return f"Missing or tiny video file: {video_path}"
    if not grid_path.exists() or grid_path.stat().st_size <= 1024:
        return f"Missing or tiny grid image: {grid_path}"

    with Image.open(grid_path) as img:
        rgb = img.convert("RGB")
        arr = np.asarray(rgb, dtype=np.float32)

    h, w, _ = arr.shape
    if w < 320 or h < 240:
        return f"Unexpectedly small grid dimensions: {w}x{h}"

    hw, hh = w // 2, h // 2
    quadrants = (
        arr[:hh, :hw],
        arr[:hh, hw:],
        arr[hh:, :hw],
        arr[hh:, hw:],
    )
    unmasked_quads: List[np.ndarray] = []
    for idx, quad in enumerate(quadrants):
        qh, qw = quad.shape[:2]
        mask = np.ones((qh, qw), dtype=bool)
        # Mask out top-left timestamp overlay ("T + X.X sn" HUD box)
        mask_h = min(qh // 2, max(80, int(round(qh * 80.0 / 540.0))))
        mask_w = min(qw // 2, max(280, int(round(qw * 280.0 / 960.0))))
        mask[:mask_h, :mask_w] = False
        # Mask out 4px border margin containing record_sim.py #444444 dividers
        if qh > 16 and qw > 16:
            mask[:4, :] = False
            mask[-4:, :] = False
            mask[:, :4] = False
            mask[:, -4:] = False

        unmasked = quad[mask]
        unmasked_quads.append(unmasked)
        q_std = float(np.std(unmasked))
        q_ch_max_std = float(np.max(np.std(unmasked, axis=0)))
        if q_std < 3.0 or q_ch_max_std < 3.0:
            return f"Quadrant {idx} appears blank/uniform (std={q_std:.2f})"

    all_unmasked = np.concatenate(unmasked_quads, axis=0)
    overall_std = float(np.std(all_unmasked))
    if overall_std < 5.0:
        return f"Grid image appears blank/uniform (std={overall_std:.2f})"
    return None
