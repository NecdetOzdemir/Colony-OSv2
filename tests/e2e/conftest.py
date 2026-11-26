"""Pytest configuration & lazy fixtures for Colony-OSv2 E2E test suite.

IMPORTANT: Never import `src/` Python packages or `rclpy` at module top level
so `pytest --collect-only` always succeeds cleanly without requiring a sourced
ROS 2 overlay or built workspace.
"""

import importlib
import os
from pathlib import Path
import sys
from typing import Callable, Dict, Optional, Sequence

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
TESTS_E2E_ROOT = Path(__file__).resolve().parent


def ensure_src_python_paths() -> None:
    """Lazily insert workspace source Python package roots into sys.path."""
    candidate_paths = [
        REPO_ROOT,
        SRC_ROOT / "colony_config",
        SRC_ROOT / "colony_queen",
        SRC_ROOT / "colony_worker",
        SRC_ROOT / "colony_logger",
        SRC_ROOT / "colony_description" / "scripts",
        SRC_ROOT / "colony_navigation" / "scripts",
    ]
    for path in reversed(candidate_paths):
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)


def import_colony_config():
    ensure_src_python_paths()
    return importlib.import_module("colony_config.config")


def import_coalition_manager():
    ensure_src_python_paths()
    mod = importlib.import_module("colony_queen.coalition_manager")
    return mod.CoalitionManager, mod.AUCTION_RETRY_COOLDOWN


def import_auction_allocator():
    ensure_src_python_paths()
    return importlib.import_module(
        "colony_queen.auction_allocator"
    ).AuctionAllocator


def import_fcfs_allocator():
    ensure_src_python_paths()
    return importlib.import_module(
        "colony_queen.fcfs_allocator"
    ).FCFSAllocator


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def src_root() -> Path:
    return SRC_ROOT


@pytest.fixture
def colony_config_mod():
    return import_colony_config()


@pytest.fixture
def sim_process_factory(tmp_path: Path) -> Callable:
    """Factory creating SimulationProcessManager with auto-cleanup."""
    from tests.e2e.helpers.process_manager import SimulationProcessManager

    managers = []

    def _launch(
        cmd: Sequence[str],
        log_name: str = "sim.log",
        env: Optional[Dict[str, str]] = None,
        require_clean_env: bool = True,
    ) -> SimulationProcessManager:
        mgr = SimulationProcessManager(
            cmd=cmd,
            cwd=REPO_ROOT,
            log_path=tmp_path / log_name,
            env=env,
            sweep_shm=True,
            require_clean_env=require_clean_env,
        )
        mgr.start()
        managers.append(mgr)
        return mgr

    yield _launch

    for mgr in reversed(managers):
        remaining = mgr.terminate()
        assert remaining == [], f"Orphaned sim PIDs: {remaining}"


@pytest.fixture
def ros_observer_factory():
    """Factory creating background RosTelemetryObserver instances."""
    from tests.e2e.helpers.ros_observer import RosTelemetryObserver

    observers = []

    def _create() -> RosTelemetryObserver:
        obs = RosTelemetryObserver()
        obs.start()
        observers.append(obs)
        return obs

    yield _create

    for obs in reversed(observers):
        obs.stop()


def build_sim_env(display: Optional[str] = None) -> Dict[str, str]:
    """Environment overrides for GPU/XCB stability when running Gazebo/RViz."""
    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "xcb"
    env["__NV_PRIME_RENDER_OFFLOAD"] = "1"
    env["__GLX_VENDOR_LIBRARY_NAME"] = "nvidia"
    env["VK_ICD_FILENAMES"] = "/usr/share/vulkan/icd.d/nvidia_icd.json"
    if display is not None:
        env["DISPLAY"] = display
    return env
