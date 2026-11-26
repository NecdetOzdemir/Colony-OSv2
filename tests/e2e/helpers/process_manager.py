"""Process lifecycle management for Colony-OSv2 E2E simulation tests.

Launches ROS 2 / Gazebo subprocesses in isolated sessions (PGID), tracks
recursive children with psutil, sweeps stale FastDDS shared memory, and
escalates SIGINT -> SIGTERM -> SIGKILL cleanly on teardown without ever
invoking substring pkill patterns such as `pkill -f "ign|gz"`.
"""

import glob
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import time
from typing import Dict, List, Optional, Sequence

import psutil


# Exact process executable/script markers for Colony-OS simulation nodes.
SIM_PROCESS_EXACT_NAMES = frozenset({
    "queen_node",
    "worker_node",
    "parameter_bridge",
    "tf_relay.py",
    "box_spawner.py",
    "spawn_robots.py",
    "robot_state_publisher",
    "lifecycle_manager",
    "rviz2",
    "ign",
    "gz",
    "ruby",
})

GAZEBO_EXACT_NAMES = frozenset({"ign", "gz", "ruby"})
DIRECT_SIM_EXACT_NAMES = SIM_PROCESS_EXACT_NAMES - GAZEBO_EXACT_NAMES

NAV2_NODE_EXECUTABLES = frozenset({
    "controller_server",
    "planner_server",
    "bt_navigator",
    "amcl",
    "map_server",
    "velocity_smoother",
    "behavior_server",
    "smoother_server",
    "waypoint_follower",
    "component_container",
    "component_container_isolated",
})

NON_SIM_EXECUTABLES = frozenset({
    "tail",
    "head",
    "cat",
    "less",
    "more",
    "grep",
    "egrep",
    "fgrep",
    "rg",
    "ag",
    "awk",
    "sed",
    "vim",
    "vi",
    "nano",
    "code",
    "ps",
    "pgrep",
    "pkill",
    "kill",
    "killall",
    "wc",
    "sort",
    "uniq",
    "tee",
    "find",
    "ls",
    "stat",
    "pytest",
    "flake8",
})

SHELL_EXECUTABLES = frozenset({"bash", "sh", "zsh", "dash"})

COLONY_PKG_TOKENS = (
    "colony_bringup",
    "colony_navigation",
    "colony_worker",
    "colony_queen",
)

_SHELL_LAUNCH_RE = re.compile(
    r"(?:^|[;&|]\s*|\bexec\s+)"
    r"(?:ros2\s+(?:launch|run)\s+colony_\w+|ign\s+gazebo\b|gz\s+sim\b)"
)


def _active_fastdds_shm_bases() -> set:
    """Return basenames of /dev/shm/fastrtps* segments currently mapped by live processes."""
    active_bases = set()
    for maps_path in glob.glob("/proc/[0-9]*/maps"):
        try:
            with open(maps_path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if "/dev/shm/fastrtps" not in line:
                        continue
                    for token in line.split():
                        if token.startswith("/dev/shm/fastrtps"):
                            active_bases.add(
                                os.path.basename(token.replace("(deleted)", ""))
                            )
        except OSError:
            pass
    return active_bases


def clean_stale_fastdds_shm() -> int:
    """Remove orphaned FastDDS shared memory and semaphore files not mapped by live PIDs."""
    removed = 0
    active_bases = _active_fastdds_shm_bases()
    patterns = ("/dev/shm/fastrtps*", "/dev/shm/sem.fastrtps*")
    for pattern in patterns:
        for shm_path in glob.glob(pattern):
            try:
                fname = os.path.basename(shm_path)
                if any(base in fname for base in active_bases):
                    continue
                os.remove(shm_path)
                removed += 1
            except OSError:
                pass
    return removed


def _is_sim_process(name: str, cmdline: Sequence[str]) -> bool:
    """Check if a process belongs to a ROS 2 / Gazebo simulation."""
    base_name = os.path.basename(name or "")
    cmd_list = list(cmdline or ())
    cmd_exec_base = os.path.basename(cmd_list[0]) if cmd_list else ""
    joined = " ".join(cmd_list)

    if "pytest" in joined or "e2e" in joined or "flake8" in joined:
        return False

    if (
        base_name in NON_SIM_EXECUTABLES
        or cmd_exec_base in NON_SIM_EXECUTABLES
    ):
        return False

    if base_name in SHELL_EXECUTABLES or cmd_exec_base in SHELL_EXECUTABLES:
        return bool(_SHELL_LAUNCH_RE.search(joined))

    if (
        base_name in DIRECT_SIM_EXACT_NAMES
        or cmd_exec_base in DIRECT_SIM_EXACT_NAMES
    ):
        return True

    if base_name in GAZEBO_EXACT_NAMES or cmd_exec_base in GAZEBO_EXACT_NAMES:
        return "gazebo" in joined or "gz" in joined or "sim" in joined

    if (
        base_name.startswith("python")
        or cmd_exec_base.startswith("python")
    ):
        for arg in cmd_list[1:]:
            if not arg or arg.startswith("-"):
                continue
            arg_base = os.path.basename(arg)
            if arg_base in DIRECT_SIM_EXACT_NAMES:
                return True
            if arg_base == "ros2" and any(
                pkg in joined for pkg in COLONY_PKG_TOKENS
            ):
                return True
            break
        return False

    if base_name == "ros2" or cmd_exec_base == "ros2":
        return any(pkg in joined for pkg in COLONY_PKG_TOKENS)

    if (
        base_name in NAV2_NODE_EXECUTABLES
        or cmd_exec_base in NAV2_NODE_EXECUTABLES
    ):
        return "colony_navigation" in joined or "worker_" in joined

    return False


def find_active_sim_processes(
    exclude_pids: Optional[Sequence[int]] = None,
) -> List[Dict[str, object]]:
    """Return active simulation processes without substring false positives."""
    excluded = set(exclude_pids or ())
    excluded.add(os.getpid())
    found: List[Dict[str, object]] = []
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            pid = proc.info["pid"]
            if pid in excluded:
                continue
            name = proc.info.get("name") or ""
            cmdline = proc.info.get("cmdline") or []
            if _is_sim_process(name, cmdline):
                found.append({
                    "pid": pid,
                    "name": name,
                    "cmdline": " ".join(cmdline),
                })
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return found


def build_ros_bash_command(
    repo_root: Path,
    command: str,
    ros_distro: str = "humble",
) -> List[str]:
    """Build a bash -lc command sourcing ROS 2 and workspace install."""
    ros_setup = shlex.quote(f"/opt/ros/{ros_distro}/setup.bash")
    ws_setup = shlex.quote(str(Path(repo_root) / "install" / "setup.bash"))
    script = f"source {ros_setup} && source {ws_setup} && {command}"
    return ["bash", "-lc", script]


class SimulationProcessManager:
    """Manages a simulation process group with deterministic PGID teardown."""

    def __init__(
        self,
        cmd: Sequence[str],
        cwd: Optional[Path] = None,
        log_path: Optional[Path] = None,
        env: Optional[Dict[str, str]] = None,
        sweep_shm: bool = True,
        require_clean_env: bool = True,
    ):
        self.cmd = list(cmd)
        self.cwd = str(cwd) if cwd is not None else None
        self.log_path = Path(log_path) if log_path is not None else None
        self.env = env
        self.sweep_shm = sweep_shm
        self.require_clean_env = require_clean_env
        self.proc: Optional[subprocess.Popen] = None
        self.pgid: Optional[int] = None
        self._log_file = None
        self._tracked_pids: List[int] = []

    def __enter__(self) -> "SimulationProcessManager":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.terminate()

    def start(self) -> subprocess.Popen:
        """Verify pre-flight hygiene and spawn process in a new session."""
        if self.require_clean_env:
            active = find_active_sim_processes()
            if active:
                summary = "; ".join(
                    f"{p['pid']}:{p['name']}" for p in active[:5]
                )
                raise RuntimeError(
                    f"Active simulation processes detected before start: "
                    f"{summary}"
                )

        if self.sweep_shm:
            clean_stale_fastdds_shm()

        merged_env = os.environ.copy()
        if self.env:
            merged_env.update(self.env)

        stdout_target = subprocess.PIPE
        stderr_target = subprocess.STDOUT
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_file = open(
                self.log_path, "w", encoding="utf-8", buffering=1
            )
            stdout_target = self._log_file
            stderr_target = subprocess.STDOUT

        self.proc = subprocess.Popen(
            self.cmd,
            cwd=self.cwd,
            env=merged_env,
            stdout=stdout_target,
            stderr=stderr_target,
            start_new_session=True,
            text=True,
        )
        try:
            self.pgid = os.getpgid(self.proc.pid)
        except OSError:
            self.pgid = self.proc.pid
        return self.proc

    def snapshot_descendants(self) -> List[int]:
        """Collect all recursive descendant PIDs via psutil."""
        if self.proc is None:
            return []
        pids = [self.proc.pid]
        try:
            parent = psutil.Process(self.proc.pid)
            for child in parent.children(recursive=True):
                pids.append(child.pid)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        # Preserve unique order
        seen = set()
        unique: List[int] = []
        for pid in pids:
            if pid not in seen:
                seen.add(pid)
                unique.append(pid)
        self._tracked_pids = unique
        return unique

    def is_running(self) -> bool:
        """Return True if the root spawned process has not exited."""
        return self.proc is not None and self.proc.poll() is None

    def wait_for_exit(self, timeout_sec: float) -> Optional[int]:
        """Wait up to timeout_sec for the root process to exit."""
        if self.proc is None:
            return None
        try:
            return self.proc.wait(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            return None

    def read_log(self) -> str:
        """Read captured stdout/stderr log if log_path was provided."""
        if self.log_path is None or not self.log_path.exists():
            return ""
        return self.log_path.read_text(encoding="utf-8", errors="ignore")

    def _alive_tracked_pids(self, candidates: Sequence[int]) -> List[int]:
        alive: List[int] = []
        for pid in candidates:
            try:
                p = psutil.Process(pid)
                if p.is_running() and p.status() != psutil.STATUS_ZOMBIE:
                    alive.append(pid)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return alive

    def _signal_group_and_pids(
        self, sig: int, pids: Sequence[int]
    ) -> None:
        if self.pgid is not None:
            try:
                os.killpg(self.pgid, sig)
            except ProcessLookupError:
                pass
            except OSError:
                pass
        for pid in pids:
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
            except OSError:
                pass

    def _wait_pids_dead(
        self, pids: Sequence[int], timeout_sec: float
    ) -> List[int]:
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            if self.proc is not None and self.proc.poll() is None:
                try:
                    self.proc.wait(timeout=0.05)
                except subprocess.TimeoutExpired:
                    pass
            alive = self._alive_tracked_pids(pids)
            if not alive:
                return []
            time.sleep(0.1)
        return self._alive_tracked_pids(pids)

    def terminate(
        self,
        sigint_wait: float = 5.0,
        sigterm_wait: float = 3.0,
        sigkill_wait: float = 2.0,
    ) -> List[int]:
        """Escalate SIGINT -> SIGTERM -> SIGKILL across PGID + children."""
        if self.proc is None:
            return []

        tracked = self.snapshot_descendants()
        if self.proc.poll() is None or self._alive_tracked_pids(tracked):
            self._signal_group_and_pids(signal.SIGINT, tracked)
            remaining = self._wait_pids_dead(tracked, sigint_wait)
            if remaining:
                self._signal_group_and_pids(signal.SIGTERM, remaining)
                remaining = self._wait_pids_dead(remaining, sigterm_wait)
            if remaining:
                self._signal_group_and_pids(signal.SIGKILL, remaining)
                remaining = self._wait_pids_dead(remaining, sigkill_wait)
        else:
            remaining = []

        if self.proc.poll() is None:
            try:
                self.proc.kill()
                self.proc.wait(timeout=1.0)
            except Exception:
                pass

        if self._log_file is not None:
            try:
                self._log_file.close()
            except OSError:
                pass
            self._log_file = None

        if self.sweep_shm:
            clean_stale_fastdds_shm()

        return self._alive_tracked_pids(tracked)
