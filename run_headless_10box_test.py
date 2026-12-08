#!/usr/bin/env python3
"""
run_headless_10box_test.py - Autonomous Headless Benchmark & Deadlock Detector for Colony-OS
Runs simulation at accelerated physics until all 10 boxes are delivered or detects any fleet stall.
"""

import argparse
from collections import deque
import glob
import os
import re
import secrets
import shlex
import signal
import subprocess
import sys
import time

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
TOTAL_BOXES = 10
DEFAULT_TIMEOUT_SEC = 480.0
DEFAULT_STALL_TIMEOUT_SEC = 120.0
DEFAULT_STARTUP_TIMEOUT_SEC = 90.0

ORPHAN_CLEANUP_PATTERN = (
    "ign gazebo|ros_gz_bridge|parameter_bridge|box_spawner|spawn_robots|"
    "robot_state_publisher|queen_node|worker_node|marvel_planner|"
    "fog_of_war_mapper|depthimage_to_laserscan|nav2_|lifecycle_manager|tf_relay"
)


class _SignalStop(Exception):
    """Internal exception raised when SIGINT or SIGTERM is received."""


def _clean_user_shm() -> None:
    uid = os.getuid()
    for path in glob.glob("/dev/shm/fastrtps*") + glob.glob("/dev/shm/sem.fastrtps*"):
        try:
            if os.path.isfile(path) and not os.path.islink(path) and os.stat(path).st_uid == uid:
                os.remove(path)
        except OSError:
            pass


def _ancestor_pids() -> set:
    ancestors = set()
    pid = os.getpid()
    while pid > 1 and pid not in ancestors:
        ancestors.add(pid)
        try:
            with open(f"/proc/{pid}/stat", "r", encoding="utf-8") as f:
                stat_text = f.read()
            rparen = stat_text.rfind(")")
            ppid = int(stat_text[rparen + 2:].split()[1])
            pid = ppid
        except (OSError, ValueError, IndexError):
            break
    return ancestors


def _find_orphan_pids() -> list:
    uid_str = str(os.getuid())
    res = subprocess.run(
        ["pgrep", "-u", uid_str, "-f", ORPHAN_CLEANUP_PATTERN],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    if res.returncode != 0:
        return []
    excluded = _ancestor_pids()
    pids = []
    for line in res.stdout.splitlines():
        try:
            pid = int(line.strip())
        except ValueError:
            continue
        if pid not in excluded:
            pids.append(pid)
    return pids


def cleanup_orphans() -> None:
    print("🧹 [Cleanup] Terminating any remaining simulation processes...")
    pids = _find_orphan_pids()
    if pids:
        for pid in pids:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
        for _ in range(6):
            time.sleep(0.5)
            pids = _find_orphan_pids()
            if not pids:
                break
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
    _clean_user_shm()


def _print_log_tail(log_path: str, lines: int = 30) -> None:
    if not os.path.isfile(log_path):
        return
    try:
        with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
            tail = deque(f, maxlen=lines)
        for line in tail:
            print(line, end="")
    except OSError as exc:
        print(f"⚠️ Could not read log tail from {log_path}: {exc}")


def _pgid_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except OSError:
        return True


def _terminate_process_group(proc: subprocess.Popen) -> None:
    pgid = proc.pid
    for sig, wait_sec in ((signal.SIGINT, 5.0), (signal.SIGTERM, 3.0), (signal.SIGKILL, 2.0)):
        proc.poll()
        if not _pgid_alive(pgid):
            return
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            proc.poll()
            return
        except OSError:
            pass

        deadline = time.monotonic() + wait_sec
        while True:
            if proc.poll() is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    proc.wait(timeout=remaining)
                except subprocess.TimeoutExpired:
                    break
            proc.poll()
            if not _pgid_alive(pgid):
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(0.1, remaining))

    if proc.poll() is None:
        try:
            proc.kill()
            proc.wait(timeout=2.0)
        except Exception:
            pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Colony-OS 10-box headless benchmark runner")
    parser.add_argument("--mode", choices=["FCFS", "AUCTION"], default="FCFS", help="Task allocation mode")
    parser.add_argument(
        "--seed",
        type=str,
        default="1",
        help="Random seed integer for box spawner, or 'random' for a fresh layout",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SEC,
        help="Maximum total test duration in seconds",
    )
    parser.add_argument(
        "--stall-timeout",
        type=float,
        default=DEFAULT_STALL_TIMEOUT_SEC,
        help="Maximum seconds without box delivery progress after fleet comes online",
    )
    parser.add_argument(
        "--startup-timeout",
        type=float,
        default=DEFAULT_STARTUP_TIMEOUT_SEC,
        help="Maximum seconds to wait for Queen/fleet startup",
    )
    parser.add_argument(
        "--log-file",
        type=str,
        default=None,
        help="Path to simulation log file (defaults to <repo>/log/headless_test_<mode>_seed<seed>.log)",
    )
    args = parser.parse_args()
    if str(args.seed).strip().lower() == "random":
        args.seed = secrets.randbelow(900000) + 100000
        print(f"🎲 Auto-selected random seed: {args.seed}")
    else:
        try:
            args.seed = int(args.seed)
        except ValueError:
            print(f"❌ Invalid --seed value '{args.seed}': expected integer or 'random'.", file=sys.stderr)
            return 2

    ros_setup = "/opt/ros/humble/setup.bash"
    ws_setup = os.path.join(REPO_ROOT, "install", "setup.bash")
    if not os.path.isfile(ros_setup):
        print(f"❌ Missing ROS setup script: {ros_setup}", file=sys.stderr)
        return 1
    if not os.path.isfile(ws_setup):
        print(
            f"❌ Missing workspace setup script: {ws_setup}. Run 'colcon build --symlink-install' first.",
            file=sys.stderr,
        )
        return 1

    log_file = args.log_file or os.path.join(
        REPO_ROOT,
        "log",
        f"headless_test_{args.mode.lower()}_seed{args.seed}.log",
    )
    os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
    if os.path.exists(log_file):
        try:
            os.remove(log_file)
        except OSError:
            pass

    cleanup_orphans()

    print(
        f"🚀 [Headless Test] Starting Colony-OS "
        f"(mode={args.mode}, seed={args.seed}, headless:=true use_rviz:=false)..."
    )
    print(f"🎯 Target: Collect and deliver ALL {TOTAL_BOXES} boxes.")
    print(
        f"⏱️ Timeouts: startup={args.startup_timeout:.0f}s, "
        f"stall={args.stall_timeout:.0f}s, max={args.timeout:.0f}s."
    )
    print(f"📝 Log file: {log_file}")

    launch_cmd = (
        f"source {shlex.quote(ros_setup)} && "
        f"source {shlex.quote(ws_setup)} && "
        f"exec ros2 launch colony_bringup system.launch.py "
        f"headless:=true use_rviz:=false "
        f"algorithm_mode:={shlex.quote(args.mode)} "
        f"random_seed:={shlex.quote(str(args.seed))}"
    )

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["RCUTILS_LOGGING_BUFFERED_STREAM"] = "0"
    env["ROS_LOCALHOST_ONLY"] = "1"
    env["IGN_IP"] = "127.0.0.1"
    env["GZ_IP"] = "127.0.0.1"

    def _signal_handler(signum, _frame):
        raise _SignalStop(f"Received signal {signum}")

    prev_sigint = signal.signal(signal.SIGINT, _signal_handler)
    prev_sigterm = signal.signal(signal.SIGTERM, _signal_handler)

    log_fh = open(log_file, "w", encoding="utf-8", buffering=1)
    proc = subprocess.Popen(
        ["/bin/bash", "-c", launch_cmd],
        cwd=REPO_ROOT,
        env=env,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    start_time = time.time()
    last_progress_time = start_time
    completed_boxes = set()
    fleet_online = False
    exit_code = 1

    re_box_completed = re.compile(r"(?:🎉\s+)?\[Queen\] Task (\w+) COMPLETED! Box: (\w+)")
    re_box_detected = re.compile(r"(?:📦\s+)?BOX DETECTED: (\w+)")
    re_auction_closed = re.compile(r"(?:🏆\s+)?\[Queen Auction\] (Closed .+|.+closed with insufficient.+)")
    re_stuck_detected = re.compile(r"(?:⚠️\s+)?STUCK DETECTED! (?:Robot has moved|Moved) < 8cm")
    re_escape_complete = re.compile(r"Escape backup completed")
    re_all_done = re.compile(r"ALL 10 BOXES SUCCESSFULLY COLLECTED")

    last_log_pos = 0

    try:
        while True:
            time.sleep(1.0)
            now = time.time()
            elapsed = now - start_time
            rc = proc.poll()

            if os.path.exists(log_file):
                with open(log_file, "r", encoding="utf-8", errors="ignore") as f:
                    f.seek(last_log_pos)
                    new_lines = f.readlines()
                    last_log_pos = f.tell()

                for line in new_lines:
                    if "Queen Node active!" in line:
                        if not fleet_online:
                            fleet_online = True
                            last_progress_time = max(last_progress_time, now)
                        print(f"👑 [t={elapsed:.1f}s] Colony Queen & Fleet online!")

                    m_det = re_box_detected.search(line)
                    if m_det:
                        print(f"📦 [t={elapsed:.1f}s] Box discovered: {m_det.group(1)}")

                    m_auc = re_auction_closed.search(line)
                    if m_auc:
                        print(f"🏆 [t={elapsed:.1f}s] Auction: {m_auc.group(1)}")

                    if re_stuck_detected.search(line):
                        print(f"⚠️ [t={elapsed:.1f}s] Robot encountered corridor obstacle, executing escape backup...")

                    if re_escape_complete.search(line):
                        print(
                            f"🔄 [t={elapsed:.1f}s] Escape backup successful! "
                            "Re-routing via alternative costmap path."
                        )

                    m_comp = re_box_completed.search(line)
                    if m_comp:
                        t_id, b_id = m_comp.group(1), m_comp.group(2)
                        if b_id not in completed_boxes:
                            completed_boxes.add(b_id)
                            last_progress_time = now
                            print(
                                f"✅ [t={elapsed:.1f}s] DELIVERED "
                                f"({len(completed_boxes)}/{TOTAL_BOXES}): {b_id} (via {t_id})"
                            )

                    if re_all_done.search(line):
                        print(f"🏆 [t={elapsed:.1f}s] Queen confirmed: ALL {TOTAL_BOXES} BOXES DELIVERED!")

            if len(completed_boxes) >= TOTAL_BOXES:
                print("\n=======================================================")
                print(f"🎉 TEST SUCCESSFUL! All {TOTAL_BOXES} boxes delivered in {elapsed:.1f}s.")
                print(f"Delivered Boxes: {sorted(completed_boxes)}")
                print("=======================================================\n")
                exit_code = 0
                break

            if rc is not None:
                print(f"\n💥 [t={elapsed:.1f}s] Simulation process exited prematurely with code {rc}!")
                print("Last log lines:")
                _print_log_tail(log_file)
                exit_code = 1
                break

            if not fleet_online and elapsed > args.startup_timeout:
                print(
                    f"\n🚨 [t={elapsed:.1f}s] STARTUP TIMEOUT! Fleet did not come online "
                    f"within {args.startup_timeout:.1f}s."
                )
                print("Last log lines:")
                _print_log_tail(log_file)
                exit_code = 1
                break

            if fleet_online:
                time_since_progress = now - last_progress_time
                if time_since_progress > args.stall_timeout:
                    print("\n🚨 =====================================================")
                    print(
                        f"🚨 STALL DETECTED! No box delivered for {time_since_progress:.1f}s "
                        f"(threshold: {args.stall_timeout:.1f}s)."
                    )
                    print(f"Delivered so far ({len(completed_boxes)}/{TOTAL_BOXES}): {sorted(completed_boxes)}")
                    print("Last log lines:")
                    _print_log_tail(log_file)
                    print("🚨 =====================================================\n")
                    exit_code = 1
                    break

            if elapsed > args.timeout:
                print(
                    f"\n⏱️ MAX TIMEOUT REACHED ({args.timeout:.1f}s). "
                    f"Delivered: {len(completed_boxes)}/{TOTAL_BOXES}: {sorted(completed_boxes)}"
                )
                print("Last log lines:")
                _print_log_tail(log_file)
                exit_code = 1
                break

    except _SignalStop as exc:
        print(f"\n🛑 Test interrupted ({exc}).")
        exit_code = 1
    finally:
        print("🛑 [Headless Test] Shutting down simulation...")
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)
        _terminate_process_group(proc)
        try:
            log_fh.close()
        except OSError:
            pass
        cleanup_orphans()

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
