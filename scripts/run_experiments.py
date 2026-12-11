#!/usr/bin/env python3
"""Automated paired experiment runner for Colony-OSv2 (Phase 7: FCFS vs AUCTION)."""

import argparse
import glob
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from typing import Dict, List, Optional


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
ORPHAN_CLEANUP_PATTERN = (
    'ign gazebo|ruby.*ign gazebo|ign-gazebo|ros_gz_bridge|parameter_bridge|'
    'box_spawner|spawn_robots|robot_state_publisher|queen_node|worker_node|'
    'marvel_planner|fog_of_war_mapper|depthimage_to_laserscan|logger_node|'
    'nav2_|lifecycle_manager|tf_relay'
)


class _SignalStop(Exception):
    """Raised when SIGINT or SIGTERM interrupts the suite."""


def _clean_user_shm() -> None:
    uid = os.getuid()
    for path in glob.glob('/dev/shm/fastrtps*') + glob.glob('/dev/shm/sem.fastrtps*'):
        try:
            if os.path.isfile(path) and not os.path.islink(path) and os.stat(path).st_uid == uid:
                os.remove(path)
        except OSError:
            pass


def _ancestor_pids() -> set:
    ancestors = set()
    cur = os.getpid()
    while cur > 1:
        ancestors.add(cur)
        try:
            with open(f'/proc/{cur}/stat', 'r', encoding='utf-8') as fh:
                parts = fh.read().split()
                ppid = int(parts[3])
            if ppid <= 1 or ppid in ancestors:
                break
            cur = ppid
        except OSError:
            break
    return ancestors


def _find_orphan_pids() -> List[int]:
    ancestors = _ancestor_pids()
    res = subprocess.run(
        ['pgrep', '-u', str(os.getuid()), '-f', ORPHAN_CLEANUP_PATTERN],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    if res.returncode != 0 or not res.stdout.strip():
        return []
    pids = []
    for line in res.stdout.strip().splitlines():
        try:
            pid = int(line.strip())
            if pid not in ancestors:
                pids.append(pid)
        except ValueError:
            continue
    return pids


def cleanup_orphans() -> None:
    """Terminate leftover ROS 2 / Gazebo simulation processes and shared-memory files."""
    for sig, wait_rounds in ((signal.SIGTERM, 5), (signal.SIGKILL, 2)):
        pids = _find_orphan_pids()
        if not pids:
            break
        for pid in pids:
            try:
                os.kill(pid, sig)
            except OSError:
                pass
        for _ in range(wait_rounds):
            if not _find_orphan_pids():
                break
            time.sleep(0.4)
    _clean_user_shm()


def _terminate_process_group(proc: Optional[subprocess.Popen]) -> None:
    if proc is None:
        return
    try:
        pgid = os.getpgid(proc.pid)
    except OSError:
        pgid = None

    for sig, timeout_sec in ((signal.SIGINT, 10.0), (signal.SIGTERM, 5.0), (signal.SIGKILL, 2.0)):
        try:
            if pgid is not None:
                os.killpg(pgid, sig)
            elif proc.poll() is None:
                proc.send_signal(sig)
            if proc.poll() is None:
                proc.wait(timeout=timeout_sec)
            else:
                time.sleep(0.5)
        except ProcessLookupError:
            break
        except subprocess.TimeoutExpired:
            continue
        except OSError:
            break


def run_single_experiment(
    mode: str,
    seed: int,
    output_dir: str,
    timeout_sec: float,
    stall_timeout_sec: float,
    post_delivery_grace_sec: float,
    startup_timeout_sec: float = 80.0,
    run_idx: int = 0,
    attempt: int = 0,
) -> Dict[str, object]:
    """Run one headless Colony-OSv2 simulation with logger_node enabled."""
    run_id = f'{mode.lower()}_seed{seed}'
    logs_dir = os.path.join(output_dir, 'logs')
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)
    log_path = os.path.join(logs_dir, f'{run_id}.log')

    ros_setup = '/opt/ros/humble/setup.bash'
    ws_setup = os.path.join(REPO_ROOT, 'install', 'setup.bash')
    if not os.path.isfile(ros_setup) or not os.path.isfile(ws_setup):
        raise RuntimeError(
            'ROS 2 Humble or workspace install/setup.bash missing. Run colcon build first.'
        )

    cleanup_orphans()

    launch_cmd = (
        f'source {shlex.quote(ros_setup)} && '
        f'source {shlex.quote(ws_setup)} && '
        f'exec ros2 launch colony_bringup system.launch.py '
        f'headless:=true use_rviz:=false '
        f'algorithm_mode:={shlex.quote(mode)} '
        f'random_seed:={shlex.quote(str(seed))} '
        f'enable_logger:=true '
        f'run_id:={shlex.quote(run_id)} '
        f'results_dir:={shlex.quote(output_dir)}'
    )

    env = os.environ.copy()
    env['PYTHONUNBUFFERED'] = '1'
    env['RCUTILS_LOGGING_BUFFERED_STREAM'] = '0'
    env['ROS_LOCALHOST_ONLY'] = '1'
    env['ROS_DOMAIN_ID'] = str(50 + ((int(run_idx) * 3 + int(attempt)) % 45))
    env['IGN_IP'] = '127.0.0.1'
    env['GZ_IP'] = '127.0.0.1'
    env['IGN_PARTITION'] = f'colony_exp_{run_id}_{os.getpid()}_{attempt}'
    env['GZ_PARTITION'] = env['IGN_PARTITION']

    print(
        f"🚀 [{run_id}] Launching headless run (attempt={attempt + 1}, ROS_DOMAIN_ID={env['ROS_DOMAIN_ID']}) "
        f'-> log: {log_path}'
    )

    re_nav2_ready = re.compile(r'\[(worker_[123])\] Nav2 ready & Fog-of-War TF active!')
    re_progress = re.compile(
        r'(ALL 10 BOXES SUCCESSFULLY COLLECTED|ALL_BOXES_DELIVERED|ALL_PARKED_HOME|'
        r'COMPLETED! Box:|BOX DETECTED:|EXPLORATION_COMPLETE|'
        r'RGB-D CAMERA DETECTED|Task Assignment received:|Arena explored:)'
    )
    re_all_boxes = re.compile(r'(ALL 10 BOXES SUCCESSFULLY COLLECTED|\[Logger\] ALL_BOXES_DELIVERED)')
    re_all_parked = re.compile(r'\[Logger\] ALL_PARKED_HOME')

    start_wall = time.time()
    last_progress_wall = start_wall
    all_delivered_wall: Optional[float] = None
    ready_workers: set = set()
    status = 'TIMEOUT'
    proc: Optional[subprocess.Popen] = None

    with open(log_path, 'w', encoding='utf-8', buffering=1) as log_fh:
        proc = subprocess.Popen(
            ['/bin/bash', '-c', launch_cmd],
            cwd=REPO_ROOT,
            env=env,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        last_read_pos = 0
        try:
            while True:
                now = time.time()
                if (now - start_wall) >= timeout_sec:
                    status = 'TIMEOUT'
                    break

                if proc.poll() is not None:
                    status = 'EXITED_EARLY'
                    break

                try:
                    with open(log_path, 'r', encoding='utf-8', errors='replace') as rf:
                        rf.seek(last_read_pos)
                        chunk = rf.read()
                        last_read_pos = rf.tell()
                except OSError:
                    chunk = ''

                if chunk:
                    for line in chunk.splitlines():
                        m_ready = re_nav2_ready.search(line)
                        if m_ready:
                            ready_workers.add(m_ready.group(1))
                        if re_progress.search(line):
                            last_progress_wall = now
                        if re_all_boxes.search(line) and all_delivered_wall is None:
                            all_delivered_wall = now
                            print(f'📦 [{run_id}] All boxes delivered; waiting for Return-Home park...')
                        if re_all_parked.search(line):
                            status = 'COMPLETED_AND_PARKED'
                            break

                if status == 'COMPLETED_AND_PARKED':
                    time.sleep(2.0)
                    break

                if len(ready_workers) < 3 and (now - start_wall) >= startup_timeout_sec:
                    status = 'STARTUP_INCOMPLETE'
                    print(
                        f'⚠️ [{run_id}] Startup incomplete after {startup_timeout_sec:.0f}s '
                        f'({len(ready_workers)}/3 workers Nav2-ready: {sorted(ready_workers)})'
                    )
                    break

                if all_delivered_wall is not None and (now - all_delivered_wall) >= post_delivery_grace_sec:
                    status = 'ALL_BOXES_DELIVERED'
                    break

                if (now - last_progress_wall) >= stall_timeout_sec:
                    status = 'STALLED'
                    break

                time.sleep(1.0)
        finally:
            _terminate_process_group(proc)
            cleanup_orphans()
            time.sleep(3.0)

    wall_sec = round(time.time() - start_wall, 1)
    summary_path = os.path.join(output_dir, f'{run_id}_summary.json')
    boxes_delivered = 0
    coverage = 0.0
    if os.path.isfile(summary_path):
        try:
            with open(summary_path, 'r', encoding='utf-8') as sf:
                summary = json.load(sf)
            boxes_delivered = int(summary.get('boxes_delivered', 0))
            coverage = float(summary.get('final_coverage_pct', 0.0))
        except Exception:
            pass

    print(
        f'✅ [{run_id}] Finished status={status} | boxes={boxes_delivered}/10 '
        f'| coverage={coverage:.1f}% | wall={wall_sec:.1f}s'
    )
    return {
        'run_id': run_id,
        'mode': mode,
        'seed': seed,
        'status': status,
        'boxes_delivered': boxes_delivered,
        'coverage_pct': coverage,
        'wall_sec': wall_sec,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description='Run paired FCFS vs AUCTION Colony-OSv2 experiments and analyze results.'
    )
    parser.add_argument(
        '--seeds',
        type=int,
        nargs='+',
        default=[1, 2, 3, 4, 5],
        help='Random seeds to evaluate across all modes (default: 1 2 3 4 5)',
    )
    parser.add_argument(
        '--modes',
        nargs='+',
        default=['FCFS', 'AUCTION'],
        choices=['FCFS', 'AUCTION'],
        help='Algorithm modes to run (default: FCFS AUCTION)',
    )
    parser.add_argument(
        '--output-dir',
        default=os.path.join(REPO_ROOT, 'results'),
        help='Directory for CSV/JSON run outputs and analysis charts',
    )
    parser.add_argument('--timeout', type=float, default=1200.0, help='Max wall seconds per run')
    parser.add_argument('--stall-timeout', type=float, default=180.0, help='No-progress watchdog seconds')
    parser.add_argument(
        '--startup-timeout',
        type=float,
        default=80.0,
        help='Max wall seconds to wait for all 3 workers to become Nav2-ready before retry',
    )
    parser.add_argument(
        '--max-startup-retries',
        type=int,
        default=2,
        help='Maximum number of retries if Nav2 startup fails for any worker',
    )
    parser.add_argument(
        '--post-delivery-grace',
        type=float,
        default=45.0,
        help='Seconds to wait for Return-Home park after all 10 boxes are delivered',
    )
    parser.add_argument(
        '--skip-analysis',
        action='store_true',
        help='Skip analyze_results statistical summary and chart generation',
    )
    args = parser.parse_args(argv)

    def _handle_sig(signum, _frame):
        raise _SignalStop(f'Interrupted by signal {signum}')

    prev_int = signal.signal(signal.SIGINT, _handle_sig)
    prev_term = signal.signal(signal.SIGTERM, _handle_sig)

    results: List[Dict[str, object]] = []
    try:
        total_runs = len(args.seeds) * len(args.modes)
        run_num = 0
        for seed in args.seeds:
            for mode in args.modes:
                run_num += 1
                print(f'\n=== Run {run_num}/{total_runs}: mode={mode}, seed={seed} ===')
                res = None
                for attempt in range(args.max_startup_retries + 1):
                    res = run_single_experiment(
                        mode=mode,
                        seed=seed,
                        output_dir=args.output_dir,
                        timeout_sec=args.timeout,
                        stall_timeout_sec=args.stall_timeout,
                        post_delivery_grace_sec=args.post_delivery_grace,
                        startup_timeout_sec=args.startup_timeout,
                        run_idx=run_num,
                        attempt=attempt,
                    )
                    if res['status'] != 'STARTUP_INCOMPLETE':
                        break
                results.append(res)
    except _SignalStop as exc:
        print(f'\n🛑 {exc}')
        cleanup_orphans()
        return 130
    finally:
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)

    if not args.skip_analysis:
        try:
            from colony_logger.analyze_results import analyze_directory
            outputs = analyze_directory(args.output_dir)
            print(f"\n📊 Analysis saved to: {outputs['analysis_dir']}")
            print(f"📄 Thesis summary:    {outputs['report_md']}")
        except Exception as exc:
            print(f'⚠️ Analysis failed: {exc}', file=sys.stderr)
            return 1

    return 0


if __name__ == '__main__':
    sys.exit(main())
