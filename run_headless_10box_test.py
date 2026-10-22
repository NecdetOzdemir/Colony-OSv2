#!/usr/bin/env python3
"""
run_headless_10box_test.py - Autonomous Headless Benchmark & Deadlock Detector for Colony-OS
Runs simulation at accelerated physics until all 10 boxes are delivered or detects any fleet stall.
"""

import os
import sys
import time
import signal
import subprocess
import re

LOG_FILE = "/tmp/headless_test.log"
TOTAL_BOXES = 10
STALL_TIMEOUT_SEC = 120.0  # Max seconds without any box progress after fleet starts
MAX_TEST_DURATION_SEC = 480.0 # 8 minutes maximum run ceiling

def cleanup():
    print("🧹 [Cleanup] Terminating any remaining simulation processes...")
    subprocess.run(
        'pkill -9 -f "system.launch.py|navigation.launch.py|workers.launch.py|queen_node|worker_node|rviz2|ign|gz" 2>/dev/null || true',
        shell=True
    )
    subprocess.run(
        'rm -f /dev/shm/fastrtps* /dev/shm/sem.fastrtps* 2>/dev/null || true',
        shell=True
    )

def main():
    cleanup()

    if os.path.exists(LOG_FILE):
        try:
            os.remove(LOG_FILE)
        except Exception:
            pass

    print("🚀 [Headless Test] Starting Colony-OS in full headless mode (headless:=true use_rviz:=false)...")
    print(f"🎯 Target: Collect and deliver ALL {TOTAL_BOXES} boxes.")
    print(f"⏱️ Stall Watchdog: {STALL_TIMEOUT_SEC}s inactivity threshold.")

    launch_cmd = (
        f"source /opt/ros/humble/setup.bash && "
        f"source /home/necdet/Colony-OSv2/install/setup.bash && "
        f"ros2 launch colony_bringup system.launch.py headless:=true use_rviz:=false > {LOG_FILE} 2>&1"
    )

    proc = subprocess.Popen(
        launch_cmd,
        shell=True,
        executable="/bin/bash",
        preexec_fn=os.setsid
    )

    start_time = time.time()
    last_progress_time = start_time + 60.0  # Allow 60s initial fleet bringup grace period
    completed_boxes = set()
    fleet_online = False

    re_box_completed = re.compile(r"🎉 \[Queen\] Task (\w+) COMPLETED! Box: (\w+)")
    re_box_detected = re.compile(r"📦 BOX DETECTED: (\w+)")
    re_stuck_detected = re.compile(r"⚠️ STUCK DETECTED! Robot has moved < 8cm")
    re_escape_complete = re.compile(r"Escape backup completed")
    re_all_done = re.compile(r"ALL 10 BOXES SUCCESSFULLY COLLECTED")

    last_log_pos = 0

    try:
        while True:
            time.sleep(2.0)
            now = time.time()
            elapsed = now - start_time

            # Read new lines from log
            if os.path.exists(LOG_FILE):
                with open(LOG_FILE, "r", encoding="utf-8", errors="ignore") as f:
                    f.seek(last_log_pos)
                    new_lines = f.readlines()
                    last_log_pos = f.tell()

                for line in new_lines:
                    if "Queen Node active!" in line:
                        fleet_online = True
                        print(f"👑 [t={elapsed:.1f}s] Colony Queen & Fleet online!")

                    m_det = re_box_detected.search(line)
                    if m_det:
                        b_name = m_det.group(1)
                        print(f"📦 [t={elapsed:.1f}s] Box discovered: {b_name}")

                    m_stuck = re_stuck_detected.search(line)
                    if m_stuck:
                        print(f"⚠️ [t={elapsed:.1f}s] Robot encountered corridor obstacle, executing escape backup...")

                    m_esc = re_escape_complete.search(line)
                    if m_esc:
                        print(f"🔄 [t={elapsed:.1f}s] Escape backup successful! Re-routing via alternative costmap path.")

                    m_comp = re_box_completed.search(line)
                    if m_comp:
                        t_id, b_id = m_comp.group(1), m_comp.group(2)
                        if b_id not in completed_boxes:
                            completed_boxes.add(b_id)
                            last_progress_time = now
                            print(f"✅ [t={elapsed:.1f}s] DELIVERED ({len(completed_boxes)}/{TOTAL_BOXES}): {b_id} (via {t_id})")

                    if re_all_done.search(line):
                        print(f"🏆 [t={elapsed:.1f}s] Queen confirmed: ALL {TOTAL_BOXES} BOXES DELIVERED!")

            # Check success condition
            if len(completed_boxes) >= TOTAL_BOXES:
                print("\n=======================================================")
                print(f"🎉 TEST SUCCESSFUL! All {TOTAL_BOXES} boxes delivered in {elapsed:.1f}s.")
                print(f"Delivered Boxes: {sorted(list(completed_boxes))}")
                print("=======================================================\n")
                break

            # Check stall / deadlock condition
            if fleet_online:
                time_since_progress = now - last_progress_time
                if time_since_progress > STALL_TIMEOUT_SEC:
                    print("\n🚨 =====================================================")
                    print(f"🚨 DEADLOCK TESPİT EDİLDİ! (Son {time_since_progress:.1f} saniyedir hiçbir kutu teslim edilemedi)")
                    print(f"Şu ana kadar teslim edilen kutular ({len(completed_boxes)}/{TOTAL_BOXES}): {sorted(list(completed_boxes))}")
                    print("Son log satırları:")
                    subprocess.run(f"tail -n 30 {LOG_FILE}", shell=True)
                    print("🚨 =====================================================\n")
                    sys.exit(1)

            # Check max timeout ceiling
            if elapsed > MAX_TEST_DURATION_SEC:
                print(f"\n⏱️ Test süresi maksimum tavana ulaştı ({MAX_TEST_DURATION_SEC}s). Tamamlanan: {len(completed_boxes)}/{TOTAL_BOXES}")
                break

    except KeyboardInterrupt:
        print("\n🛑 Kullanıcı tarafından durduruldu.")
    finally:
        print("🛑 [Headless Test] Test sonlandırılıyor...")
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGINT)
            time.sleep(3)
        except Exception:
            pass
        cleanup()

if __name__ == "__main__":
    main()
