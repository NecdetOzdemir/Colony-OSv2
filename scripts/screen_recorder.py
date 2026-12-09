#!/usr/bin/env python3
"""
screen_recorder.py - Autonomous Screen Recording & Snapshot Engine for Visual Verification Loop
Captures video and periodic PNG frames from Gazebo/RViz screens for agentic inspection.
"""

import argparse
import os
import signal
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(
        description="Record screen and take snapshot frames for AI verification."
    )
    parser.add_argument(
        "--output-dir",
        default="/tmp/colony_verification_frames",
        help="Directory for snapshot frames",
    )
    parser.add_argument(
        "--video-path",
        default="/tmp/colony_verification_run.mp4",
        help="Path for output video",
    )
    parser.add_argument(
        "--duration",
        type=int,
        default=30,
        help="Recording duration in seconds (0 for indefinite)",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=3.0,
        help="Snapshot interval in seconds",
    )
    parser.add_argument("--fps", type=int, default=10, help="Video capture FPS")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    for fname in os.listdir(args.output_dir):
        if fname.endswith(".png"):
            try:
                os.remove(os.path.join(args.output_dir, fname))
            except Exception:
                pass

    print(f"🎥 [Recorder] Starting video recording ({args.fps} fps) to {args.video_path}")
    print(f"📸 [Recorder] Snapshots will be saved every {args.interval}s to {args.output_dir}")

    display = os.environ.get("DISPLAY", ":1")
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "x11grab",
        "-draw_mouse", "1",
        "-framerate", str(args.fps),
        "-video_size", "1920x1080",
        "-i", display,
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-pix_fmt", "yuv420p",
        args.video_path,
    ]

    proc = subprocess.Popen(
        ffmpeg_cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        preexec_fn=os.setsid,
    )

    start_time = time.time()
    frame_idx = 1

    try:
        while True:
            elapsed = time.time() - start_time
            if args.duration > 0 and elapsed >= args.duration:
                break
            time.sleep(args.interval)
            frame_file = os.path.join(
                args.output_dir, f"frame_{frame_idx:03d}_{int(elapsed)}s.png"
            )
            try:
                snap_cmd = [
                    "ffmpeg", "-y",
                    "-f", "x11grab",
                    "-video_size", "1920x1080",
                    "-i", display,
                    "-vframes", "1",
                    frame_file,
                ]
                subprocess.run(
                    snap_cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=3.0,
                )
                if os.path.exists(frame_file) and os.path.getsize(frame_file) > 1000:
                    print(f"📸 [Snapshot {frame_idx}] Saved: {frame_file} (t={elapsed:.1f}s)")
                    frame_idx += 1
            except Exception as e:
                print(f"⚠️ Snapshot warning: {e}")
    except KeyboardInterrupt:
        pass
    finally:
        print("🛑 [Recorder] Stopping video recorder...")
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGINT)
            proc.wait(timeout=4)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
        print(
            f"✅ [Recorder] Done. Saved video: {args.video_path}, "
            f"Total snapshots: {frame_idx - 1}"
        )


if __name__ == "__main__":
    main()
