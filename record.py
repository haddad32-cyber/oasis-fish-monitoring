"""Record a fixed-length video clip on a schedule and append its features to a CSV.

Two camera options:
  --camera pi   Raspberry Pi camera module through rpicam-vid (Raspberry Pi only).
  --camera usb  Any USB webcam through OpenCV (Raspberry Pi, NVIDIA Jetson or a PC).

Clips are saved as .mp4. Fill in the `label` column later for clips you
actually observed; unlabeled rows are ignored by evaluate.py.
"""
import argparse
import csv
import datetime
import shutil
import subprocess
import sys
import time
from pathlib import Path

from monitor import measure, sha256_of

FIELDS = ["sha256", "group", "label", "utc_start", "file", "moving_fraction", "upper_half_activity",
          "frame_rate", "duration_s"]


def record_pi(path, args):
    """Record with the Raspberry Pi camera stack, straight to MP4."""
    command = ["rpicam-vid", "-n", "-t", str(args.seconds * 1000), "--framerate", str(args.fps),
               "--width", str(args.width), "--height", str(args.height), "--codec", "libav", "-o", str(path)]
    subprocess.run(command, check=True)


def record_usb(path, args):
    """Record from a USB webcam with OpenCV."""
    import cv2
    camera = cv2.VideoCapture(args.usb_index)
    try:
        if not camera.isOpened():
            raise OSError(f"Cannot open USB camera {args.usb_index}; check it with `ls /dev/video*`")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        camera.set(cv2.CAP_PROP_FPS, args.fps)
        writer = None
        frames = 0
        end = time.monotonic() + args.seconds
        try:
            while time.monotonic() < end:
                ok, frame = camera.read()
                if not ok:
                    raise OSError("USB camera stopped sending frames")
                if writer is None:
                    height, width = frame.shape[:2]
                    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (width, height))
                writer.write(frame)
                frames += 1
        finally:
            if writer is not None:
                writer.release()
        if frames < 2:
            raise OSError("USB camera returned fewer than two frames")
    finally:
        camera.release()


RECORDERS = {"pi": record_pi, "usb": record_usb}


def append_row(csv_path, row):
    new = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        if new:
            writer.writeheader()
        writer.writerow(row)


def take_one(args, recorder, now=None):
    """Record, measure and log one clip. Returns the row written."""
    start = now or datetime.datetime.now(datetime.timezone.utc)
    day = start.strftime("%Y-%m-%d")
    folder = args.out / args.site / day
    folder.mkdir(parents=True, exist_ok=True)
    clip = folder / (start.strftime("%Y%m%dT%H%M%SZ") + ".mp4")
    recorder(clip, args)
    row = dict(sha256=sha256_of(clip), group=f"{args.site}-{day}", label="",
               utc_start=start.strftime("%Y-%m-%dT%H:%M:%SZ"), file=str(clip.relative_to(args.out)),
               **measure(clip))
    append_row(args.out / args.site / "features.csv", row)
    return row


def main(argv=None, recorder=None, sleep=time.sleep):
    parser = argparse.ArgumentParser(description="Record clips on a schedule and log their features")
    parser.add_argument("--site", required=True, help="Farm and tank ID, e.g. farm1-tank3")
    parser.add_argument("--camera", choices=sorted(RECORDERS), default="pi", help="pi (Pi camera) or usb (webcam)")
    parser.add_argument("--usb-index", type=int, default=0, help="USB camera number (0 = /dev/video0)")
    parser.add_argument("--seconds", type=int, default=30, help="Clip length (keep it fixed)")
    parser.add_argument("--every", type=int, default=600, help="Seconds between clip starts")
    parser.add_argument("--fps", type=int, default=15, help="Frames per second (keep it fixed)")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--count", type=int, default=0, help="Stop after this many clips (0 = run forever)")
    parser.add_argument("--out", type=Path, default=Path("recordings"), help="Folder for clips and features.csv")
    parser.add_argument("--min-free-gb", type=float, default=2.0, help="Stop when free disk space drops below this")
    args = parser.parse_args(argv)
    if args.seconds <= 0 or args.every < args.seconds:
        parser.error("--every must be at least --seconds, and --seconds must be positive")
    recorder = recorder or RECORDERS[args.camera]
    args.out.mkdir(parents=True, exist_ok=True)
    taken = 0
    while args.count == 0 or taken < args.count:
        started = time.monotonic()
        if shutil.disk_usage(args.out).free < args.min_free_gb * 1e9:
            print("Disk almost full; stopping. Copy recordings off the device to continue.", file=sys.stderr)
            return 1
        try:
            row = take_one(args, recorder)
            print(f"{row['utc_start']} {row['file']} moving={row['moving_fraction']:.4f}", flush=True)
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            print(f"Recording failed: {error}", file=sys.stderr, flush=True)
        taken += 1
        if args.count == 0 or taken < args.count:
            sleep(max(0.0, args.every - (time.monotonic() - started)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
