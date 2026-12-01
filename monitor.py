import argparse
import hashlib
import math
from pathlib import Path
import numpy as np

RAW_STREAMS = {".h264", ".264", ".h265", ".265", ".hevc"}


def open_video(path):
    """Open a video with OpenCV and return (capture, frame rate or None)."""
    import cv2
    if not path.is_file():
        raise ValueError(f"Recording not found: {path}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Could not open {path} as video. Check the file is not damaged "
                         "and that your OpenCV build can decode this format.")
    fps = cap.get(cv2.CAP_PROP_FPS)
    return cap, (fps if fps and math.isfinite(fps) and fps > 0 else None)


def video_frames(cap):
    import cv2
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield cv2.cvtColor(cv2.resize(frame, (320, 180)), cv2.COLOR_BGR2GRAY)
    finally:
        cap.release()


def measure(path, fps=None):
    """Return activity features plus the frame rate and duration of a clip.

    ``fps`` overrides the rate stored in the file. It is required for .npy
    frame stacks and for streams such as raw .h264 that carry no rate.
    Activity is measured between consecutive frames, so it depends on frame
    rate; compare only clips recorded at the same rate.
    """
    path = Path(path)
    if path.suffix == ".npy":
        if not path.is_file():
            raise ValueError(f"Recording not found: {path}")
        source = np.load(path, mmap_mode="r", allow_pickle=False)
        stored_fps = None
    else:
        cap, stored_fps = open_video(path)
        if path.suffix.lower() in RAW_STREAMS:
            # Raw elementary streams carry no timing; OpenCV reports a guess.
            stored_fps = None
        source = video_frames(cap)
    rate = fps if fps is not None else stored_fps
    if rate is None or not (math.isfinite(rate) and rate > 0):
        if path.suffix != ".npy":
            cap.release()
        if rate is None:
            raise ValueError(f"Frame rate of {path} is unknown; pass --fps with the acquisition rate")
        raise ValueError(f"Frame rate must be positive, got {rate}")
    previous = None
    activity = []
    upper = []
    count = 0
    for frame in source:
        current = np.asarray(frame, dtype=np.int16)
        if current.ndim != 2 or min(current.shape) < 2:
            raise ValueError("Expected grayscale video frames")
        count += 1
        if previous is not None:
            moving = np.abs(current - previous) > 15
            activity.append(moving.mean())
            upper.append(moving[:current.shape[0] // 2].mean())
        previous = current
    if count == 0:
        raise ValueError(f"Opened {path} but decoded no frames. Check the codec is supported "
                         "by your OpenCV build.")
    if not activity:
        raise ValueError(f"Need at least two decoded frames; {path} gave {count}")
    return {"moving_fraction": float(np.mean(activity)), "upper_half_activity": float(np.mean(upper)),
            "frame_rate": float(rate), "duration_s": count / float(rate)}


def sha256_of(path):
    """SHA-256 of a file, read in chunks (works on Python 3.10, e.g. Jetson JetPack 6)."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None):
    import csv
    import sys
    parser = argparse.ArgumentParser(description="Extract one feature row per recording")
    parser.add_argument("recording", type=Path)
    parser.add_argument("--group", required=True, help="Farm, enclosure and recording session ID")
    parser.add_argument("--label", default="", help="Independently observed context")
    parser.add_argument("--fps", type=float,
                        help="Acquisition frame rate; required for .npy and raw .h264 input")
    args = parser.parse_args(argv)
    try:
        features = measure(args.recording, fps=args.fps)
        digest = sha256_of(args.recording)
    except (ValueError, OSError) as error:
        raise SystemExit(f"error: {error}") from None
    row = dict(sha256=digest, group=args.group, label=args.label, **features)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
    writer.writeheader()
    writer.writerow(row)


if __name__ == "__main__":
    main()
