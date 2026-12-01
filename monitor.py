import argparse
import hashlib
from pathlib import Path
import numpy as np


def frames(path):
    if path.suffix == ".npy":
        yield from np.load(path, mmap_mode="r", allow_pickle=False)
        return
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield cv2.cvtColor(cv2.resize(frame, (320, 180)), cv2.COLOR_BGR2GRAY)
    finally:
        cap.release()


def measure(path):
    previous = None
    activity = []
    upper = []
    for frame in frames(path):
        current = np.asarray(frame, dtype=np.int16)
        if current.ndim != 2 or min(current.shape) < 2:
            raise ValueError("Expected grayscale video frames")
        if previous is not None:
            moving = np.abs(current - previous) > 15
            activity.append(moving.mean())
            upper.append(moving[:current.shape[0] // 2].mean())
        previous = current
    if not activity:
        raise ValueError("Need at least two decoded frames")
    return {"moving_fraction": float(np.mean(activity)), "upper_half_activity": float(np.mean(upper))}

def sha256_of(path):
    """SHA-256 of a file, read in chunks (works on Python 3.10, e.g. Jetson JetPack 6)."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


if __name__ == "__main__":
    import csv
    import sys
    parser = argparse.ArgumentParser(description="Extract one feature row per recording")
    parser.add_argument("recording", type=Path)
    parser.add_argument("--group", required=True, help="Farm, enclosure and recording session ID")
    parser.add_argument("--label", default="", help="Independently observed context")
    args = parser.parse_args()
    row = dict(sha256=sha256_of(args.recording), group=args.group, label=args.label, **measure(args.recording))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
    writer.writeheader()
    writer.writerow(row)
