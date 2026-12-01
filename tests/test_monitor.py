import csv
import io
from contextlib import redirect_stdout

import numpy as np
import pytest

import monitor


def stack(n=10, moving=True):
    frames = np.zeros((n, 20, 30), dtype=np.uint8)
    if moving:
        frames[1::2, :10, :] = 200  # upper half flickers every other frame
    return frames


def test_npy_features_frame_rate_and_duration(tmp_path):
    path = tmp_path / "clip.npy"
    np.save(path, stack(10))
    result = monitor.measure(path, fps=5)
    assert result["frame_rate"] == 5
    assert result["duration_s"] == pytest.approx(2.0)
    assert result["upper_half_activity"] == pytest.approx(1.0)
    assert result["moving_fraction"] == pytest.approx(0.5)


def test_npy_requires_fps(tmp_path):
    path = tmp_path / "clip.npy"
    np.save(path, stack())
    with pytest.raises(ValueError, match="pass --fps"):
        monitor.measure(path)


def test_rejects_bad_fps(tmp_path):
    path = tmp_path / "clip.npy"
    np.save(path, stack())
    with pytest.raises(ValueError, match="must be positive"):
        monitor.measure(path, fps=0)


def test_single_frame(tmp_path):
    path = tmp_path / "clip.npy"
    np.save(path, stack(1))
    with pytest.raises(ValueError, match="at least two decoded frames"):
        monitor.measure(path, fps=15)


def test_missing_file(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        monitor.measure(tmp_path / "nope.mp4", fps=15)


def test_unopenable_video_gives_clear_error(tmp_path):
    pytest.importorskip("cv2")
    path = tmp_path / "broken.mp4"
    path.write_bytes(b"this is not a video")
    with pytest.raises(ValueError, match="Could not open|decoded no frames"):
        monitor.measure(path, fps=15)


def test_cli_unopenable_video_exits_with_message(tmp_path):
    pytest.importorskip("cv2")
    path = tmp_path / "broken.mp4"
    path.write_bytes(b"this is not a video")
    with pytest.raises(SystemExit, match="^error: "):
        monitor.main([str(path), "--group", "t1", "--fps", "15"])


def test_real_video_reads_stored_frame_rate(tmp_path):
    cv2 = pytest.importorskip("cv2")
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 12, (64, 48))
    if not writer.isOpened():
        pytest.skip("OpenCV build cannot write MJPG")
    for i in range(6):
        writer.write(np.full((48, 64, 3), 255 * (i % 2), dtype=np.uint8))
    writer.release()
    result = monitor.measure(path)
    assert result["frame_rate"] == pytest.approx(12)
    assert result["duration_s"] == pytest.approx(0.5)
    assert result["moving_fraction"] > 0.9


def test_raw_h264_requires_fps(tmp_path):
    cv2 = pytest.importorskip("cv2")
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 12, (64, 48))
    if not writer.isOpened():
        pytest.skip("OpenCV build cannot write MJPG")
    for i in range(3):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()
    raw = tmp_path / "clip.h264"
    raw.write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="pass --fps|Could not open"):
        monitor.measure(raw)


def test_cli_writes_row(tmp_path):
    path = tmp_path / "clip.npy"
    np.save(path, stack(4))
    out = io.StringIO()
    with redirect_stdout(out):
        monitor.main([str(path), "--group", "tank1-day1", "--label", "feeding", "--fps", "2"])
    row = next(csv.DictReader(io.StringIO(out.getvalue())))
    assert row["group"] == "tank1-day1"
    assert float(row["frame_rate"]) == 2
    assert float(row["duration_s"]) == 2
    assert len(row["sha256"]) == 64
