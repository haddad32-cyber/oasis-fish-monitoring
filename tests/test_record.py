import csv
import datetime
import hashlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import monitor  # noqa: E402
import record  # noqa: E402


def write_video(path, speed, frames=20, fps=15):
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 180))
    for i in range(frames):
        frame = np.zeros((180, 320, 3), np.uint8)
        x = (i * speed) % 280
        cv2.rectangle(frame, (x, 20), (x + 30, 70), (255, 255, 255), -1)
        out.write(frame)
    out.release()


class RecordTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_sha256_matches_hashlib(self):
        path = self.out / "a.mp4"
        write_video(path, 4)
        self.assertEqual(monitor.sha256_of(path), hashlib.sha256(path.read_bytes()).hexdigest())

    def test_loop_records_and_logs_each_clip(self):
        speeds = iter([10, 1])

        def fake(path, args):
            self.assertEqual((args.seconds, args.fps), (5, 15))
            write_video(path, next(speeds))

        code = record.main(["--site", "tank1", "--seconds", "5", "--every", "5", "--count", "2",
                            "--out", str(self.out)], recorder=fake, sleep=lambda s: None)
        self.assertEqual(code, 0)
        with open(self.out / "tank1" / "features.csv", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 2)
        self.assertEqual(list(rows[0]), record.FIELDS)
        self.assertTrue(rows[0]["file"].endswith(".mp4"))
        self.assertTrue((self.out / rows[0]["file"]).exists())
        self.assertGreater(float(rows[0]["moving_fraction"]), float(rows[1]["moving_fraction"]))

    def test_pi_camera_command_writes_mp4(self):
        args = mock.Mock(seconds=30, fps=15, width=1280, height=720)
        with mock.patch("subprocess.run") as run:
            record.record_pi(Path("clip.mp4"), args)
        command = run.call_args.args[0]
        self.assertEqual(command[0], "rpicam-vid")
        self.assertIn("libav", command)
        self.assertEqual(command[command.index("-t") + 1], "30000")

    def test_missing_usb_camera_is_reported_and_loop_continues(self):
        with mock.patch("sys.stderr"):
            code = record.main(["--site", "t", "--camera", "usb", "--usb-index", "99", "--seconds", "1",
                                "--every", "1", "--count", "1", "--out", str(self.out)], sleep=lambda s: None)
        self.assertEqual(code, 0)
        self.assertFalse((self.out / "t" / "features.csv").exists())

    def test_stops_when_disk_is_full(self):
        with mock.patch("shutil.disk_usage", return_value=mock.Mock(free=0)), mock.patch("sys.stderr"):
            code = record.main(["--site", "t", "--out", str(self.out)], recorder=None, sleep=lambda s: None)
        self.assertEqual(code, 1)

    def test_evaluate_reads_logged_features(self):
        args = mock.Mock(out=self.out, site="tank1")
        for day in (1, 2):
            for label, speed in (("feeding", 11 + day), ("calm", day)):
                when = datetime.datetime(2030, 1, day, 12, 0, 0 if label == "feeding" else 30,
                                         tzinfo=datetime.timezone.utc)
                record.take_one(args, lambda p, a, s=speed: write_video(p, s), now=when)
        csv_path = self.out / "tank1" / "features.csv"
        rows = list(csv.DictReader(csv_path.read_text().splitlines()))
        for row in rows:
            row["label"] = "feeding" if float(row["moving_fraction"]) > 0.01 else "calm"
        self.assertEqual(sorted(r["label"] for r in rows), ["calm", "calm", "feeding", "feeding"])
        with open(csv_path, "w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=record.FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        predictions = self.out / "predictions.csv"
        result = subprocess.run([sys.executable, str(ROOT / "evaluate.py"), str(csv_path),
                                 "--predictions", str(predictions)],
                                capture_output=True, text=True, check=True)
        self.assertIn("False alerts per monitored hour", result.stdout)
        lines = list(csv.reader(predictions.read_text().splitlines()))[1:]
        self.assertEqual(len(lines), 4)
        self.assertTrue(all(observed == predicted for _, _, observed, predicted in lines))


if __name__ == "__main__":
    unittest.main()
