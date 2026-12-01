import csv

import numpy as np
import pytest

import evaluate

HEADER = ["sha256", "group", "label", "moving_fraction", "upper_half_activity",
          "frame_rate", "duration_s"]


def write_csv(path, rows, header=HEADER):
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
    return str(path)


def separable_rows(frame_rate=15):
    rows = []
    for g in range(3):
        rows.append([f"f{g}", f"tank{g}", "feeding", 0.30 + g / 100, 0.40, frame_rate, 30])
        rows.append([f"s{g}", f"tank{g}", "swimming", 0.05 + g / 100, 0.02, frame_rate, 30])
    return rows


def test_metrics_counts_recall_and_false_alerts():
    observed = ["a", "a", "a", "b", "b"]
    predicted = ["a", "b", "a", "a", "b"]
    result = evaluate.metrics(observed, predicted, np.full(5, 720.0))  # 1 hour total
    assert result["classes"] == ["a", "b"]
    assert result["counts"] == {"a": 3, "b": 2}
    assert result["confusion"].tolist() == [[2, 1], [1, 1]]
    assert result["recall"] == {"a": pytest.approx(2 / 3), "b": pytest.approx(0.5)}
    assert result["false_alerts"] == {"a": 1, "b": 1}
    assert result["monitored_hours"] == pytest.approx(1.0)
    assert result["false_alerts_per_hour"] == {"a": pytest.approx(1.0), "b": pytest.approx(1.0)}


def test_metrics_without_durations():
    result = evaluate.metrics(["a", "b"], ["a", "a"])
    assert result["false_alerts_per_hour"] is None
    assert result["false_alerts"] == {"a": 1, "b": 0}


def test_end_to_end_report(tmp_path, capsys):
    path = write_csv(tmp_path / "clips.csv", separable_rows())
    predictions = tmp_path / "pred.csv"
    evaluate.main([path, "--predictions", str(predictions)])
    report = capsys.readouterr().out
    assert "Confusion matrix" in report
    assert "feeding: 1.000 (3/3)" in report
    assert "False alerts per monitored hour (0.050 h monitored)" in report
    with open(predictions, newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 6
    assert all(row["observed"] == row["predicted"] for row in rows)


def test_frame_rate_is_not_a_feature(tmp_path):
    rows = evaluate.load_rows([write_csv(tmp_path / "a.csv", separable_rows())])
    features, x, *_ = evaluate.prepare(rows)
    assert features == ["moving_fraction", "upper_half_activity"]
    assert x.shape == (6, 2)


def test_old_csv_without_duration_still_works(tmp_path, capsys):
    header = HEADER[:5]
    rows = [r[:5] for r in separable_rows()]
    evaluate.main([write_csv(tmp_path / "old.csv", rows, header)])
    assert "n/a (CSV has no duration_s column" in capsys.readouterr().out


def test_mixed_frame_rates_rejected(tmp_path):
    rows = separable_rows(15)
    rows[0][5] = 30
    with pytest.raises(SystemExit, match="different frame_rate values"):
        evaluate.main([write_csv(tmp_path / "a.csv", rows)])


def test_chicken_csv_gives_clear_error(tmp_path):
    fish = write_csv(tmp_path / "fish.csv", separable_rows())
    chicken = write_csv(tmp_path / "chicken.csv", [["c1", "barn1", "pecking", 0.1, 900, 0, 44100, 30]],
                        ["sha256", "group", "label", "rms", "crossings_per_second",
                         "clipped_fraction", "sample_rate", "duration_s"])
    with pytest.raises(SystemExit, match="not a fish video feature CSV"):
        evaluate.main([fish, chicken])
    with pytest.raises(SystemExit, match="not a fish video feature CSV"):
        evaluate.main([chicken])


def test_missing_label_column(tmp_path):
    path = write_csv(tmp_path / "a.csv", [["x", "g"]], ["sha256", "group"])
    with pytest.raises(SystemExit, match="missing column"):
        evaluate.main([path])


def test_duplicate_recording(tmp_path):
    rows = separable_rows()
    a = write_csv(tmp_path / "a.csv", rows)
    b = write_csv(tmp_path / "b.csv", rows[:1])
    with pytest.raises(SystemExit, match="appears in both"):
        evaluate.main([a, b])


def test_non_numeric_feature(tmp_path):
    rows = separable_rows()
    rows[2][3] = "oops"
    with pytest.raises(SystemExit, match="line 4: moving_fraction is not a number"):
        evaluate.main([write_csv(tmp_path / "a.csv", rows)])


def test_needs_two_groups_per_label(tmp_path):
    rows = [r for r in separable_rows() if not (r[2] == "swimming" and r[1] != "tank0")]
    with pytest.raises(SystemExit, match="two independent groups"):
        evaluate.main([write_csv(tmp_path / "a.csv", rows)])


def test_unlabeled_rows_skipped(tmp_path, capsys):
    rows = separable_rows() + [["u1", "tank9", "", 0.2, 0.2, 15, 30]]
    evaluate.main([write_csv(tmp_path / "a.csv", rows)])
    assert "Clips: 6 in 3 held-out groups" in capsys.readouterr().out
