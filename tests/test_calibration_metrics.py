import json
import subprocess
import sys
from pathlib import Path

import pytest

import calibration_metrics as cm


def test_perfect_calibration_brier_and_ece_zero() -> None:
    pairs = [(1.0, 1), (0.0, 0), (1.0, 1), (0.0, 0)]
    report = cm.evaluate_calibration(pairs, n_bins=5)
    assert report.brier_score == pytest.approx(0.0)
    assert report.ece == pytest.approx(0.0)
    assert report.mce == pytest.approx(0.0)
    assert report.reliability == pytest.approx(0.0)
    assert report.resolution == pytest.approx(report.uncertainty)


def test_murphy_decomposition_binned_identity() -> None:
    pairs = [
        (0.1, 0), (0.1, 0), (0.1, 1), (0.1, 0),
        (0.5, 1), (0.5, 0), (0.5, 1), (0.5, 0),
        (0.9, 1), (0.9, 1), (0.9, 0), (0.9, 1),
    ]
    report = cm.evaluate_calibration(pairs, n_bins=5)
    reconstructed = report.reliability - report.resolution + report.uncertainty
    assert report.brier_score == pytest.approx(reconstructed, abs=1e-12)


def test_temperature_scaling_reduces_logloss_on_overconfident_forecasts() -> None:
    pairs = [(0.98, 1), (0.98, 0), (0.98, 1), (0.02, 0), (0.02, 1), (0.02, 0)]
    before = cm.evaluate_calibration(pairs, n_bins=5)
    t_opt = cm.fit_temperature(pairs)
    after = cm.evaluate_calibration(cm.apply_temperature_scaling(pairs, t_opt), n_bins=5)
    assert t_opt > 1.0
    assert after.log_loss < before.log_loss


def test_validation_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError):
        cm.evaluate_calibration([])
    with pytest.raises(ValueError):
        cm.evaluate_calibration([(1.2, 1)])
    with pytest.raises(ValueError):
        cm.evaluate_calibration([(0.5, 2)])


def test_load_pairs_json_percent_normalization(tmp_path: Path) -> None:
    sample = tmp_path / "preds.json"
    sample.write_text(
        json.dumps([{"confidence": 80, "outcome": True}, {"confidence": 20, "outcome": False}]),
        encoding="utf-8",
    )
    pairs = cm.load_pairs(sample)
    assert pairs == [(0.8, 1), (0.2, 0)]


def test_cli_demo_recalibrate_json() -> None:
    proc = subprocess.run(
        [sys.executable, "calibration_metrics.py", "--demo", "--recalibrate", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    assert data["n"] == 20
    assert "recalibration" in data
    assert data["recalibration"]["temperature"] > 0


def test_binning_reports_raw_score_and_distinct_decomposition():
    report = cm.evaluate_calibration([(0.11, 1), (0.19, 0)], n_bins=5)
    assert report.brier_score == pytest.approx(0.4141)
    assert report.binned_brier_score == pytest.approx(0.3725)
    assert report.binning_residual == pytest.approx(0.0416)
    assert report.binned_brier_score == pytest.approx(
        report.reliability - report.resolution + report.uncertainty
    )


def test_fractional_outcome_is_not_truncated():
    with pytest.raises(ValueError, match="Outcome"):
        cm.evaluate_calibration([(0.5, 0.9)])


def test_web_backup_counts_one_latest_probability_per_resolved_question(tmp_path):
    path = tmp_path / "web.json"
    path.write_text(json.dumps({"version": 1, "rows": [
        {"decision": {"result": 1}, "updates": [{"p": 99}, {"p": 1}]},
        {"decision": {"result": 0}, "updates": [{"p": 100}]},
        {"decision": {"result": "void"}, "updates": [{"p": 55}]},
        {"decision": None, "updates": [{"p": 40}]},
    ]}), encoding="utf-8")
    assert cm.load_pairs(path) == [(0.01, 1), (1.0, 0)]
    proc = subprocess.run(
        [sys.executable, "calibration_metrics.py", "--input", str(path), "--json"],
        capture_output=True, text=True, check=True,
    )
    data = json.loads(proc.stdout)
    assert data["n"] == 2
    assert data["brier_score"] == pytest.approx(0.99005)


@pytest.mark.parametrize("percent,result", [(101, 1), ("10", 1), (80, "true"), (80, -1)])
def test_web_backup_rejects_malformed_resolved_record(tmp_path, percent, result):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"version": 1, "rows": [
        {"decision": {"result": result}, "updates": [{"p": percent}]},
    ]}), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid journal"):
        cm.load_pairs(path)


@pytest.mark.parametrize("outcome", ["pending", "typo", 0.9, -1])
def test_legacy_json_rejects_unknown_outcome(tmp_path, outcome):
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps([{"probability": 0.9, "outcome": outcome}]), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid outcome at row 1"):
        cm.load_pairs(path)


def test_legacy_json_resolved_and_null_outcomes(tmp_path):
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps({"predictions": [
        {"probability": 0.9, "outcome": " YES "},
        {"probability": 40, "outcome": False},
        {"probability": 0.2, "outcome": None},
    ]}), encoding="utf-8")
    assert cm.load_pairs(path) == [(0.9, 1), (0.4, 0)]


def test_legacy_csv_resolved_and_blank_outcomes(tmp_path):
    path = tmp_path / "legacy.csv"
    path.write_text("probability,outcome\n0.9,YES\n40,0\n0.2,\n", encoding="utf-8")
    assert cm.load_pairs(path) == [(0.9, 1), (0.4, 0)]


def test_legacy_csv_reports_invalid_outcome_line_to_cli(tmp_path):
    path = tmp_path / "legacy.csv"
    path.write_text("probability,outcome\n40,no\n0.9,pending\n", encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "calibration_metrics.py", "--input", str(path), "--json"],
        capture_output=True, text=True,
    )
    assert proc.returncode != 0
    assert "Invalid outcome at row 3" in proc.stderr
    assert not proc.stdout
