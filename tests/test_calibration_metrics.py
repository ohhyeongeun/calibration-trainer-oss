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
