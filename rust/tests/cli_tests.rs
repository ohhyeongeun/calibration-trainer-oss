use calibration_metrics::{
    apply_temperature_scaling, demo_pairs, evaluate_calibration, fit_temperature, load_pairs,
};
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> std::io::Result<Self> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "cal_metrics_test_{}_{}",
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn assert_approx(actual: f64, expected: f64, tol: f64) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "expected {expected} ± {tol}, got {actual} (diff={diff})"
    );
}

#[test]
fn test_perfect_calibration_brier_and_ece_zero() {
    let pairs = [(1.0, 1), (0.0, 0), (1.0, 1), (0.0, 0)];
    let report = evaluate_calibration(&pairs, 5).unwrap();
    assert_approx(report.brier_score, 0.0, 1e-12);
    assert_approx(report.ece, 0.0, 1e-12);
    assert_approx(report.mce, 0.0, 1e-12);
    assert_approx(report.reliability, 0.0, 1e-12);
    assert_approx(report.resolution, report.uncertainty, 1e-12);
}

#[test]
fn test_murphy_decomposition_binned_identity() {
    let pairs = [
        (0.1, 0),
        (0.1, 0),
        (0.1, 1),
        (0.1, 0),
        (0.5, 1),
        (0.5, 0),
        (0.5, 1),
        (0.5, 0),
        (0.9, 1),
        (0.9, 1),
        (0.9, 0),
        (0.9, 1),
    ];
    let report = evaluate_calibration(&pairs, 5).unwrap();
    let reconstructed = report.reliability - report.resolution + report.uncertainty;
    assert_approx(report.brier_score, reconstructed, 1e-12);
}

#[test]
fn test_temperature_scaling_reduces_logloss_on_overconfident_forecasts() {
    let pairs = [
        (0.98, 1),
        (0.98, 0),
        (0.98, 1),
        (0.02, 0),
        (0.02, 1),
        (0.02, 0),
    ];
    let before = evaluate_calibration(&pairs, 5).unwrap();
    let t_opt = fit_temperature(&pairs, 0.2, 5.0, 40).unwrap();
    let scaled = apply_temperature_scaling(&pairs, t_opt).unwrap();
    let after = evaluate_calibration(&scaled, 5).unwrap();
    assert!(t_opt > 1.0);
    assert!(after.log_loss < before.log_loss);
}

#[test]
fn test_validation_rejects_bad_inputs() {
    assert!(evaluate_calibration(&[], 5).is_err());
    assert!(evaluate_calibration(&[(1.2, 1)], 5).is_err());
    assert!(evaluate_calibration(&[(0.5, 2)], 5).is_err());
    assert!(evaluate_calibration(&[(f64::NAN, 1)], 5).is_err());
    assert!(evaluate_calibration(&[(0.5, 1)], 0).is_err());
}

#[test]
fn test_load_pairs_json_percent_normalization() {
    let tmp = TempDir::new().unwrap();
    let sample = tmp.path().join("preds.json");
    let content = json!([
        {"confidence": 80, "outcome": true},
        {"confidence": 20, "outcome": false}
    ]);
    fs::write(&sample, content.to_string()).unwrap();
    let pairs = load_pairs(&sample).unwrap();
    assert_eq!(pairs, vec![(0.8, 1), (0.2, 0)]);
}

#[test]
fn test_load_pairs_csv_and_bom() {
    let tmp = TempDir::new().unwrap();
    let sample = tmp.path().join("preds.csv");
    fs::write(&sample, "\u{feff}probability,outcome\n90,yes\n0.25,false\n").unwrap();
    let pairs = load_pairs(&sample).unwrap();
    assert_eq!(pairs, vec![(0.9, 1), (0.25, 0)]);
}

#[test]
fn test_demo_numerical_parity() {
    let pairs = demo_pairs();
    let report = evaluate_calibration(&pairs, 5).unwrap();
    assert_eq!(report.n, 20);
    assert_approx(report.mean_prediction, 0.6184999999999999, 1e-12);
    assert_approx(report.base_rate, 0.45, 1e-12);
    assert_approx(report.overconfidence_bias, 0.16849999999999993, 1e-12);
    assert_approx(report.brier_score, 0.23337499999999997, 1e-12);
    assert_approx(report.reliability, 0.03918666666666668, 1e-12);
    assert_approx(report.resolution, 0.055833333333333325, 1e-12);
    assert_approx(report.uncertainty, 0.24750000000000003, 1e-12);
    assert_approx(report.ece, 0.17850000000000002, 1e-12);
    assert_approx(report.mce, 0.2833333333333333, 1e-12);
    assert_approx(report.log_loss, 0.6802692331610791, 1e-12);

    let t_opt = fit_temperature(&pairs, 0.2, 5.0, 40).unwrap();
    let after = evaluate_calibration(&apply_temperature_scaling(&pairs, t_opt).unwrap(), 5).unwrap();
    assert_approx(t_opt, 2.0222, 1e-4);
    assert_approx(after.brier_score, 0.222818, 1e-6);
    assert_approx(after.ece, 0.140116, 1e-6);
    assert_approx(after.log_loss, 0.637178, 1e-6);
}

#[test]
fn test_cli_demo_recalibrate_json() {
    let bin = env!("CARGO_BIN_EXE_calibration-metrics");
    let out = Command::new(bin)
        .args(["--demo", "--recalibrate", "--json"])
        .output()
        .unwrap();
    assert!(out.status.success());
    let data: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(data["n"], 20);
    assert!(data.get("recalibration").is_some());
    assert!(data["recalibration"]["temperature"].as_f64().unwrap() > 0.0);
}

#[test]
fn test_cli_no_args_exits_1() {
    let bin = env!("CARGO_BIN_EXE_calibration-metrics");
    let out = Command::new(bin).output().unwrap();
    assert_eq!(out.status.code(), Some(1));
}

#[test]
fn shortened_csv_records_and_blank_outcomes() {
    let tmp = TempDir::new().unwrap();
    let path = tmp.path().join("preds.csv");
    fs::write(&path, "probability,outcome,y,note\n0.8,1\n0.2,0,,checked\n0.7,,1,unresolved\n0.4\n").unwrap();
    assert_eq!(load_pairs(&path).unwrap(), vec![(0.8, 1), (0.2, 0)]);
}

#[test]
fn invalid_outcomes_fail_instead_of_counting_as_no() {
    let tmp = TempDir::new().unwrap();
    let csv = tmp.path().join("preds.csv");
    fs::write(&csv, "probability,outcome\n0.8,1\n0.4,pending\n").unwrap();
    assert!(load_pairs(&csv).unwrap_err().to_string().contains("row 3"));
    let json = tmp.path().join("preds.json");
    fs::write(&json, r#"[{"probability":0.4,"outcome":0.5}]"#).unwrap();
    assert!(load_pairs(&json).unwrap_err().to_string().contains("row 1"));
}

#[test]
fn journal_v1_uses_final_prediction_and_skips_unresolved_and_void() {
    let tmp = TempDir::new().unwrap();
    let path = tmp.path().join("journal.json");
    let backup = json!({"version":1,"rows":[
        {"decision":{"result":1},"updates":[{"p":40},{"p":80}]},
        {"decision":{"result":0},"updates":[{"p":20}]},
        {"decision":null},
        {"decision":{"result":"void"}}
    ]});
    fs::write(&path, backup.to_string()).unwrap();
    assert_eq!(load_pairs(&path).unwrap(), vec![(0.8, 1), (0.2, 0)]);
    fs::write(&path, r#"{"version":1,"rows":[{"decision":{"result":true},"updates":[{"p":50}]}]}"#).unwrap();
    assert!(load_pairs(&path).is_err());
}

#[test]
fn raw_and_binned_brier_are_reported_separately() {
    let report = evaluate_calibration(&[(0.21, 1), (0.39, 0)], 5).unwrap();
    assert!((report.binning_residual).abs() > 1e-3);
    assert_approx(
        report.binned_brier_score,
        report.reliability - report.resolution + report.uncertainty,
        1e-12,
    );
}
