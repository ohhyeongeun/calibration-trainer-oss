//! Epistemic calibration metrics & post-hoc recalibration library.
//!
//! Implements:
//! - Brier Score and Murphy (1973) decomposition:
//!   `Brier = Reliability - Resolution + Uncertainty`
//! - Expected Calibration Error (ECE) and Maximum Calibration Error (MCE)
//! - Binary Log Loss (Cross-Entropy)
//! - Temperature Scaling recalibration via golden-section search on `logit(p) / T`

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CalibrationError(pub String);

impl fmt::Display for CalibrationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for CalibrationError {}

impl From<std::io::Error> for CalibrationError {
    fn from(err: std::io::Error) -> Self {
        CalibrationError(err.to_string())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BinStat {
    pub bin_index: usize,
    pub lower: f64,
    pub upper: f64,
    pub count: usize,
    pub mean_pred: f64,
    pub empirical_rate: f64,
    pub abs_gap: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CalibrationReport {
    pub n: usize,
    pub mean_prediction: f64,
    pub base_rate: f64,
    pub overconfidence_bias: f64,
    pub brier_score: f64,
    pub binned_brier_score: f64,
    pub binning_residual: f64,
    pub reliability: f64,
    pub resolution: f64,
    pub uncertainty: f64,
    pub ece: f64,
    pub mce: f64,
    pub log_loss: f64,
    pub bins: Vec<BinStat>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RecalibrationInfo {
    pub temperature: f64,
    pub brier_after: f64,
    pub ece_after: f64,
    pub log_loss_after: f64,
}

pub fn validate_pairs(pairs: &[(f64, u8)]) -> Result<(), CalibrationError> {
    if pairs.is_empty() {
        return Err(CalibrationError(
            "At least one (probability, outcome) pair is required.".to_string(),
        ));
    }
    for &(p, y) in pairs {
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err(CalibrationError(format!(
                "Probability out of [0, 1]: {p}"
            )));
        }
        if y != 0 && y != 1 {
            return Err(CalibrationError(format!("Outcome must be 0 or 1: {y}")));
        }
    }
    Ok(())
}

pub fn brier_score(pairs: &[(f64, u8)]) -> Result<f64, CalibrationError> {
    validate_pairs(pairs)?;
    let sum: f64 = pairs.iter().map(|&(p, y)| (p - f64::from(y)).powi(2)).sum();
    Ok(sum / (pairs.len() as f64))
}

pub fn log_loss(pairs: &[(f64, u8)], eps: f64) -> Result<f64, CalibrationError> {
    validate_pairs(pairs)?;
    let mut total = 0.0;
    for &(p, y) in pairs {
        let pc = p.clamp(eps, 1.0 - eps);
        let yf = f64::from(y);
        total += -(yf * pc.ln() + (1.0 - yf) * (1.0 - pc).ln());
    }
    Ok(total / (pairs.len() as f64))
}

pub fn compute_bins(pairs: &[(f64, u8)], n_bins: usize) -> Result<Vec<BinStat>, CalibrationError> {
    if n_bins < 1 {
        return Err(CalibrationError("n_bins must be >= 1".to_string()));
    }
    validate_pairs(pairs)?;

    let mut buckets: Vec<Vec<(f64, u8)>> = vec![Vec::new(); n_bins];
    for &(p, y) in pairs {
        let idx = ((p * (n_bins as f64)) as usize).min(n_bins - 1);
        buckets[idx].push((p, y));
    }

    let mut stats = Vec::with_capacity(n_bins);
    for (i, bucket) in buckets.into_iter().enumerate() {
        let lo = (i as f64) / (n_bins as f64);
        let hi = ((i + 1) as f64) / (n_bins as f64);
        if bucket.is_empty() {
            stats.push(BinStat {
                bin_index: i,
                lower: lo,
                upper: hi,
                count: 0,
                mean_pred: 0.0,
                empirical_rate: 0.0,
                abs_gap: 0.0,
            });
            continue;
        }
        let len = bucket.len() as f64;
        let mp = bucket.iter().map(|&(p, _)| p).sum::<f64>() / len;
        let er = bucket.iter().map(|&(_, y)| f64::from(y)).sum::<f64>() / len;
        stats.push(BinStat {
            bin_index: i,
            lower: lo,
            upper: hi,
            count: bucket.len(),
            mean_pred: mp,
            empirical_rate: er,
            abs_gap: (mp - er).abs(),
        });
    }
    Ok(stats)
}

pub fn evaluate_calibration(
    pairs: &[(f64, u8)],
    n_bins: usize,
) -> Result<CalibrationReport, CalibrationError> {
    validate_pairs(pairs)?;
    let n = pairs.len();
    let nf = n as f64;
    let mean_p = pairs.iter().map(|&(p, _)| p).sum::<f64>() / nf;
    let base_rate = pairs.iter().map(|&(_, y)| f64::from(y)).sum::<f64>() / nf;
    let bs = brier_score(pairs)?;
    let ll = log_loss(pairs, 1e-12)?;
    let bins = compute_bins(pairs, n_bins)?;

    let mut reliability = 0.0;
    let mut resolution = 0.0;
    let mut ece = 0.0;
    let mut mce = 0.0_f64;

    for b in &bins {
        if b.count > 0 {
            let weight = (b.count as f64) / nf;
            reliability += weight * (b.mean_pred - b.empirical_rate).powi(2);
            resolution += weight * (b.empirical_rate - base_rate).powi(2);
            ece += weight * b.abs_gap;
            if b.abs_gap > mce {
                mce = b.abs_gap;
            }
        }
    }
    let uncertainty = base_rate * (1.0 - base_rate);
    let binned_brier = bins.iter().map(|b| {
        let o = b.empirical_rate;
        let p = b.mean_pred;
        b.count as f64 / nf * (o * (1.0-p).powi(2) + (1.0-o) * p.powi(2))
    }).sum::<f64>();

    Ok(CalibrationReport {
        n,
        mean_prediction: mean_p,
        base_rate,
        overconfidence_bias: mean_p - base_rate,
        brier_score: bs,
        binned_brier_score: binned_brier,
        binning_residual: bs - binned_brier,
        reliability,
        resolution,
        uncertainty,
        ece,
        mce,
        log_loss: ll,
        bins,
    })
}

fn logit(p: f64, eps: f64) -> f64 {
    let pc = p.clamp(eps, 1.0 - eps);
    (pc / (1.0 - pc)).ln()
}

fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        let ez = (-z).exp();
        1.0 / (1.0 + ez)
    } else {
        let ez = z.exp();
        ez / (1.0 + ez)
    }
}

pub fn apply_temperature_scaling(
    pairs: &[(f64, u8)],
    temperature: f64,
) -> Result<Vec<(f64, u8)>, CalibrationError> {
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(CalibrationError("Temperature must be positive.".to_string()));
    }
    validate_pairs(pairs)?;
    Ok(pairs
        .iter()
        .map(|&(p, y)| (sigmoid(logit(p, 1e-6) / temperature), y))
        .collect())
}

pub fn fit_temperature(
    pairs: &[(f64, u8)],
    t_min: f64,
    t_max: f64,
    iters: usize,
) -> Result<f64, CalibrationError> {
    validate_pairs(pairs)?;
    let phi = (5.0_f64.sqrt() - 1.0) / 2.0;
    let (mut a, mut b) = (t_min, t_max);
    let mut c = b - phi * (b - a);
    let mut d = a + phi * (b - a);
    let mut fc = log_loss(&apply_temperature_scaling(pairs, c)?, 1e-12)?;
    let mut fd = log_loss(&apply_temperature_scaling(pairs, d)?, 1e-12)?;

    for _ in 0..iters {
        if fc < fd {
            b = d;
            d = c;
            fd = fc;
            c = b - phi * (b - a);
            fc = log_loss(&apply_temperature_scaling(pairs, c)?, 1e-12)?;
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + phi * (b - a);
            fd = log_loss(&apply_temperature_scaling(pairs, d)?, 1e-12)?;
        }
    }
    Ok((a + b) / 2.0)
}

fn parse_json_prob(val: &Value) -> Result<f64, CalibrationError> {
    match val {
        Value::Number(n) => n
            .as_f64()
            .ok_or_else(|| CalibrationError(format!("Invalid probability: {val}"))),
        Value::String(s) => s
            .trim()
            .parse::<f64>()
            .map_err(|_| CalibrationError(format!("Invalid probability: {s}"))),
        _ => Err(CalibrationError(format!("Invalid probability: {val}"))),
    }
}

fn parse_label(label: &str) -> Option<u8> {
    match label.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" => Some(1),
        "0" | "false" | "no" => Some(0),
        _ => None,
    }
}

fn invalid_outcome(row: usize) -> CalibrationError {
    CalibrationError(format!("Invalid outcome at row {row}: expected 0/1, true/false or yes/no"))
}

fn parse_json_outcome(val: &Value, row: usize) -> Result<u8, CalibrationError> {
    match val {
        Value::Bool(b) => Some(u8::from(*b)),
        Value::Number(n) => match n.as_f64() {
            Some(0.0) => Some(0),
            Some(1.0) => Some(1),
            _ => None,
        },
        Value::String(s) => parse_label(s),
        _ => None,
    }.ok_or_else(|| invalid_outcome(row))
}

fn load_journal(raw: &Value, rows: &Value) -> Result<Vec<(f64, u8)>, CalibrationError> {
    let rows = rows.as_array()
        .filter(|_| raw.get("version").and_then(Value::as_f64) == Some(1.0))
        .ok_or_else(|| CalibrationError("Unsupported journal backup format".into()))?;
    let mut pairs = Vec::with_capacity(rows.len());
    for (i, row) in rows.iter().enumerate() {
        let i = i + 1;
        let decision = row.get("decision")
            .ok_or_else(|| CalibrationError(format!("Invalid journal row {i}")))?;
        if decision.is_null() {
            continue;
        }
        let result = decision.get("result")
            .ok_or_else(|| CalibrationError(format!("Invalid journal decision at row {i}")))?;
        if result.as_str() == Some("void") {
            continue;
        }
        let final_update = row.get("updates").and_then(Value::as_array)
            .and_then(|updates| updates.last()).and_then(Value::as_object)
            .ok_or_else(|| CalibrationError(format!("Missing final prediction at row {i}")))?;
        let percent = final_update.get("p").and_then(Value::as_u64).filter(|p| *p <= 100)
            .ok_or_else(|| CalibrationError(format!("Invalid journal probability at row {i}")))?;
        let outcome = result.as_u64().filter(|y| *y <= 1)
            .ok_or_else(|| CalibrationError(format!("Invalid journal outcome at row {i}")))?;
        pairs.push((percent as f64 / 100.0, outcome as u8));
    }
    validate_pairs(&pairs)?;
    Ok(pairs)
}

pub fn load_pairs(path: &Path) -> Result<Vec<(f64, u8)>, CalibrationError> {
    let suffix = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| format!(".{}", s.to_ascii_lowercase()))
        .unwrap_or_default();

    if suffix == ".json" {
        let text = fs::read_to_string(path)?;
        let raw: Value = serde_json::from_str(&text)
            .map_err(|e| CalibrationError(format!("JSON parse error: {e}")))?;

        if let Some(rows) = raw.get("rows") {
            return load_journal(&raw, rows);
        }

        let items = match &raw {
            Value::Array(arr) => arr.as_slice(),
            Value::Object(map) => map
                .get("predictions")
                .or_else(|| map.get("records"))
                .and_then(Value::as_array)
                .map(Vec::as_slice)
                .unwrap_or(&[]),
            _ => &[],
        };

        let mut pairs = Vec::with_capacity(items.len());
        for (index, item) in items.iter().enumerate() {
            let row = index + 1;
            let obj = item.as_object().ok_or_else(|| CalibrationError(format!("Invalid prediction at row {row}")))?;
            let Some(outcome) = obj.get("outcome").filter(|v| !v.is_null()) else {
                continue;
            };
            let Some(prob) = obj
                .get("probability")
                .or_else(|| obj.get("prob"))
                .or_else(|| obj.get("confidence"))
                .filter(|v| !v.is_null())
            else {
                continue;
            };

            let mut p = parse_json_prob(prob)?;
            if p > 1.0 {
                p /= 100.0;
            }
            let y = parse_json_outcome(outcome, row)?;
            pairs.push((p, y));
        }
        validate_pairs(&pairs)?;
        return Ok(pairs);
    }

    if suffix == ".csv" {
        let content = fs::read_to_string(path)?;
        let trimmed = content.strip_prefix('\u{feff}').unwrap_or(&content);
        let mut rdr = csv::ReaderBuilder::new().flexible(true).from_reader(trimmed.as_bytes());
        let headers = rdr
            .headers()
            .map_err(|e| CalibrationError(format!("CSV header error: {e}")))?
            .clone();

        let header_idx: HashMap<&str, usize> = headers
            .iter()
            .enumerate()
            .map(|(i, h)| (h, i))
            .collect();

        let mut pairs = Vec::new();
        for (index, record) in rdr.records().enumerate() {
            let rec = record.map_err(|e| CalibrationError(format!("CSV row error: {e}")))?;
            let get_non_empty = |keys: &[&str]| -> Option<&str> {
                for key in keys {
                    if let Some(&idx) = header_idx.get(key) {
                        if let Some(val) = rec.get(idx) {
                            if !val.is_empty() {
                                return Some(val);
                            }
                        }
                    }
                }
                None
            };

            let Some(prob_raw) = get_non_empty(&["probability", "prob", "confidence"]) else {
                continue;
            };
            let get = |key: &str| header_idx.get(key).and_then(|&idx| rec.get(idx));
            let Some(out_raw) = get("outcome").or_else(|| get("y")) else {
                continue;
            };
            if out_raw.trim().is_empty() {
                continue;
            }

            let mut p: f64 = prob_raw
                .trim()
                .parse()
                .map_err(|_| CalibrationError(format!("Invalid probability: {prob_raw}")))?;
            if p > 1.0 {
                p /= 100.0;
            }
            let y = parse_label(out_raw).ok_or_else(|| invalid_outcome(index + 2))?;
            pairs.push((p, y));
        }
        validate_pairs(&pairs)?;
        return Ok(pairs);
    }

    Err(CalibrationError(format!(
        "Unsupported file format: {suffix} (expected .json or .csv)"
    )))
}

pub fn demo_pairs() -> Vec<(f64, u8)> {
    vec![
        (0.95, 1),
        (0.92, 0),
        (0.90, 1),
        (0.88, 1),
        (0.85, 0),
        (0.82, 1),
        (0.78, 0),
        (0.75, 1),
        (0.72, 0),
        (0.70, 1),
        (0.65, 1),
        (0.60, 0),
        (0.55, 1),
        (0.50, 0),
        (0.45, 0),
        (0.40, 1),
        (0.35, 0),
        (0.30, 0),
        (0.20, 0),
        (0.10, 0),
    ]
}

pub fn round_digits(val: f64, digits: i32) -> f64 {
    let factor = 10_f64.powi(digits);
    (val * factor).round() / factor
}
