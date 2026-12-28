# calibration-metrics (Rust CLI)

High-performance Rust port of [`calibration_metrics.py`](../calibration_metrics.py) with shared input formats and calibration metrics.

## Features

- **Raw and binned Brier scores**: the Murphy decomposition reconstructs the binned Brier score, not necessarily the raw score
- **ECE / MCE**: Expected and Maximum Calibration Error across configurable equal-width bins
- **Binary Log Loss** and **Temperature Scaling** recalibration via golden-section search on `logit(p) / T`
- **Web journal JSON backups (v1), legacy JSON and CSV** (including CSV UTF-8 BOM, missing optional trailing fields, and legacy percentage normalization). Unresolved/void journal entries are excluded; invalid outcome labels are rejected.

## Build & Test

```sh
cd rust
cargo test
cargo build --release
```

## Usage

```sh
# Built-in synthetic forecast dataset with temperature scaling
./target/release/calibration-metrics --demo --recalibrate

# Analyze JSON or CSV prediction log and emit JSON
./target/release/calibration-metrics --input predictions.json --bins 5 --recalibrate --json
```
