# calibration-metrics (Rust CLI)

High-performance Rust port of [`calibration_metrics.py`](../calibration_metrics.py) with full numerical and CLI parity.

## Features

- **Brier Score & Murphy (1973) Decomposition**: `Brier = Reliability - Resolution + Uncertainty`
- **ECE / MCE**: Expected and Maximum Calibration Error across configurable equal-width bins
- **Binary Log Loss** and **Temperature Scaling** recalibration via golden-section search on `logit(p) / T`
- **JSON & CSV input** (including UTF-8 BOM and `0–100` percentage normalization) plus built-in `--demo` dataset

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
