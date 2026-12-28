[한국어](README.md) | [English](README.en.md) | [简体中文](README.zh.md)

# Calibration Trainer OSS

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A **local-first calibration trainer** that runs directly in the browser with no separate server or build tools, together with a **zero-dependency Python 3 analysis CLI (`calibration_metrics.py`)** that quantitatively validates and recalibrates exported prediction logs (JSON/CSV).

A zero-build, local-first web trainer for epistemic calibration paired with a zero-dependency Python 3 analysis CLI (`calibration_metrics.py`) implementing Murphy (1973) Brier score decomposition, ECE/MCE, log loss, and post-hoc temperature scaling.

See [the Rust CLI build and usage guide](rust/README.md) for an alternative that reads the same journal backups and CSV files.

---

## Features

- **Korean-language web trainer:** record resolution criteria and counterevidence, update probabilities before the deadline, and review final and time-weighted Brier scores plus a ten-bin calibration table. Data stays in IndexedDB. JSON supports restoration and CLI analysis; the web CSV is for spreadsheets.
- **Python CLI:** reports raw Brier, Brier after replacing forecasts with their bin means, the difference, Murphy terms, ECE/MCE, and log loss. The three Murphy terms reconstruct the binned score, not necessarily the raw score. Temperature scaling is evaluated in-sample unless you separately evaluate on held-out data.
- The web interface comes from [Cognitive Resource Project 09](https://github.com/ohhyeongeun/cognitive-resource-project/tree/76afc653993ea768af4db1376dc9f4c258e5aa5d/09-calibration); see [its original MIT notice](LICENSE.web).

## Quick Start

### 1. Run the web app
```bash
python3 -m http.server 8000
# http://localhost:8000
```

### 2. Python calibration analysis CLI
```bash
# Run calibration metrics + temperature scaling on synthetic data
python3 calibration_metrics.py --demo --recalibrate

# Analyze a JSON log exported from the web app (JSON output)
python3 calibration_metrics.py --input predictions.json --bins 5 --json
```

### 3. Run the tests
```bash
python3 -m pytest -q
```

## License

[MIT License](LICENSE) © 2026 ohhyeongeun
