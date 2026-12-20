[한국어](README.md) | [English](README.en.md) | [简体中文](README.zh.md)

# Calibration Trainer OSS

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A **local-first calibration trainer** that runs directly in the browser with no separate server or build tools, together with a **zero-dependency Python 3 analysis CLI (`calibration_metrics.py`)** that quantitatively validates and recalibrates exported prediction logs (JSON/CSV).

A zero-build, local-first web trainer for epistemic calibration paired with a zero-dependency Python 3 analysis CLI (`calibration_metrics.py`) implementing Murphy (1973) Brier score decomposition, ECE/MCE, log loss, and post-hoc temperature scaling.

---

## Features

- **Web trainer (`index.html`)**
  - Record a prediction in 30 seconds (proposition, confidence `0%–100%`, category, scheduled resolution date, one-line rationale)
  - Automatic Brier score, overconfidence bias (`mean confidence - actual realization rate`), 5-bin SVG calibration curve (`y = x`)
  - One-line post-mortem, automatic `localStorage` saving, and JSON export/import
- **Quantitative calibration analysis CLI (`calibration_metrics.py`)**
  - **Brier Score & Murphy (1973) three-part decomposition**: $\text{Brier} = \text{Reliability} - \text{Resolution} + \text{Uncertainty}$
  - **ECE / MCE**: expected and maximum calibration error by bin
  - **Log Loss (Cross-Entropy)** and golden-section-search-based **temperature scaling** recalibration
  - JSON / CSV input support and an offline `--demo` mode

## Repository Layout

```text
.
├── index.html                           # Single-file web app (HTML/CSS/JS)
├── calibration_metrics.py               # Zero-dependency Python 3 calibration metrics and recalibration CLI
├── tests/
│   └── test_calibration_metrics.py      # pytest unit tests
├── README.md
├── LICENSE                              # MIT License
└── .gitignore
```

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
python3 calibration_metrics.py --input predictions.json --bins 5 --recalibrate --json
```

### 3. Run the tests
```bash
pytest -q
```

## License

[MIT License](LICENSE) © 2026 ohhyeongeun
