#!/usr/bin/env python3
"""
Epistemic calibration metrics & post-hoc recalibration CLI (zero-dependency).

Implements:
- Brier Score and Murphy (1973) decomposition:
  Brier = Reliability - Resolution + Uncertainty
- Expected Calibration Error (ECE) and Maximum Calibration Error (MCE)
- Binary Log Loss (Cross-Entropy)
- Temperature Scaling recalibration via golden-section search on logit(p) / T
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class BinStat:
    bin_index: int
    lower: float
    upper: float
    count: int
    mean_pred: float
    empirical_rate: float
    abs_gap: float


@dataclass(frozen=True)
class CalibrationReport:
    n: int
    mean_prediction: float
    base_rate: float
    overconfidence_bias: float
    brier_score: float
    reliability: float
    resolution: float
    uncertainty: float
    ece: float
    mce: float
    log_loss: float
    bins: list[BinStat]


def _validate_pairs(pairs: Iterable[tuple[float, int]]) -> list[tuple[float, int]]:
    data = [(float(p), int(y)) for p, y in pairs]
    if not data:
        raise ValueError("At least one (probability, outcome) pair is required.")
    for p, y in data:
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"Probability out of [0, 1]: {p}")
        if y not in (0, 1):
            raise ValueError(f"Outcome must be 0 or 1: {y}")
    return data


def brier_score(pairs: Iterable[tuple[float, int]]) -> float:
    data = _validate_pairs(pairs)
    return sum((p - y) ** 2 for p, y in data) / len(data)


def log_loss(pairs: Iterable[tuple[float, int]], eps: float = 1e-12) -> float:
    data = _validate_pairs(pairs)
    total = 0.0
    for p, y in data:
        pc = min(max(p, eps), 1.0 - eps)
        total += -(y * math.log(pc) + (1 - y) * math.log(1.0 - pc))
    return total / len(data)


def compute_bins(
    pairs: Iterable[tuple[float, int]], n_bins: int = 5
) -> list[BinStat]:
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    data = _validate_pairs(pairs)
    buckets: list[list[tuple[float, int]]] = [[] for _ in range(n_bins)]
    for p, y in data:
        idx = min(int(p * n_bins), n_bins - 1)
        buckets[idx].append((p, y))

    stats: list[BinStat] = []
    for i, bucket in enumerate(buckets):
        lo = i / n_bins
        hi = (i + 1) / n_bins
        if not bucket:
            stats.append(BinStat(i, lo, hi, 0, 0.0, 0.0, 0.0))
            continue
        mp = sum(p for p, _ in bucket) / len(bucket)
        er = sum(y for _, y in bucket) / len(bucket)
        stats.append(BinStat(i, lo, hi, len(bucket), mp, er, abs(mp - er)))
    return stats


def evaluate_calibration(
    pairs: Iterable[tuple[float, int]], n_bins: int = 5
) -> CalibrationReport:
    data = _validate_pairs(pairs)
    n = len(data)
    mean_p = sum(p for p, _ in data) / n
    base_rate = sum(y for _, y in data) / n
    bs = brier_score(data)
    ll = log_loss(data)
    bins = compute_bins(data, n_bins=n_bins)

    reliability = sum((b.count / n) * ((b.mean_pred - b.empirical_rate) ** 2) for b in bins if b.count > 0)
    resolution = sum((b.count / n) * ((b.empirical_rate - base_rate) ** 2) for b in bins if b.count > 0)
    uncertainty = base_rate * (1.0 - base_rate)

    ece = sum((b.count / n) * b.abs_gap for b in bins if b.count > 0)
    mce = max((b.abs_gap for b in bins if b.count > 0), default=0.0)

    return CalibrationReport(
        n=n,
        mean_prediction=mean_p,
        base_rate=base_rate,
        overconfidence_bias=mean_p - base_rate,
        brier_score=bs,
        reliability=reliability,
        resolution=resolution,
        uncertainty=uncertainty,
        ece=ece,
        mce=mce,
        log_loss=ll,
        bins=bins,
    )


def _logit(p: float, eps: float = 1e-6) -> float:
    pc = min(max(p, eps), 1.0 - eps)
    return math.log(pc / (1.0 - pc))


def _sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def apply_temperature_scaling(
    pairs: Iterable[tuple[float, int]], temperature: float
) -> list[tuple[float, int]]:
    if temperature <= 0:
        raise ValueError("Temperature must be positive.")
    data = _validate_pairs(pairs)
    return [(_sigmoid(_logit(p) / temperature), y) for p, y in data]


def fit_temperature(
    pairs: Iterable[tuple[float, int]], t_min: float = 0.2, t_max: float = 5.0, iters: int = 40
) -> float:
    data = _validate_pairs(pairs)
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = t_min, t_max
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc = log_loss(apply_temperature_scaling(data, c))
    fd = log_loss(apply_temperature_scaling(data, d))
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = log_loss(apply_temperature_scaling(data, c))
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = log_loss(apply_temperature_scaling(data, d))
    return (a + b) / 2.0


def load_pairs(path: Path) -> list[tuple[float, int]]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            raw = raw.get("predictions", raw.get("records", []))
        pairs: list[tuple[float, int]] = []
        for item in raw:
            outcome = item.get("outcome")
            if outcome is None:
                continue
            prob = item.get("probability", item.get("prob", item.get("confidence")))
            if prob is None:
                continue
            p = float(prob)
            if p > 1.0:
                p = p / 100.0
            y = 1 if outcome in (True, 1, "1", "true", "True", "yes", "YES") else 0
            pairs.append((p, y))
        return _validate_pairs(pairs)
    if suffix == ".csv":
        pairs = []
        with path.open("r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                prob_raw = row.get("probability") or row.get("prob") or row.get("confidence")
                out_raw = row.get("outcome") or row.get("y")
                if prob_raw is None or out_raw is None or out_raw == "":
                    continue
                p = float(prob_raw)
                if p > 1.0:
                    p = p / 100.0
                y = 1 if out_raw.strip().lower() in ("1", "true", "yes") else 0
                pairs.append((p, y))
        return _validate_pairs(pairs)
    raise ValueError(f"Unsupported file format: {suffix} (expected .json or .csv)")


def demo_pairs() -> list[tuple[float, int]]:
    return [
        (0.95, 1), (0.92, 0), (0.90, 1), (0.88, 1), (0.85, 0),
        (0.82, 1), (0.78, 0), (0.75, 1), (0.72, 0), (0.70, 1),
        (0.65, 1), (0.60, 0), (0.55, 1), (0.50, 0), (0.45, 0),
        (0.40, 1), (0.35, 0), (0.30, 0), (0.20, 0), (0.10, 0),
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibration metrics & temperature scaling CLI")
    parser.add_argument("--input", type=Path, help="Path to exported JSON or CSV prediction log")
    parser.add_argument("--bins", type=int, default=5, help="Number of equal-width bins (default: 5)")
    parser.add_argument("--demo", action="store_true", help="Run on built-in synthetic forecast dataset")
    parser.add_argument("--recalibrate", action="store_true", help="Fit temperature scaling T and report before/after")
    parser.add_argument("--json", action="store_true", help="Emit report as JSON")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.demo:
        pairs = demo_pairs()
    elif args.input:
        pairs = load_pairs(args.input)
    else:
        print("Error: specify --input <file.json|file.csv> or --demo")
        return 1

    report = evaluate_calibration(pairs, n_bins=args.bins)
    recal_info = None
    if args.recalibrate:
        t_opt = fit_temperature(pairs)
        after = evaluate_calibration(apply_temperature_scaling(pairs, t_opt), n_bins=args.bins)
        recal_info = {
            "temperature": round(t_opt, 4),
            "brier_after": round(after.brier_score, 6),
            "ece_after": round(after.ece, 6),
            "log_loss_after": round(after.log_loss, 6),
        }

    if args.json:
        payload = asdict(report)
        if recal_info:
            payload["recalibration"] = recal_info
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    print(f"Calibration Report (n={report.n}, bins={args.bins})")
    print("=" * 56)
    print(f"Mean prediction     : {report.mean_prediction:.4f}")
    print(f"Empirical base rate : {report.base_rate:.4f}")
    print(f"Overconfidence bias : {report.overconfidence_bias:+.4f}")
    print(f"Brier score         : {report.brier_score:.4f}")
    print(f"  - Reliability     : {report.reliability:.4f}")
    print(f"  - Resolution      : {report.resolution:.4f}")
    print(f"  - Uncertainty     : {report.uncertainty:.4f}")
    print(f"ECE / MCE           : {report.ece:.4f} / {report.mce:.4f}")
    print(f"Log loss            : {report.log_loss:.4f}")
    if recal_info:
        print("-" * 56)
        print(
            f"Temperature Scaling : T={recal_info['temperature']:.4f} | "
            f"Brier {report.brier_score:.4f}->{recal_info['brier_after']:.4f} | "
            f"ECE {report.ece:.4f}->{recal_info['ece_after']:.4f} | "
            f"LogLoss {report.log_loss:.4f}->{recal_info['log_loss_after']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
