"""Run both shipped CLIs against identical backups and legacy exports."""
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

PYTHON_CLI = Path(__file__).resolve().parents[2] / "calibration_metrics.py"


def equal_reports(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), (a.keys(), b.keys())
        for key in a:
            equal_reports(a[key], b[key])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            equal_reports(x, y)
    elif isinstance(a, float):
        assert math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12), (a, b)
    else:
        assert a == b, (a, b)


def main():
    rust = str(Path(sys.argv[1]).resolve())
    python = [sys.executable, str(PYTHON_CLI)]
    samples = {
        "short.csv": "\ufeffprobability,outcome,note\n0.21,1\n0.39,0,checked\n0.75,,pending\n",
        "legacy.json": json.dumps({"records": [
            {"prob": 21, "outcome": " YES "}, {"confidence": 39, "outcome": False},
            {"prob": 0.75, "outcome": None},
        ]}),
        "journal.json": json.dumps({"version": 1, "rows": [
            {"decision": {"result": 1}, "updates": [{"p": 12}, {"p": 21}]},
            {"decision": {"result": 0}, "updates": [{"p": 39}]},
            {"decision": None}, {"decision": {"result": "void"}},
        ]}),
    }
    with TemporaryDirectory() as tmp:
        for name, data in samples.items():
            path = Path(tmp) / name
            path.write_text(data, encoding="utf-8")
            args = ["--input", str(path), "--json"]
            equal_reports(json.loads(subprocess.check_output(python + args)),
                          json.loads(subprocess.check_output([rust] + args)))
        path = Path(tmp) / "invalid.csv"
        path.write_text("probability,outcome\n0.21,1\n0.39,pending\n", encoding="utf-8")
        for cli in (python, [rust]):
            p = subprocess.run(cli + ["--input", str(path), "--json"], capture_output=True)
            assert p.returncode != 0 and not p.stdout and b"Invalid outcome" in p.stderr, p
    print("3 matching reports; 1 malformed outcome rejected by both CLIs")


if __name__ == "__main__":
    main()
