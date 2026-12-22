"""Runs the baseline on a made-up survey, because the real one is private.

The made-up answers follow a known rule plus noise, so the run shows that the baseline finds a
pattern that is there. It says nothing about real credit risk.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROWS = 2000
rng = np.random.default_rng(42)
survey = pd.DataFrame({
    "maritalstatus": rng.integers(0, 2, ROWS),
    "age": rng.integers(18, 80, ROWS),
    "income": rng.normal(50, 15, ROWS).round(1),
    "household": rng.integers(1, 7, ROWS),
    "katkipayi": rng.integers(0, 2, ROWS),
}).astype(float)
survey["mean_risk"] = 0.03 * survey["income"] - 0.02 * survey["age"] + 0.4 * survey["katkipayi"] + rng.normal(0, 0.5, ROWS)
survey.loc[rng.choice(ROWS, 100, replace=False), "income"] = np.nan

with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "survey.csv"
    survey.to_csv(path, index=False)
    print(f"Made-up survey: {ROWS:,} rows, 5 questions, 100 missing answers")
    run = subprocess.run([sys.executable, str(Path(__file__).with_name("credit_risk.py")), str(path)],
                         check=True, capture_output=True, text=True)
report = json.loads(run.stdout)
print(json.dumps({key: round(value, 4) if isinstance(value, float) else value
                  for key, value in report.items() if not key.startswith("fold_")}, indent=2))
if not report["r2_mean"] > 0.5:
    raise SystemExit("FAILED: the baseline did not find the rule in the made-up survey")
print(f"OK: the baseline explained {report['r2_mean']:.0%} of the made-up risk score on rows it had not seen")
