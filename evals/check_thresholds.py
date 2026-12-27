"""Fail CI if a metric drops below its floor in evals/thresholds.json.
Floors are set from real measured runs minus a small margin, never guessed."""
import json
import sys
from pathlib import Path

R = Path(__file__).parent
floors = json.loads((R / "thresholds.json").read_text())
failed = False
for run, metrics in floors.items():
    p = R / "results" / f"{run}_summary.json"
    if not p.exists():
        print(f"skip {run}: no results")
        continue
    s = json.loads(p.read_text())
    for k, floor in metrics.items():
        ok = s[k] >= floor
        failed |= not ok
        print(f"{'OK ' if ok else 'FAIL'} {run}.{k} = {s[k]} (floor {floor})")
sys.exit(1 if failed else 0)
