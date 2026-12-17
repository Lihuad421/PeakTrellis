"""Retrospective routing curves using already evaluated compact and full proposals."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


def sweep(path: Path) -> dict:
    with path.open(encoding="utf-8", newline="") as file:
        paired = {
            (r["date"], r["policy"]): r
            for r in csv.DictReader(file)
            if r["policy"] in ("peak", "full")
        }
    dates = sorted({k[0] for k in paired})

    def metric(name, col):
        return np.array([float(paired[d, name][col]) for d in dates])

    upper = metric("peak", "posterior") + metric("peak", "certificate_max")
    result = {}
    for tolerance in (0.0, 0.0025, 0.005, 0.01, 0.02, 0.05):
        keep = upper <= tolerance
        realized = np.where(keep, metric("peak", "cost"), metric("full", "cost"))
        objective_gap = np.where(keep, metric("peak", "bank_gap"), 0.0)
        time = (
            metric("peak", "selection_ms")
            + metric("peak", "solve_ms")
            + (~keep) * metric("full", "solve_ms")
        )
        if np.any(objective_gap > tolerance + 3e-6):
            raise AssertionError("uncertified route")
        result[str(tolerance)] = {
            "compact_days": int(keep.sum()),
            "days": len(dates),
            "max_bank_gap": float(objective_gap.max()),
            "realized_cost": float(realized.mean()),
            "estimated_median_ms": float(np.median(time)),
        }
    return result


if __name__ == "__main__":
    folder = Path(__file__).resolve().parents[1] / "evidence" / "replay"
    report = sweep(folder / "decisions.csv")
    text = json.dumps(report, indent=2, allow_nan=False)
    (folder / "gates.json").write_text(text + "\n", encoding="utf8", newline="\n")
    print(text)
