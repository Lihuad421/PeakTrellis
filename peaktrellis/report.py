"""Aggregate daily evidence and independently audit a published result folder."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from .dispatch import POLICIES, REDUCED


def blocks(n: int, span: int = 14, draws: int = 3000, seed: int = 8021) -> np.ndarray:
    """Circular moving blocks resample paired days, never individual hours/sites."""
    if min(n, span, draws) < 1:
        raise ValueError("invalid bootstrap size")
    span = min(span, n)
    starts = np.random.default_rng(seed).integers(n, size=(draws, math.ceil(n / span)))
    return ((starts[..., None] + np.arange(span)) % n).reshape(draws, -1)[:, :n]


def _pivot(rows: list[dict], column: str) -> tuple[dict, list[str]]:
    out = defaultdict(dict)
    dates = sorted({r["date"] for r in rows})
    for r in rows:
        panel = out[r[column]]
        if r["date"] in panel:
            raise ValueError("duplicate observation")
        panel[r["date"]] = r
    if not dates or any(sorted(panel) != dates for panel in out.values()):
        raise ValueError("incomplete date panel")
    return {key: [group[d] for d in dates] for key, group in out.items()}, dates


def _values(rows: list[dict], name: str) -> np.ndarray:
    result = np.asarray([r[name] for r in rows], dtype=float)
    if not np.isfinite(result).all():
        raise ValueError(f"missing or invalid {name}")
    return result


def _contrast(treated: np.ndarray, control: np.ndarray, sample: np.ndarray) -> dict:
    difference = treated - control
    replicates = difference[sample].mean(1)
    return {
        "mean": float(difference.mean()),
        "ci95": np.quantile(replicates, [0.025, 0.975]).tolist(),
        "better_days": int((difference < -1e-8).sum()),
        "worse_days": int((difference > 1e-8).sum()),
    }


def summarize(scores: list[dict], forecasts: list[dict], skipped: list[str]) -> dict:
    decisions, dates = _pivot(scores, "policy")
    predictions, forecast_dates = _pivot(forecasts, "model")
    if dates != forecast_dates or set(decisions) != {*POLICIES, "oracle"}:
        raise ValueError("incorrect or misaligned decision panel")
    if set(dates) & set(skipped):
        raise ValueError("cannot score a missing day")
    n = len(dates)
    metrics = {}
    costs = {name: _values(rows, "cost") for name, rows in decisions.items()}
    for name, rows in decisions.items():

        def get(k, seq=rows):
            return _values(seq, k)

        for key, reference in (("regret", "oracle"), ("bank_gap", "full")):
            if get(key).min() < -3e-6:
                raise ValueError(f"negative {key} vs {reference}")
        if np.max(np.abs(costs[name] - costs["oracle"] - get("regret"))) > 1e-8:
            raise ValueError("invalid regret")
        means = {
            k: float(get(k).mean())
            for k in ("peak", "overload", "variation", "cost", "regret", "bank_gap")
        }
        means.update(
            p95_peak=float(np.quantile(get("peak"), 0.95)),
            over_capacity_days=int((get("peak") > 1).sum()),
            solver_median_ms=float(np.median(get("solve_ms"))),
            selection_median_ms=float(np.median(get("selection_ms"))),
            combined_median_ms=float(np.median(get("solve_ms") + get("selection_ms"))),
        )
        if name != "uniform":
            means["max_residual"] = float(get("certificate_max").max())
            means["constraint_fraction"] = float(get("constraints").sum() / get("available").sum())
            if means["max_residual"] > 2e-6:
                raise ValueError("uncertified dispatch")
        if name in REDUCED:
            means.update(
                {
                    k: float(get(k).mean())
                    for k in ("bound", "posterior", "distortion", "reprice_error")
                }
            )
            if (
                np.any(get("bank_gap") > np.minimum(get("bound"), get("posterior")) + 3e-6)
                or np.any(get("reprice_error") > get("distortion") + 3e-6)
                or not np.allclose(get("bound"), 2 * get("distortion"))
            ):
                raise ValueError("invalid reduction bound")
        metrics[name] = means
    tables = {}
    for name, rows in predictions.items():
        summary = {k: float(_values(rows, k).mean()) for k in ("mae", "bias", "peak_mae")}
        summary["rmse"] = math.sqrt(float(_values(rows, "mse").mean()))
        if rows[0]["pinball"] is not None:
            summary.update(
                {k: float(_values(rows, k).mean()) for k in ("pinball", "coverage90", "width90")}
            )
        tables[name] = summary
    idx = blocks(n)
    contrasts = {
        f"{k}-{ref}": _contrast(costs[k], costs[ref], idx)
        for k, ref in [
            ("peak", "uniform"),
            ("peak", "graph"),
            ("peak", "full"),
            ("peak", "euclidean"),
            ("peak", "random"),
            ("full", "mean"),
            ("full", "graph"),
            ("full", "independent"),
            ("graph", "chronos"),
        ]
    }
    bank_contrasts = {
        "peak-" + k: _contrast(
            _values(decisions["peak"], "bank_gap"), _values(decisions[k], "bank_gap"), idx
        )
        for k in ("euclidean", "random")
    }
    mae = {k: _values(rows, "mae") for k, rows in predictions.items()}
    forecast_contrasts = {
        f"graph-{k}": _contrast(mae["graph"], mae[k], idx)
        for k in ("local", "flat", "chronos", "ridge")
        if k in mae
    }
    return {
        "days": n,
        "from": dates[0],
        "through": dates[-1],
        "missing": skipped,
        "decisions": metrics,
        "forecast": tables,
        "paired_cost": contrasts,
        "paired_bank_gap": bank_contrasts,
        "paired_mae": forecast_contrasts,
        "bootstrap": {"type": "paired circular 14-day blocks", "draws": 3000, "seed": 8021},
    }


def _read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = csv.DictReader(handle)
        return [
            {
                k: v if k in ("date", "model", "policy") else None if v == "" else float(v)
                for k, v in row.items()
            }
            for row in rows
        ]


def audit(folder: Path) -> dict:
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    clock = _read(folder / "clock.csv")
    scores = _read(folder / "decisions.csv")
    forecasts = _read(folder / "forecasts.csv")
    expected = date.fromisoformat(manifest["test_start"])
    origin = date.fromisoformat(manifest["origin"])
    for row in clock:
        d = (expected - origin).days
        if (
            row["date"] != expected.isoformat()
            or row["index"] != d
            or row["latest"] > d - 1 - manifest["lag"]
            or row["earliest"] > row["latest"]
            or row["count"] != manifest["settings"]["window"]
            or row["complete"] not in (0, 1)
        ):
            raise ValueError("bad availability clock")
        expected += timedelta(days=1)
    dates = {r["date"] for r in clock if r["complete"]}
    if {r["date"] for r in scores} != dates:
        raise ValueError("date mismatch")
    if {r["model"] for r in forecasts} != {*manifest["point"], "transport"}:
        raise ValueError("forecast method mismatch")
    for r in scores:
        if not math.isclose(
            r["cost"],
            r["peak"] + manifest["settings"]["risk"]["smooth"] * r["variation"],
            abs_tol=1e-9,
        ):
            raise ValueError("realized objective does not match peak and variation")
    result = summarize(scores, forecasts, [r["date"] for r in clock if not r["complete"]])
    expected_report = json.loads((folder / "summary.json").read_text(encoding="utf-8"))

    def equal(left, right):
        if isinstance(left, float):
            return math.isclose(left, right, abs_tol=1e-10, rel_tol=1e-9)
        if isinstance(left, dict):
            return left.keys() == right.keys() and all(equal(v, right[k]) for k, v in left.items())
        if isinstance(left, list):
            return len(left) == len(right) and all(
                equal(x, y) for x, y in zip(left, right, strict=True)
            )
        return left == right

    if not equal(result, expected_report):
        raise ValueError("summary differs from daily records")
    return result
