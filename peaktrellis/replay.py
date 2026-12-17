"""Prequential replay with delayed feedback and atomic, per-day checkpoints."""

from __future__ import annotations

import csv
import json
import platform
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .atomic import signature, transaction, write_report
from .calendar import LAG, F
from .contract import Contract
from .dispatch import POLICIES, Choice, Settings, propose
from .forecast import Forecasts, Outcomes
from .foundation import LEVELS
from .residuals import Bank
from .solver import solve


@dataclass(frozen=True)
class Issue:
    index: int
    day: int
    stamp: str
    sources: tuple[int, ...]
    draws: F


def stream(f: Forecasts, labels: Outcomes, start: date, settings: Settings) -> Iterator[Issue]:
    """Issue forecasts for all dates. Missing observations never shift the stream."""
    if labels.load.shape != f.point["graph"].shape:
        raise ValueError("unaligned outcome panel")
    bank = Bank(len(f.sites), settings.window)
    for i, d in enumerate(f.days):
        day = int(d)
        old = i - LAG - 1
        available = labels.load[old] if old >= 0 and labels.observed[old] else None
        bank.issue(day, f.quantiles["graph"][i], day - LAG - 1, available)
        stamp = f.origin + timedelta(days=day)
        if stamp < start:
            continue
        if len(bank.sources) < settings.window:
            raise ValueError("not enough complete residuals at test start")
        if max(bank.sources) > day - LAG - 1:
            raise RuntimeError("future label entered forecast")
        yield Issue(i, day, stamp.isoformat(), bank.sources, bank.draws())


def forecast_rows(issue: Issue, f: Forecasts, actual: F) -> list[dict]:
    i = issue.index
    quantiles = {k: v[i] for k, v in f.quantiles.items()}
    quantiles["transport"] = np.quantile(issue.draws, LEVELS, axis=0).transpose(1, 2, 0)
    forecasts = {k: v[i] for k, v in f.point.items()}
    forecasts["transport"] = quantiles["transport"][..., 3]
    rows = []
    for name, point in forecasts.items():
        error = point - actual
        row = {
            "date": issue.stamp,
            "model": name,
            "mae": float(np.mean(np.abs(error))),
            "mse": float(np.mean(error**2)),
            "bias": float(error.mean()),
            "peak_mae": float(abs(point.max() - actual.max())),
            "pinball": None,
            "coverage90": None,
            "width90": None,
        }
        if name in quantiles:
            q = quantiles[name]
            e = actual[..., None] - q
            loss = np.maximum(np.asarray(LEVELS) * e, (np.asarray(LEVELS) - 1) * e)
            row.update(
                pinball=float(loss.mean()),
                coverage90=float(((q[..., 0] <= actual) & (actual <= q[..., -1])).mean()),
                width90=float((q[..., -1] - q[..., 0]).mean()),
            )
        rows.append(row)
    return rows


def evaluate(
    issue: Issue, choices: dict[str, Choice], actual: F, contract: Contract, settings: Settings
) -> list[dict]:
    """Score decisions ex post. Only the hindsight LP may optimize on actual."""
    if set(choices) != set(POLICIES):
        raise ValueError("incomplete policy panel")
    risk = settings.risk
    oracle = solve(actual[None], contract, risk)
    full = choices["full"].result
    records = []
    for policy, choice in {**choices, "oracle": Choice(oracle, 1)}.items():
        sol = choice.result
        plan = sol.plan
        contract.allocate(plan)  # also validates every release window and deadline
        peak = float((actual + plan).max())
        variation = risk.variation(plan)
        realized = peak + risk.smooth * variation
        regret = realized - oracle.objective
        on_bank = risk.objective(issue.draws, plan)
        gap = on_bank - full.objective
        if min(regret, gap) < -3e-6:
            raise ArithmeticError("solution beats reference optimum")
        cert = sol.certificate
        row = {
            "date": issue.stamp,
            "policy": policy,
            "scenarios": choice.count,
            "peak": peak,
            "overload": max(0.0, peak - 1.0),
            "variation": variation,
            "cost": realized,
            "regret": regret,
            "bank_gap": gap,
            "certificate_max": cert.worst if cert else None,
            "solve_ms": cert.elapsed_ms if cert else 0.0,
            "selection_ms": choice.selection_ms,
            "constraints": cert.rows if cert else 0,
            "available": cert.possible_rows if cert else 0,
            "bound": None,
            "posterior": None,
            "distortion": None,
            "reprice_error": None,
        }
        if choice.compression:
            reduced = choice.compression
            delta = abs(on_bank - sol.objective)
            if (
                delta > reduced.distortion + 3e-6
                or gap > reduced.regret_bound + 3e-6
                or gap > choice.certificate_bound + 3e-6
            ):
                raise ArithmeticError("transport bound violated")
            row.update(
                bound=reduced.regret_bound,
                posterior=choice.certificate_bound,
                distortion=reduced.distortion,
                reprice_error=delta,
            )
        records.append(row)
    return records


def manifest(
    f: Forecasts, labels: Outcomes, contract: Contract, settings: Settings, start: date
) -> dict:
    if contract.names != f.sites:
        raise ValueError("contract site order differs")
    sources = [f.days, labels.load, labels.observed, *f.point.values(), *f.quantiles.values()]
    identity = {
        "origin": f.origin.isoformat(),
        "first_issue": int(f.days[0]),
        "sites": list(f.sites),
        "test_start": start.isoformat(),
        "point": list(f.point),
        "quantiles": list(f.quantiles),
    }
    protocol = {
        "version": 1,
        "settings": asdict(settings),
        "contract": asdict(contract),
        "lag": LAG,
        "levels": list(LEVELS),
        "inputs": signature(identity, *sources),
        **identity,
        "policies": [*POLICIES, "oracle"],
        "platform": platform.system(),
        "python": platform.python_version(),
        "packages": {k: version(k) for k in ("torch", "numpy", "scipy")},
    }
    return json.loads(json.dumps(protocol))


def _csv(path: Path, records: list[dict]) -> None:
    with transaction(path) as tmp, tmp.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def run(
    f: Forecasts, labels: Outcomes, contract: Contract, settings: Settings, start: date, out: Path
) -> dict:
    from .report import summarize

    spec = manifest(f, labels, contract, settings, start)
    tag = signature(spec)
    path = out / "manifest.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != spec:
            raise ValueError("destination is bound to a different run")
    elif out.exists() and any(out.iterdir()):
        raise FileExistsError("nonempty output folder")
    else:
        write_report(path, spec)
    scores = []
    forecasts = []
    skipped = []
    clock = []
    for issue in stream(f, labels, start, settings):
        good = bool(labels.observed[issue.index])
        clock.append(
            {
                "date": issue.stamp,
                "index": issue.day,
                "complete": int(good),
                "earliest": min(issue.sources),
                "latest": max(issue.sources),
                "count": len(issue.sources),
            }
        )
        if not good:
            skipped.append(issue.stamp)
            continue
        file = out / "days" / (issue.stamp + ".json")
        if file.is_file():
            rec = json.loads(file.read_text(encoding="utf-8"))
            body = rec["data"]
            if rec["checksum"] != signature({"tag": tag, "day": issue.day, **body}):
                raise ValueError("corrupt or mislabelled daily record")
        else:
            choices = propose(issue.draws, f.points(issue.index), contract, settings, issue.day)
            actual = labels.load[issue.index]
            body = {
                "scores": evaluate(issue, choices, actual, contract, settings),
                "forecasts": forecast_rows(issue, f, actual),
            }
            checksum = signature({"tag": tag, "day": issue.day, **body})
            write_report(file, {"checksum": checksum, "data": body})
        scores.extend(body["scores"])
        forecasts.extend(body["forecasts"])
        if len(clock) % 20 == 0 or len(clock) == 1:
            print(len(clock), issue.stamp, "completed", flush=True)
    if not scores:
        raise ValueError("no complete evaluation days")
    _csv(out / "decisions.csv", scores)
    _csv(out / "forecasts.csv", forecasts)
    _csv(out / "clock.csv", clock)
    result = summarize(scores, forecasts, skipped)
    write_report(out / "summary.json", result)
    return result
