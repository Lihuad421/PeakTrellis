"""A self-contained interactive audit of one scenario bank. No remote resources."""

from __future__ import annotations

import json
from importlib.resources import files
from pathlib import Path

import numpy as np

from .calendar import SITES
from .contract import campus
from .planner import Request
from .reduction import _compress, geometry, posterior_bound
from .solver import solve


def toy(seed: int = 37, n: int = 48) -> Request:
    """Synthetic, correlated daily two-peak curves with occasional synchronized ramps."""
    if not 3 <= n <= 512:
        raise ValueError("expected 3..512 scenarios")
    rng = np.random.default_rng(seed)
    t = np.arange(24)
    spread = np.array([0.97, 0.99, 1.03, 0.94, 1.02, 0.96])[None, :, None]
    shift = rng.normal(0, 1.3, (n, 1, 1)) + rng.normal(0, 0.45, (n, 6, 1))
    morning = np.exp(-(((t - 8 - shift) / 3.6) ** 2))
    evening = np.exp(-(((t - 18 + shift) / 3.1) ** 2))
    factor = rng.normal(0, 1, (n, 1, 1))
    bursts = (rng.uniform(size=(n, 1, 1)) < 0.18) * np.exp(-(((t - 14 - shift) / 2.4) ** 2))
    values = spread * (0.60 + 0.21 * morning + 0.25 * evening + 0.043 * factor + 0.24 * bursts)
    days = values + rng.normal(0, 0.025, (n, 6, 1)) + rng.normal(0, 0.014, values.shape)
    return Request(campus(SITES), days, min(10, n), 0.005)


def inspect(req: Request) -> dict:
    days, c, r = req.days, req.contract, req.risk
    space = geometry(days, c)
    reference = solve(days, c, r)
    choices = []
    for k in sorted({1, 3, 6, req.budget, 10, 16, 24, 32, len(days)}):
        if k > len(days):
            continue
        rep = _compress(days, k, r, "peak", 0, space.distance)
        sol = reference if k == len(days) else solve(days[rep.selected], c, r, rep.weights)
        full = r.objective(days, sol.plan)
        post = posterior_bound(rep, full, sol.certificate.dual, space, r)
        if not full - reference.objective <= post + 2e-6:
            raise ArithmeticError("bound failed")
        choices.append(
            {
                "k": k,
                "peak": (days + sol.plan).max((1, 2)).tolist(),
                "plan": sol.plan.tolist(),
                "weights": rep.weights.tolist(),
                "kept": rep.selected.tolist(),
                "bound": post,
                "gap": max(0.0, full - reference.objective),
                "objective": full,
                "residual": sol.certificate.worst,
                "rows": sol.certificate.rows,
                "work": c.hourly(sol.plan).tolist(),
                "allocation": c.allocate(sol.plan).sum(1).tolist(),
            }
        )
    lower, upper = c.envelope
    return {
        "sites": list(c.names),
        "mw": list(c.nameplate),
        "rack": list(c.rack),
        "ramp": list(c.ramp),
        "energy": c.energy,
        "lower": lower.tolist(),
        "upper": upper.tolist(),
        "n": len(days),
        "uniform": r.objective(days, c.uniform),
        "alpha": r.alpha,
        "risk": r.tail,
        "choices": choices,
        "budget": req.budget,
        "tolerance": req.max_regret,
    }


def render(req: Request, path: Path, title: str) -> None:
    data = {"title": title, **inspect(req)}
    text = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    text = text.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    base = files("peaktrellis").joinpath("dispatch.html").read_text(encoding="utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(base.replace("/*BANK*/null", text), encoding="utf-8")
