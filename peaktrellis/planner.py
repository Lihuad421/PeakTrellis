"""Threshold-gated planning for a precomputed scenario cube.

The compact plan is accepted only when its cost on the original distribution
is close enough to a certified lower bound. The guarantee applies to these
scenarios, never to tomorrow's realized weather or load.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .atomic import signature, write_report
from .calendar import F
from .contract import Batch, Contract
from .reduction import _compress, geometry, posterior_bound, validate_days
from .risk import DEFAULT_RISK, Risk
from .solver import Solution, SolveError, safe_plan, solve


@dataclass(frozen=True)
class Request:
    contract: Contract
    days: F
    budget: int = 10
    max_regret: float = 0.005
    risk: Risk = DEFAULT_RISK

    def __post_init__(self):
        validate_days(self.days, self.contract)
        if (
            len(self.days) > 512
            or self.contract.sites > 32
            or type(self.budget) is not int
            or not 1 <= self.budget <= len(self.days)
            or not 0 <= self.max_regret <= 1
        ):
            raise ValueError("unsupported scenario count, site count, budget or tolerance")

    def fingerprint(self) -> str:
        return signature(
            {
                "contract": asdict(self.contract),
                "risk": asdict(self.risk),
                "k": self.budget,
                "tolerance": self.max_regret,
            },
            np.asarray(self.days, dtype="<f8"),
        )

    def export(self, path: Path) -> None:
        write_report(
            path,
            {
                "contract": asdict(self.contract),
                "risk": asdict(self.risk),
                "budget": self.budget,
                "max_regret": self.max_regret,
                "days": self.days.tolist(),
            },
        )

    @classmethod
    def read(cls, path: Path) -> Request:
        body = json.loads(path.read_text(encoding="utf-8"))
        raw = body.pop("contract")
        for key in ("names", "nameplate", "ramp", "rack"):
            raw[key] = tuple(raw[key])
        raw["jobs"] = tuple(Batch(**j) for j in raw["jobs"])
        return cls(
            Contract(**raw),
            np.asarray(body.pop("days"), dtype=float),
            risk=Risk(**body.pop("risk", {})),
            **body,
        )


@dataclass(frozen=True)
class Decision:
    route: str
    result: Solution
    full_cost: float
    compact_bound: float | None
    indices: tuple[int, ...]
    weights: tuple[float, ...]

    def export(self, req: Request, path: Path) -> None:
        record = {
            "schema": 1,
            "request": req.fingerprint(),
            "route": self.route,
            "compact_bound": self.compact_bound,
            "indices": list(self.indices),
            "weights": list(self.weights),
            "objective": self.full_cost,
            "plan": self.result.plan.tolist(),
            "allocation_mwh": req.contract.allocate(self.result.plan).tolist(),
            "lp": asdict(self.result.certificate) if self.result.certificate else None,
        }
        write_report(path, record)


def plan(req: Request) -> Decision:
    c, days, r = req.contract, req.days, req.risk
    selected = ()
    weights = ()
    bound = None
    if req.budget < len(days):
        space = geometry(days, c)
        reduced = _compress(days, req.budget, r, "peak", 0, space.distance)
        selected = tuple(int(j) for j in reduced.selected)
        weights = tuple(float(w) for w in reduced.weights)
        try:
            candidate = solve(days[reduced.selected], c, r, reduced.weights)
        except SolveError:
            candidate = None
        if candidate is not None:
            cost = r.objective(days, candidate.plan)
            bound = posterior_bound(reduced, cost, candidate.certificate.dual, space, r)
            if bound + candidate.certificate.worst <= req.max_regret:
                return Decision("compact", candidate, cost, bound, selected, weights)
    final = safe_plan(days, c, r)
    return Decision(
        "full" if final.certificate else "fallback",
        final,
        final.objective,
        bound,
        selected,
        weights,
    )


def verify(req: Request, path: Path, tol: float = 5e-6) -> dict:
    """Expensive independent audit of a saved decision. Re-solve on the original bank."""
    record = json.loads(path.read_text(encoding="utf-8"))
    if record["schema"] != 1 or record["request"] != req.fingerprint():
        raise ValueError("decision does not bind to this request")
    if record["route"] not in ("full", "compact", "fallback"):
        raise ValueError("unknown route")
    x = np.asarray(record["plan"], dtype=float)
    allocation = req.contract.allocate(x)
    reported = np.asarray(record["allocation_mwh"], dtype=float)
    if reported.shape != allocation.shape or not np.allclose(
        allocation, reported, atol=tol, rtol=0
    ):
        raise ValueError("invalid allocation witness")
    full = req.risk.objective(req.days, x)
    if not math.isclose(full, record["objective"], abs_tol=tol, rel_tol=0):
        raise ValueError("mispriced schedule")
    oracle = solve(req.days, req.contract, req.risk, mode="cuts")
    gap = full - oracle.objective
    route = record["route"]
    if route == "compact":
        bound = record["compact_bound"]
        if bound is None or not 0 <= bound <= req.max_regret or gap > bound + tol:
            raise ValueError("compact plan exceeds its declared tolerance")
    if route == "full" and gap > tol:
        raise ValueError("full solution not optimal")
    if route == "fallback" and not np.allclose(x, req.contract.uniform, atol=tol, rtol=0):
        raise ValueError("fallback is not uniform")
    return {
        "route": route,
        "full_cost": full,
        "gap": gap,
        "feasibility": req.contract.violation(x),
        "within_tolerance": bool(gap <= req.max_regret + tol),
    }
