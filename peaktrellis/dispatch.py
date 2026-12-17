"""Select schedules from information available at issue. No target enters this module."""

from __future__ import annotations

from dataclasses import dataclass, replace
from time import perf_counter

from .calendar import F
from .contract import Contract
from .reduction import Reduction, _compress, geometry, posterior_bound, validate_days
from .residuals import shuffle_cells
from .risk import DEFAULT_RISK, Risk
from .solver import Solution, solve

DIRECT = ("weekly", "ridge", "chronos", "graph")
REDUCED = ("peak", "euclidean", "random")
POLICIES = ("uniform", *DIRECT, "mean", "independent", "full", *REDUCED)


@dataclass(frozen=True)
class Settings:
    window: int = 84
    budget: int = 10
    seed: int = 3107
    risk: Risk = DEFAULT_RISK

    def __post_init__(self):
        if not 1 <= self.budget <= self.window <= 512 or self.window < 2 or self.seed < 0:
            raise ValueError("invalid historical or compressed scenario counts")


@dataclass(frozen=True)
class Choice:
    result: Solution
    count: int
    selection_ms: float = 0.0
    compression: Reduction | None = None
    certificate_bound: float | None = None


def propose(
    draws: F, points: dict[str, F], contract: Contract, settings: Settings, day: int
) -> dict[str, Choice]:
    """Full comparison panel. The choice of policy for deployment is fixed upstream."""
    risk = settings.risk
    draws = validate_days(draws, contract)
    if set(points) != set(DIRECT) or len(draws) != settings.window:
        raise ValueError("missing point forecasts or insufficient matured residuals")
    uniform = contract.uniform
    result = {
        "uniform": Choice(Solution(uniform, risk.objective(draws, uniform), None, "static"), 0)
    }
    for name in DIRECT:
        result[name] = Choice(solve(points[name][None], contract, risk), 1)
    result["mean"] = Choice(solve(draws, contract, replace(risk, tail=0.0)), len(draws))
    shuffled = shuffle_cells(draws, day + settings.seed)
    result["independent"] = Choice(solve(shuffled, contract, risk), len(draws))
    result["full"] = Choice(solve(draws, contract, risk), len(draws))

    # All reductions are scored against the same distance certificate. Charge
    # the entire geometry construction to each policy, even when it is shared.
    begin = perf_counter()
    space = geometry(draws, contract)
    geometry_ms = (perf_counter() - begin) * 1000
    for name in REDUCED:
        start = perf_counter()
        reduced = _compress(draws, settings.budget, risk, name, day + settings.seed, space.distance)
        selection_ms = (perf_counter() - start) * 1000 + geometry_ms
        solution = solve(draws[reduced.selected], contract, risk, reduced.weights)
        full_cost = risk.objective(draws, solution.plan)
        bound = posterior_bound(reduced, full_cost, solution.certificate.dual, space, risk)
        result[name] = Choice(solution, settings.budget, selection_ms, reduced, bound)
    return result
