"""Reduce joint scenarios in the units of scheduling loss.

For every feasible x, a single distance bounds the difference in maximum
utilization between two complete days. The same probability coupling then
bounds error of a mean/CVaR objective, even after the optimizer sees the subset.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist

from .calendar import F
from .contract import Contract
from .risk import DEFAULT_RISK, Risk


def validate_days(days: F, contract: Contract) -> F:
    values = np.asarray(days, dtype=float)
    if (
        values.ndim != 3
        or values.shape[1:] != (contract.sites, 24)
        or not len(values)
        or not np.isfinite(values).all()
        or values.min() < 0
    ):
        raise ValueError("expected finite nonnegative [scenario, site, 24] traces")
    return values


def peak_floor(days: F, contract: Contract, steps: int = 20) -> F:
    """A necessary capacity cut for every contiguous interval, ignoring ramps.

    For each trial ceiling z, C_t is cumulative available energy at t. Feasibility
    requires C_b - C_a >= lower_b - upper_a for *all* a < b. Prefix minima
    reduce the separation check to linear time per scenario. Returning the lower
    endpoint avoids treating a feasible relaxation as a proven lower bound.
    """
    days = validate_days(days, contract)
    lo = days.max((1, 2))
    ceiling = contract.bounds
    hi = (days + contract.uniform).max((1, 2))
    mw = np.asarray(contract.nameplate)
    lower, upper = contract.envelope
    for _ in range(steps):
        mid = (lo + hi) / 2
        free = np.clip(mid[:, None, None] - days, 0, ceiling)
        cumulative = (mw @ free).cumsum(axis=1)
        bound = np.minimum.accumulate(np.pad(upper - cumulative, ((0, 0), (1, 0))), axis=1)[:, :-1]
        possible = (lower - cumulative <= bound + 1e-9).all(axis=1)
        lo = np.where(possible, lo, mid)
        hi = np.where(possible, mid, hi)
    return lo


@dataclass(frozen=True)
class Geometry:
    distance: F
    floor: F
    directed: F


def geometry(days: F, contract: Contract, block: int = 48) -> Geometry:
    """Upper bound sup_x |max(a+x)-max(b+x)|. A metric is not required."""
    if block < 1:
        raise ValueError("invalid chunk size")
    days = validate_days(days, contract)
    floor = peak_floor(days, contract)
    raw = days.reshape(len(days), -1)
    maximum = raw + contract.bounds.reshape(-1)
    directed = np.empty((len(days), len(days)))
    for start in range(0, len(days), block):
        subset = slice(start, start + block)
        # At a winning cell i of a, the competitor b peaks at least at
        # max(b_i + x_i, floor_b). Also x_i <= rack/ramp ceiling_i.
        difference = raw[subset, None, :] - raw[None, :, :]
        other = maximum[subset, None, :] - floor[None, :, None]
        directed[subset] = np.minimum(difference, other).max(-1)
    upper = np.maximum(0, np.maximum(directed, directed.T))
    np.fill_diagonal(upper, 0)
    return Geometry(upper, floor, directed)


def peak_distance(days: F, contract: Contract, block: int = 48) -> F:
    return geometry(days, contract, block).distance


@dataclass(frozen=True)
class Reduction:
    selected: np.ndarray  # input indices, in order of selection
    assignment: np.ndarray  # for each input, index in selected
    weights: F
    distortion: float  # absolute objective error for any single plan
    mean_distance: float
    max_distance: float

    @property
    def regret_bound(self) -> float:
        return 2 * self.distortion


def _greedy(distance: F, budget: int, risk: Risk) -> np.ndarray:
    """Add the medoid that most reduces transported risk. No optimality claim."""
    n = len(distance)
    closest = np.full(n, np.inf)
    picked = []
    for _ in range(budget):
        cost = risk.score(np.minimum(distance, closest[None, :]))
        cost[picked] = np.inf
        j = int(cost.argmin())
        picked.append(j)
        closest = np.minimum(closest, distance[j])
    return np.asarray(picked)


def _compress(
    days: F, budget: int, risk: Risk, criterion: str, seed: int, certified: F
) -> Reduction:
    """All medoids inherit the total probability mass of their assigned days."""
    n = len(days)
    if type(budget) is not int or not 1 <= budget <= n:
        raise ValueError("budget outside the scenario count")
    if criterion == "peak":
        metric = certified
        picked = _greedy(metric, budget, risk)
    elif criterion == "euclidean":
        x = days.reshape(n, -1)
        metric = cdist(x, x)
        picked = _greedy(metric, budget, Risk(tail=0.0))
    elif criterion == "random":
        metric = certified
        picked = np.random.default_rng(seed).choice(n, budget, replace=False)
    else:
        raise ValueError("unknown selection criterion")
    assigned = metric[:, picked].argmin(axis=1)
    assigned[picked] = np.arange(budget)
    weights = np.bincount(assigned, minlength=budget) / n
    error = certified[np.arange(n), picked[assigned]]
    return Reduction(
        picked, assigned, weights, float(risk.score(error)), float(error.mean()), float(error.max())
    )


def reduce(
    days: F,
    contract: Contract,
    budget: int,
    risk: Risk = DEFAULT_RISK,
    criterion: str = "peak",
    seed: int = 0,
) -> Reduction:
    days = validate_days(days, contract)
    return _compress(days, budget, risk, criterion, seed, peak_distance(days, contract))


def posterior_bound(
    method: Reduction, full_cost: float, reduced_dual: float, space: Geometry, risk: Risk
) -> float:
    """A tighter, signed a posteriori regret bound without solving the full LP.

    L_rep - L_original <= directed[rep,original]. Subadditivity then transfers
    the reduced dual lower bound to the original distribution. Ignoring all
    coupling constraints yields an independent floor from per-day peak cuts.
    """
    reps = method.selected[method.assignment]
    difference = space.directed[reps, np.arange(len(reps))]
    lower = max(float(risk.score(space.floor)), reduced_dual - float(risk.score(difference)))
    return max(0.0, full_cost - lower)
