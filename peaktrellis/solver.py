"""Sparse deterministic equivalent, row generation and an independent KKT audit."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.optimize import OptimizeWarning, linprog

from .calendar import F
from .contract import Contract
from .reduction import validate_days
from .risk import DEFAULT_RISK, Risk, mass


class SolveError(RuntimeError):
    """A certified decision was not available."""


@dataclass(frozen=True)
class Certificate:
    primal: float
    dual: float
    dual_gap: float
    feasibility: float
    stationarity: float
    complementarity: float
    sign: float
    repricing: float
    max_cut: float
    rows: int
    possible_rows: int
    rounds: int
    elapsed_ms: float

    @property
    def worst(self) -> float:
        return max(
            self.dual_gap,
            self.feasibility,
            self.stationarity,
            self.complementarity,
            self.sign,
            self.repricing,
            self.max_cut,
        )


@dataclass(frozen=True)
class Solution:
    plan: F
    objective: float
    certificate: Certificate | None
    status: str = "optimal"


@dataclass(frozen=True)
class _Structure:
    a: sparse.csr_matrix
    b: F
    equality: sparse.csr_matrix
    rhs: F
    upper: F


@lru_cache(maxsize=16)
def _template(contract: Contract) -> _Structure:
    r = contract.sites
    v = 25 * r
    # Row-major site x hour. Include both the initial and final transition to zero.
    eye = np.eye(24)
    diff = np.diff(np.vstack((np.zeros(24), eye, np.zeros(24))), axis=0)
    rate = sparse.kron(sparse.eye(r), diff, format="csr")
    variation = sparse.eye(v, format="csr")
    energy = np.hstack([p * np.tril(np.ones((24, 24))) for p in contract.nameplate])
    deadlines = sparse.csr_matrix(energy[:-1])
    z = sparse.csr_matrix((23, v))
    a = sparse.bmat(
        [[rate, -variation], [-rate, -variation], [deadlines, z], [-deadlines, z]], format="csr"
    )
    low, high = contract.envelope
    b = np.r_[np.zeros(v * 2), high[:-1], -low[:-1]]
    equality = sparse.csr_matrix(np.r_[energy[-1], np.zeros(v)][None, :])
    upper = np.r_[contract.bounds.ravel(), np.repeat(contract.ramp, 25)]
    return _Structure(a, b, equality, np.array([contract.energy]), upper)


@dataclass(frozen=True)
class _Program:
    c: F
    a: sparse.csr_matrix
    b: F
    eq: sparse.csr_matrix
    rhs: F
    upper: F
    first_peak: int


def _compile(flat: F, contract: Contract, w: F, risk: Risk, active: np.ndarray) -> _Program:
    """Variables ordered as x, |delta x|, scenario peaks, VaR threshold, excess."""
    k, n = flat.shape
    fixed = _template(contract)
    j = fixed.a.shape[1]
    total = j + 2 * k + 1
    c = np.r_[
        np.zeros(n),
        np.full(j - n, risk.smooth / (j - n)),
        (1 - risk.tail) * w,
        risk.tail,
        risk.tail * w / (1 - risk.alpha),
    ]
    upper = np.r_[fixed.upper, np.full(2 * k + 1, np.inf)]
    # peak_s - eta - u_s <= 0
    tail = sparse.hstack(
        (sparse.csr_matrix((k, j)), sparse.eye(k), -np.ones((k, 1)), -sparse.eye(k)), format="csr"
    )
    s, cell = np.nonzero(active)
    row = np.arange(len(s))
    ones = np.ones(len(s))
    # x_i - peak_s <= -load_{s,i}
    peaks = sparse.coo_matrix(
        (np.r_[ones, -ones], (np.r_[row, row], np.r_[cell, j + s])), shape=(len(s), total)
    )

    def pad(matrix):
        return sparse.hstack(
            (matrix, sparse.csr_matrix((matrix.shape[0], total - j))), format="csr"
        )

    a = sparse.vstack((pad(fixed.a), tail, peaks), format="csr")
    b = np.r_[fixed.b, np.zeros(k), -flat[s, cell]]
    return _Program(c, a, b, pad(fixed.equality), fixed.rhs, upper, j)


def _optimize(p: _Program):
    bounds = np.column_stack((np.zeros_like(p.upper), p.upper))
    with warnings.catch_warnings():
        # HiGHS options are forwarded by SciPy even if not listed in its own wrapper.
        warnings.filterwarnings(
            "ignore", category=OptimizeWarning, message="Unrecognized options.*threads.*"
        )
        result = linprog(
            p.c,
            A_ub=p.a,
            b_ub=p.b,
            A_eq=p.eq,
            b_eq=p.rhs,
            bounds=bounds,
            method="highs-ds",
            options={
                "threads": 1,
                "dual_feasibility_tolerance": 1e-8,
                "primal_feasibility_tolerance": 1e-8,
            },
        )
    if not result.success or not np.isfinite(result.x).all():
        raise SolveError(f"linear optimizer status {result.status}: {result.message}")
    return result


def _check(
    p: _Program,
    result,
    decision_cost: float,
    violation: float,
    cut: float,
    rows: int,
    possible: int,
    passes: int,
    start: float,
) -> Certificate:
    """HiGHS reports value derivatives wrt RHS, i.e. nonpositive <= multipliers."""
    x = result.x
    y = result.ineqlin.marginals
    z = result.eqlin.marginals
    lo = result.lower.marginals
    hi = result.upper.marginals
    bounded = np.isfinite(p.upper)
    slack = p.b - p.a @ x
    dual = float(p.b @ y + p.rhs @ z + p.upper[bounded] @ hi[bounded])
    primal = float(p.c @ x)
    residual = p.c - p.a.T @ y - p.eq.T @ z - lo - hi
    complement = max(
        np.abs(y * slack).max(),
        np.abs(lo * x).max(),
        np.abs(hi[bounded] * (p.upper[bounded] - x[bounded])).max(),
    )
    sign = max(0.0, y.max(), -lo.min(), hi.max(), np.abs(hi[~bounded]).max(initial=0.0))
    feasible = max(
        0.0, violation, -slack.min(), np.abs(p.eq @ x - p.rhs).max(), -x.min(), (x - p.upper).max()
    )
    numbers = np.array(
        [primal, dual, feasible, complement, sign, np.abs(residual).max(), cut, decision_cost]
    )
    if not np.isfinite(numbers).all():
        raise SolveError("non-finite certificate")
    return Certificate(
        primal,
        dual,
        abs(primal - dual),
        float(feasible),
        float(np.abs(residual).max()),
        float(complement),
        float(sign),
        abs(primal - decision_cost),
        max(0.0, float(cut)),
        rows,
        possible,
        passes,
        (perf_counter() - start) * 1000,
    )


def solve(
    scenarios: F,
    contract: Contract,
    risk: Risk = DEFAULT_RISK,
    weights: F | None = None,
    mode: str = "screen",
    tolerance: float = 2e-6,
) -> Solution:
    """Solve and reprice on *every* input scenario.

    screen removes rows dominated by a scenario's immutable base peak.
    cuts adds all currently violated peak inequalities from the full cube.
    dense is the unscreened deterministic equivalent used as a test oracle.
    """
    start = perf_counter()
    days = validate_days(scenarios, contract)
    k = len(days)
    if not 1e-8 <= tolerance <= 1e-4:
        raise ValueError("invalid audit tolerance")
    w = mass(np.ones(k) if weights is None else weights, k)
    flat = days.reshape(k, -1)
    if mode == "dense":
        active = np.ones_like(flat, dtype=bool)
    elif mode == "screen":
        active = flat + contract.bounds.ravel() >= flat.max(1, keepdims=True) - 1e-12
    elif mode == "cuts":
        active = np.zeros_like(flat, dtype=bool)
        active[np.arange(k), flat.argmax(1)] = True
    else:
        raise ValueError("expected dense, screen or cuts")
    for passes in range(1, flat.size + 2):
        problem = _compile(flat, contract, w, risk, active)
        result = _optimize(problem)
        plan = result.x[: flat.shape[1]].reshape(contract.sites, 24).copy()
        peaks = result.x[problem.first_peak : problem.first_peak + k]
        violations = flat + plan.ravel() - peaks[:, None]
        extra = (violations > 1e-8) & ~active
        if mode == "cuts" and extra.any():
            active |= extra
            continue
        objective = risk.objective(days, plan, w)
        certificate = _check(
            problem,
            result,
            objective,
            contract.violation(plan),
            violations.max(),
            int(active.sum()),
            flat.size,
            passes,
            start,
        )
        if certificate.worst > tolerance:
            raise SolveError(f"certificate failed: {certificate}")
        return Solution(plan, objective, certificate)
    raise SolveError("constraint generation did not terminate")


def safe_plan(
    scenarios: F, contract: Contract, risk: Risk = DEFAULT_RISK, weights: F | None = None
) -> Solution:
    """An explicit, feasible fallback for solver failure. Invalid inputs still raise."""
    try:
        return solve(scenarios, contract, risk, weights)
    except SolveError:
        plan = contract.uniform
        return Solution(plan, risk.objective(scenarios, plan, weights), None, "uniform_fallback")
