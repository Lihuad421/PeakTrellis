import json
from dataclasses import replace

import numpy as np
import pytest

from peaktrellis import solver
from peaktrellis.contract import Batch, Contract, campus
from peaktrellis.exhibit import toy
from peaktrellis.planner import Request, plan, verify
from peaktrellis.risk import Risk
from peaktrellis.solver import SolveError, safe_plan, solve


@pytest.mark.parametrize(
    "windows",
    [
        ((0, 6, 5.0), (4, 10, 7.0), (8, 24, 3.0)),
        ((0, 18, 10.0), (1, 12, 10.0)),
        ((1, 24, 20.0),),
    ],
)
def test_reject_contract_without_uniform_witness_or_agreeable_deadlines(windows):
    with pytest.raises(ValueError):
        Contract(("s",), (12.0,), (0.15,), (0.09,), tuple(Batch(*x) for x in windows))


def test_contract_integrity():
    c = campus(("A", "B"))
    assert c.violation(c.uniform) < 1e-9
    assert c.violation(np.zeros((2, 2))) == np.inf
    assert c.violation(np.full_like(c.uniform, np.nan)) == np.inf
    with pytest.raises(ValueError):
        c.allocate(c.uniform * 1.1)
    with pytest.raises(ValueError):
        Batch(4, 4, 3.0)
    with pytest.raises(ValueError):
        replace(c, rack=(0.0, 0.1))
    with pytest.raises(ValueError):
        campus(("A", "A"))


@pytest.mark.parametrize("seed", [0, 1, 17])
@pytest.mark.parametrize(
    "risk", [Risk(), Risk(alpha=0, tail=1, smooth=0), Risk(tail=0.0), Risk(0.97, 1.0)]
)
def test_three_formulations_and_fifo_witness(seed, risk):
    c = campus(("A", "B"))
    rng = np.random.default_rng(seed)
    draws = rng.uniform(0.5, 0.95, (9, c.sites, 24))
    w = rng.uniform(0, 1, 9)
    w[0] = 0.0
    results = [solve(draws, c, risk, w, mode=mode) for mode in ("dense", "screen", "cuts")]
    for sol in results:
        assert sol.objective == pytest.approx(results[0].objective, abs=1e-7)
        assert sol.objective <= risk.objective(draws, c.uniform, w) + 1e-7
        assert sol.certificate.worst < 2e-6
        assert sol.certificate.rows <= sol.certificate.possible_rows
        jobs = c.allocate(sol.plan)
        np.testing.assert_allclose(
            jobs.sum(0), sol.plan * np.array(c.nameplate)[:, None], atol=1e-6
        )
        for allocation, job in zip(jobs, c.jobs, strict=True):
            assert allocation.sum() == pytest.approx(job.energy)
            assert np.abs(allocation[:, : job.release]).sum() == 0.0
            assert np.abs(allocation[:, job.due :]).sum() == 0.0


def test_flat_day_has_known_solution():
    req = toy(n=6)
    c = req.contract
    risk = Risk(smooth=0.0)
    days = np.full_like(req.days, 0.77)
    sol = solve(days, c, risk)
    assert sol.objective == pytest.approx(0.77 + 0.068)
    np.testing.assert_allclose(sol.plan, c.uniform, atol=1e-7)


def test_bad_numerics_fail_closed(monkeypatch):
    req = toy(n=6)
    original = solver._optimize

    def corrupt(p):
        result = original(p)
        result.ineqlin.marginals[0] += 2
        return result

    monkeypatch.setattr(solver, "_optimize", corrupt)
    with pytest.raises(SolveError):
        solve(req.days, req.contract)
    fallback = safe_plan(req.days, req.contract)
    assert fallback.certificate is None and fallback.status == "uniform_fallback"
    assert plan(req).route == "fallback"
    with pytest.raises(ValueError):
        safe_plan(-req.days, req.contract)


def test_saved_plan_verification_and_tamper_detection(tmp_path):
    req = replace(toy(7, 12), max_regret=1.0, budget=3)
    req.export(tmp_path / "input.json")
    assert Request.read(tmp_path / "input.json").fingerprint() == req.fingerprint()
    solution = plan(req)
    assert solution.route == "compact"
    path = tmp_path / "decision.json"
    solution.export(req, path)
    assert verify(req, path)["within_tolerance"]
    with pytest.raises(ValueError):
        verify(replace(req, budget=2), path)
    payload = json.loads(path.read_text())
    for k, value in [
        ("route", "bad"),
        ("objective", 0.0),
        ("allocation_mwh", []),
        ("compact_bound", -1.0),
    ]:
        path.write_text(json.dumps({**payload, k: value}))
        with pytest.raises(ValueError):
            verify(req, path)
    strict = replace(req, max_regret=0)
    assert plan(strict).route == "full"


def test_invalid_solver_arguments():
    req = toy(n=6)
    with pytest.raises(ValueError):
        solve(req.days, req.contract, mode="foo")
    with pytest.raises(ValueError):
        solve(req.days, req.contract, tolerance=1.0)
    with pytest.raises(ValueError):
        solve(req.days, req.contract, weights=np.ones(9))
    with pytest.raises(ValueError):
        replace(req, budget=9)
    with pytest.raises(ValueError):
        toy(n=1)
