import numpy as np
import pytest

from peaktrellis.contract import campus
from peaktrellis.reduction import geometry, peak_distance, posterior_bound, reduce
from peaktrellis.residuals import Bank, shuffle_cells
from peaktrellis.risk import Risk, mass
from peaktrellis.solver import solve


def test_blackout_missing_days_and_both_scales():
    bank = Bank(2, window=2)
    prior = np.broadcast_to([0.25, 0.5, 0.6, 0.8, 0.9, 1.0, 1.2], (2, 24, 7)).copy()
    bank.issue(8, prior, 6, None)
    prior[:] += 0.1
    bank.issue(9, prior, 7, None)
    with pytest.raises(ValueError):
        bank.draws()
    old = np.ones((2, 24))
    old[0] = 0.5
    bank.issue(10, prior, 8, old)
    assert bank.sources == (8,)
    x = bank.draws()
    np.testing.assert_allclose(x[0, 0], 0.6)
    np.testing.assert_allclose(x[0, 1], 1.1)
    with pytest.raises(ValueError):
        bank.issue(11, prior, 10, old)
    with pytest.raises(ValueError):
        bank.issue(12, prior, 10, old)
    with pytest.raises(ValueError):
        bank.issue(11, prior[..., ::-1], 9, old)
    with pytest.raises(ValueError):
        bank.issue(11, prior, 9, old * -1)
    bank.issue(11, prior, 9, None)
    assert bank.sources == (8,)
    bank.issue(12, prior, 10, old)
    bank.issue(13, prior, 11, old)
    assert bank.sources == (10, 11)
    lo, hi = bank.interval()
    assert np.all(lo <= hi)
    with pytest.raises(ValueError):
        bank.interval(0.0)
    with pytest.raises(ValueError):
        Bank(1, 1)


def test_shuffle_is_a_per_cell_permutation():
    a = np.arange(384).reshape(8, 2, 24)
    b = shuffle_cells(a, 81)
    np.testing.assert_array_equal(a, np.sort(b, axis=0))
    assert not np.array_equal(a, b) and not np.all(b[0] // 48 == b[0, 0, 0] // 48)
    with pytest.raises(ValueError):
        shuffle_cells(a[:1], 0)


def test_fractional_tail():
    losses = np.array([0.0, 1.0, 3.0])
    w = np.array([0.5, 0.4, 0.1])
    assert Risk(0.75, 1.0).score(losses, w) == pytest.approx((0.1 * 3 + 0.15) / 0.25)
    assert Risk(0.99, 1.0).score(losses, w) == pytest.approx(3.0)
    assert Risk(0.2, 0.0).score(losses, w) == pytest.approx(0.7)
    assert Risk(0.0, 1.0).score(losses, w) == pytest.approx(0.7)
    with pytest.raises(ValueError):
        Risk(1.0, 1.0)
    with pytest.raises(ValueError):
        mass(np.zeros(3), 3)
    with pytest.raises(ValueError):
        Risk().score(np.array([np.nan]))


@pytest.mark.parametrize("seed", [5, 10, 11, 34])
def test_pairwise_bound_holds_on_solutions_and_convex_mixtures(seed):
    c = campus(("site1", "site2"))
    rng = np.random.default_rng(seed)
    days = rng.uniform(0.5, 1.0, (8, 2, 24))
    space = geometry(days, c, 3)
    assert np.all(space.distance <= np.max(abs(days[:, None] - days[None, :]), axis=(2, 3)) + 1e-12)
    plans = [solve(d[None], c).plan for d in days]
    for x in [*plans, c.uniform, *[p * 0.5 + c.uniform * 0.5 for p in plans]]:
        values = (days + x).max((1, 2))
        assert np.all(space.floor <= values + 1e-7)
        assert np.all(values[:, None] - values[None, :] <= space.directed + 1e-7)
        assert np.all(abs(values[:, None] - values[None, :]) <= space.distance + 1e-7)


@pytest.mark.parametrize("method", ["peak", "random", "euclidean"])
def test_transport_to_weighted_medoids_and_optimizer_gap(method):
    c = campus(("A", "B", "C"))
    risk = Risk(alpha=0.77)
    days = np.random.default_rng(17).uniform(0.55, 1.0, (17, 3, 24))
    rep = reduce(days, c, 4, risk, method, 3)
    assert rep.weights.sum() == pytest.approx(1.0) and rep.weights.min() > 0
    assert len(set(rep.selected)) == 4
    short = solve(days[rep.selected], c, risk, rep.weights)
    reference = solve(days, c, risk)
    for plan in (short.plan, reference.plan, c.uniform):
        error = risk.objective(days, plan) - risk.objective(days[rep.selected], plan, rep.weights)
        assert abs(error) <= rep.distortion + 1e-8
    cost = risk.objective(days, short.plan)
    bound = posterior_bound(rep, cost, short.certificate.dual, geometry(days, c), risk)
    assert -1e-7 <= cost - reference.objective <= bound + 1e-7
    assert bound <= rep.regret_bound + 1e-6


def test_exact_budget_duplicate_days_and_dominated_cells():
    c = campus(("one",))
    x = np.full((5, 1, 24), 0.4)
    x[:, 0, 5] = 1.1
    x[:, 0, 7] = np.arange(5) / 10
    assert peak_distance(x, c).max() == 0.0
    result = reduce(x, c, 5)
    assert len(set(result.selected)) == 5 and result.distortion == 0
    assert np.allclose(result.weights, 0.2)
    with pytest.raises(ValueError):
        reduce(x, c, 6)
    with pytest.raises(ValueError):
        reduce(x, c, 3, criterion="none")
    with pytest.raises(ValueError):
        geometry(x, c, block=0)
    with pytest.raises(ValueError):
        peak_distance(-x, c)
