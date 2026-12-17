from dataclasses import replace

import numpy as np
import pytest
import torch

from peaktrellis import atomic, foundation
from peaktrellis.calendar import Panel, fill_past
from peaktrellis.design import Ridge, prepare
from peaktrellis.network import GraphBlock, ModelSpec, Trellis, recenter
from peaktrellis.training import Recipe, fit_variant, predict, restore, train


def test_calendar_imputes_only_from_past(panel):
    raw = panel.load[:, 0].reshape(-1, 1).copy()
    raw[2, 0] = raw[170, 0] = np.nan
    fixed = fill_past(raw)
    assert fixed[2, 0] == fixed[170, 0] == raw[1, 0]
    raw[0, 0] = np.nan
    with pytest.raises(ValueError):
        fill_past(raw)
    with pytest.raises(ValueError):
        fill_past(raw[:, 0])
    assert panel.history(57)[0][-1, 0, 0] == panel.load[55, 0, 0]
    assert panel.targets(panel.day(103), panel.day(108)).tolist() == [103, 104, 105, 106]
    with pytest.raises(ValueError):
        panel.history(5)
    with pytest.raises(ValueError):
        panel.targets(panel.day(23), panel.day(90))
    with pytest.raises(ValueError):
        Panel(panel.load, panel.observed, ("A", "A", "B"), panel.origin)


def test_change_future_and_blackout_has_no_effect(panel, prior, design):
    day = 93
    future = panel.load.copy()
    future[day - 1 :] *= 50
    altered = replace(panel, load=future)
    alt = prepare(altered, prior, 82)
    mask = design.days <= day
    np.testing.assert_array_equal(design.scale, alt.scale)
    np.testing.assert_array_equal(design.inputs()[mask], alt.inputs()[mask])
    a = Ridge.fit(design)
    b = Ridge.fit(alt)
    np.testing.assert_array_equal(a.predict(design)[mask], b.predict(alt)[mask])
    assert design.days[design.train][-1] == 81
    assert design.days[design.deploy][0] == 83
    assert not np.array_equal(design.target[mask], alt.target[mask])
    x = foundation.contexts(altered, np.array([day]))
    np.testing.assert_array_equal(x, foundation.contexts(panel, np.array([day])))
    assert x.shape == (1, 3, 672)


def test_reject_misaligned_quantiles(panel, prior, design):
    with pytest.raises(ValueError):
        prepare(panel, prior[:-1], 82)
    with pytest.raises(ValueError):
        prepare(panel, prior[..., ::-1], 82)
    with pytest.raises(ValueError):
        prepare(panel, prior, 108)
    with pytest.raises(ValueError):
        Ridge.fit(design, l2=-1)


class DummyPipeline:
    def predict_quantiles(self, inputs, **options):
        n, r, _ = inputs.shape
        assert options["cross_learning"] is False and options["batch_size"] == n * r
        assert options["prediction_length"] == 48
        raw = torch.arange(48.0)[:, None] + torch.arange(7.0).flip(0)
        return list(raw.expand(n, r, 48, 7)), None


def test_foundation_rearrangement_and_resumable_cache(tmp_path, monkeypatch, panel):
    calls = []

    def fake(folder):
        calls.append(folder)
        return DummyPipeline()

    monkeypatch.setattr(foundation, "load", fake)
    monkeypatch.setattr(foundation, "version", lambda name: f"dummy-{name}")
    out = tmp_path / "cache"
    x = foundation.materialize(panel, tmp_path, out, block=8)
    assert x.shape == (51, 3, 24, 7) and x[0, 0, 0, 0] == 24 and x[-1, -1, -1, -1] == 53
    (out / "base.npz").unlink()
    y = foundation.materialize(panel, tmp_path, out, block=8)
    np.testing.assert_array_equal(x, y)
    foundation.materialize(panel, tmp_path, out, block=8)
    assert len(calls) == 1
    with pytest.raises(ValueError):
        foundation.materialize(replace(panel, load=panel.load + 1), tmp_path, out)
    with pytest.raises(ValueError):
        foundation.predict(DummyPipeline(), np.ones((2, 23)))
    with pytest.raises(ValueError):
        foundation.materialize(panel, tmp_path, out, block=0)


def test_missing_foundation_extra(tmp_path, monkeypatch, panel):
    def missing(name):
        raise foundation.PackageNotFoundError(name)

    monkeypatch.setattr(foundation, "version", missing)
    with pytest.raises(RuntimeError, match=r"\[foundation\]"):
        foundation.materialize(panel, tmp_path, tmp_path / "cache")


def test_atomic_caches(tmp_path):
    dest = tmp_path / "a.npz"
    atomic.save(dest, {"type": "ok"}, x=np.arange(5))
    with pytest.raises(KeyboardInterrupt), atomic.transaction(dest) as tmp:
        tmp.write_bytes(b"broken")
        raise KeyboardInterrupt
    np.testing.assert_equal(atomic.restore(dest, {"type": "ok"})["x"], np.arange(5))
    with np.load(dest) as original:
        items = dict(original)
    items["x"][2] = 22
    np.savez(dest, **items)
    with pytest.raises(ValueError):
        atomic.restore(dest, {"type": "ok"})
    with pytest.raises(TypeError):
        atomic.signature({}, np.array([None]))


def test_median_reanchoring_is_monotone_and_differentiable():
    p = torch.linspace(0.5, 1.0, 7).expand(8, 7)
    torch.testing.assert_close(recenter(p, torch.zeros_like(p)), p)
    raw = torch.randn_like(p, requires_grad=True)
    out = recenter(p, raw)
    assert out.diff(dim=-1).min() >= 0
    out.sum().backward()
    assert torch.isfinite(raw.grad).all()
    with pytest.raises(ValueError):
        ModelSpec(3, 4, width=15)
    with pytest.raises(ValueError):
        Trellis(ModelSpec(3, 4))(raw, p)


@pytest.mark.parametrize("exchange", [True, False])
def test_no_cross_day_mixing_and_local_ablation(exchange):
    layer = GraphBlock(ModelSpec(3, 4, width=8, blocks=1, exchange=exchange), 1)
    x = torch.randn(2, 3, 24, 8)
    y = layer(x)
    x[0, 0, :, 0] += 5.0
    alt = layer(x)
    torch.testing.assert_close(y[1], alt[1], rtol=0, atol=0)
    assert torch.equal(y[0, 1], alt[0, 1]) is (not exchange)


def test_checkpoint_matches_training_rows_only(tmp_path, design):
    recipe = Recipe(epochs=2, width=8, batch=8, blocks=1)
    model = fit_variant(tmp_path, design, "graph", recipe)
    saved = predict(model, design, design.deploy, batch=5)
    assert (np.diff(saved, axis=-1) >= 0).all()
    target = design.target.copy()
    target[design.deploy] += 3
    alt = replace(design, target=target)
    m = fit_variant(tmp_path, alt, "graph", recipe)
    np.testing.assert_equal(saved, predict(m, alt, alt.deploy, batch=5))
    target[design.train[0]] += 1.0
    with pytest.raises(ValueError):
        restore(tmp_path / "graph.safetensors", alt, recipe)
    with pytest.raises(ValueError):
        predict(model, design, np.array([-1]))
    with pytest.raises(ValueError):
        fit_variant(tmp_path, design, "bad")
    with pytest.raises(ValueError):
        Recipe(epochs=0)


def test_fit_repeatability(design):
    config = Recipe(epochs=1, width=8, batch=12, blocks=1)
    a, log = train(design, config, False)
    b, other = train(design, config, False)
    assert log == other
    assert all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters(), strict=True))
