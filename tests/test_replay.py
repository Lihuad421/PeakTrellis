import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest

from peaktrellis import cli, sources
from peaktrellis.contract import campus
from peaktrellis.dispatch import Settings, propose
from peaktrellis.forecast import Forecasts, Outcomes
from peaktrellis.replay import run, stream
from peaktrellis.report import audit, blocks


@pytest.fixture
def data(design, panel):
    ids = design.deploy
    point = design.prior[ids, ..., 3]
    f = Forecasts(
        panel.origin,
        panel.sites,
        design.days[ids],
        {"weekly": design.weekly[ids], "ridge": point, "chronos": point, "graph": point},
        {"chronos": design.prior[ids], "graph": design.prior[ids]},
    )
    labels = Outcomes(design.target[ids], design.valid[ids])
    return f, labels, panel.day(104), campus(panel.sites), Settings(window=6, budget=3)


def test_no_lookahead_for_the_actual_schedule(data):
    f, labels, start, contract, settings = data
    issued = next(stream(f, labels, start, settings))
    other = labels.load.copy()
    other[issued.index - 1 :] *= 17
    edited = next(stream(f, replace(labels, load=other), start, settings))
    assert max(issued.sources) == issued.day - 2
    np.testing.assert_array_equal(edited.draws, issued.draws)

    def decision(item):
        return propose(item.draws, f.points(item.index), contract, settings, item.day)

    left, right = decision(issued), decision(edited)
    for name in left:
        np.testing.assert_array_equal(left[name].result.plan, right[name].result.plan)


def test_replay_resume_missing_and_corrupt_artifact(tmp_path, data):
    f, labels, start, c, s = data

    def go():
        return run(f, labels, c, s, start, tmp_path)

    result = go()
    assert result["days"] == 3 and len(result["missing"]) == 1
    assert audit(tmp_path) == result and go() == result
    with pytest.raises(ValueError):
        run(f, labels, c, replace(s, seed=1), start, tmp_path)
    path = next((tmp_path / "days").glob("*.json"))
    raw = json.loads(path.read_text())
    raw["data"]["scores"][0]["cost"] = 2
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        go()
    path = tmp_path / "summary.json"
    path.write_text("{}")
    with pytest.raises(ValueError):
        audit(tmp_path)


def test_reject_invalid_stream_and_tables(data):
    f, labels, start, c, s = data
    with pytest.raises(ValueError):
        next(stream(f, labels, start, Settings()))
    with pytest.raises(ValueError):
        replace(f, days=f.days * 2)
    with pytest.raises(ValueError):
        replace(f, quantiles={})
    with pytest.raises(ValueError):
        replace(f, point={**f.point, "wrong": -labels.load})
    with pytest.raises(ValueError):
        replace(f, quantiles={"graph": f.quantiles["graph"][..., ::-1]})
    with pytest.raises(ValueError):
        replace(labels, observed=np.ones(7))
    with pytest.raises(ValueError):
        Settings(window=1)
    with pytest.raises(ValueError):
        blocks(0)
    with pytest.raises(ValueError):
        propose(labels.load, {}, c, s, 0)
    sample = blocks(30, span=7, draws=50)
    assert sample.shape == (50, 30)
    assert np.all(np.diff(sample[:, :7], axis=1) % 30 == 1)


def test_demo_cli_and_constrained_replay(tmp_path, capsys):
    cli.main(["demo", "--scenarios", "6", "--out", str(tmp_path)])
    page = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "/*BANK*/" not in page and "Synthetic campus" in page
    request = str(tmp_path / "request.json")
    path = str(tmp_path / "decision2.json")
    cli.main(["plan", request, "--out", path])
    cli.main(["verify", request, path])
    cli.main(["view", request, "--out", str(tmp_path / "other.html")])
    assert "within_tolerance" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["--threads", "0", "demo"])
    with pytest.raises(SystemExit):
        cli.main(["demo", "--scenarios", "0"])


class Fake:
    def __init__(self, data, ok=True):
        self.data = data
        self.status_code = 206 if ok else 200
        self.headers = {"Content-Range": f"bytes 0-{len(data) - 1}/{len(data)}"}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass

    def raise_for_status(self):
        pass

    def iter_content(self, n):
        yield self.data


def test_fetch_requires_digest(tmp_path, monkeypatch):
    raw = b"test-source"
    src = sources.Source(
        "cache/test", "https://example.invalid/test", len(raw), hashlib.sha256(raw).hexdigest()
    )
    monkeypatch.setattr(sources.requests, "get", lambda *a, **kw: Fake(raw))
    path = sources.collect(tmp_path, src)
    assert path.read_bytes() == raw
    assert sources.collect(tmp_path, src) == path
    path.write_bytes(b"bad")
    with pytest.raises(ValueError):
        sources.collect(tmp_path, src)
    monkeypatch.setattr(sources.requests, "get", lambda *a, **kw: Fake(raw, False))
    with pytest.raises(ValueError):
        sources.collect(tmp_path, replace(src, name="bad", sha256="0" * 64))
    assert not (tmp_path / "bad").exists()
