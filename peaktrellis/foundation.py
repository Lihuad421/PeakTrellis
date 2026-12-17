"""Chronos-2 adapter. Never mix labels, future contexts, or distinct issue days."""

from __future__ import annotations

import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Protocol

import numpy as np

from .atomic import restore, save, signature
from .calendar import CONTEXT, LAG, F, Panel
from .sources import MODEL, REV, verify

LEVELS = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
PAST_DAYS = 28


class Pipeline(Protocol):
    def predict_quantiles(self, inputs, **options): ...


def contexts(panel: Panel, days: np.ndarray) -> F:
    batch = [panel.history(int(d), PAST_DAYS)[0].transpose(1, 0, 2) for d in days]
    return np.ascontiguousarray(
        np.stack(batch).reshape(len(days), len(panel.sites), -1), dtype=np.float32
    )


def predict(pipe: Pipeline, inputs: F) -> F:
    import torch

    if inputs.ndim != 3 or inputs.shape[-1] != PAST_DAYS * 24 or not np.isfinite(inputs).all():
        raise ValueError("expected complete hourly contexts")
    n, regions, _ = inputs.shape
    horizon = 24 * (LAG + 1)
    with torch.inference_mode():
        quantiles, _ = pipe.predict_quantiles(
            inputs=torch.as_tensor(inputs),
            prediction_length=horizon,
            quantile_levels=list(LEVELS),
            batch_size=n * regions,
            cross_learning=False,
        )
        raw = torch.stack(quantiles).float().cpu().numpy()
    if raw.shape != (n, regions, horizon, len(LEVELS)) or not np.isfinite(raw).all():
        raise ValueError("foundation model returned invalid shape or values")
    # Rearrangement enforces monotonicity. Discard the first, unobserved day.
    return np.sort(raw[:, :, -24:, :], axis=-1)


def load(folders: Path) -> Pipeline:
    from chronos import Chronos2Pipeline

    for src in MODEL:
        verify(folders / src.name, src)
    path = str((folders / "chronos-2").resolve())
    return Chronos2Pipeline.from_pretrained(
        path, device_map="cpu", local_files_only=True, trust_remote_code=False
    )


def identity(panel: Panel) -> dict:
    return {
        "format": 1,
        "revision": REV,
        "days": PAST_DAYS,
        "lag": LAG,
        "sites": list(panel.sites),
        "origin": panel.origin.isoformat(),
        "levels": list(LEVELS),
        "cross_learning": False,
        "source": signature({}, panel.load, panel.observed),
    }


def materialize(panel: Panel, folder: Path, out: Path, block: int = 12) -> F:
    """Each batch commits independently. Retrying a failed run costs at most one batch."""
    if not 1 <= block <= 128:
        raise ValueError("batch must be between 1 and 128 days")
    recipe = identity(panel)
    if (out / "base.npz").is_file():
        return restore(out / "base.npz", recipe)["forecast"]
    try:
        settings = {k: version(k) for k in ("torch", "chronos-forecasting", "transformers")}
    except PackageNotFoundError as exc:
        raise RuntimeError(
            "Install the forecast dependencies with pip install '.[foundation]'"
        ) from exc
    settings["batch"] = block
    pipeline = None
    days = np.arange(CONTEXT + LAG, len(panel.load))
    chunks = []
    start = time.perf_counter()
    for offset in range(0, len(days), block):
        dates = days[offset : offset + block]
        spec = {**recipe, "settings": settings, "rows": dates.tolist()}
        target = out / "blocks" / f"{offset:04d}.npz"
        if target.is_file():
            current = restore(target, spec)["forecast"]
        else:
            if pipeline is None:
                pipeline = load(folder)
            x = contexts(panel, dates)
            current = predict(pipeline, x)
            # Test the isolation boundary with the first context alone. A later
            # member of a minibatch must not silently become a future covariate.
            if offset == 0 and len(dates) > 1:
                check = predict(pipeline, x[:1])
                np.testing.assert_allclose(current[:1], check, rtol=3e-4, atol=0.5)
            save(target, spec, forecast=current)
        chunks.append(current)
        if offset % (block * 8) == 0 or offset + block >= len(days):
            elapsed = time.perf_counter() - start
            print(f"{offset + len(dates)} / {len(days)} days in {elapsed:.1f}s", flush=True)
    result = np.concatenate(chunks)
    save(out / "base.npz", recipe, forecast=result)
    return result
