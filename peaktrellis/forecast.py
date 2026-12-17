"""A batch of issue-time forecasts. Realized outcomes are carried separately."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

from .calendar import F, Panel
from .design import Design, Ridge
from .dispatch import DIRECT
from .foundation import LEVELS
from .training import VARIANTS, fit_variant, predict


@dataclass(frozen=True)
class Forecasts:
    origin: date
    sites: tuple[str, ...]
    days: np.ndarray
    point: dict[str, F]
    quantiles: dict[str, F]

    def __post_init__(self):
        if (
            not len(self.days)
            or np.any(np.diff(self.days) != 1)
            or len(self.sites) != len(set(self.sites))
            or not self.sites
        ):
            raise ValueError("forecast issues must be contiguous")
        if not set(DIRECT) <= self.point.keys() or "graph" not in self.quantiles:
            raise ValueError("missing reference forecasts")
        shape = (len(self.days), len(self.sites), 24)
        for name, p in self.point.items():
            if p.shape != shape or not np.isfinite(p).all() or np.any(p < 0):
                raise ValueError(f"bad point panel for {name}")
        for name, q in self.quantiles.items():
            if (
                q.shape != (*shape, len(LEVELS))
                or not np.isfinite(q).all()
                or np.any(np.diff(q, axis=-1) < 0)
                or name not in self.point
                or not np.array_equal(q[..., 3], self.point[name])
            ):
                raise ValueError(f"bad quantile panel for {name}")

    def points(self, i: int) -> dict[str, F]:
        return {k: self.point[k][i] for k in DIRECT}


@dataclass(frozen=True)
class Outcomes:
    load: F
    observed: np.ndarray

    def __post_init__(self):
        if (
            self.load.ndim != 3
            or self.observed.shape != (len(self.load),)
            or self.observed.dtype != np.bool_
            or not np.isfinite(self.load[self.observed]).all()
            or np.any(self.load[self.observed] <= 0)
        ):
            raise ValueError("invalid scoring labels")


def assemble(panel: Panel, data: Design, weights: Path) -> tuple[Forecasts, Outcomes]:
    ids = data.deploy
    q = {"chronos": data.prior[ids]}
    for name in VARIANTS:
        model = fit_variant(weights, data, name)
        q[name] = predict(model, data, ids)
    points = {"weekly": data.weekly[ids], "ridge": Ridge.fit(data).predict(data)[ids]}
    points.update({k: v[..., 3] for k, v in q.items()})
    forecasts = Forecasts(panel.origin, data.locations, data.days[ids], points, q)
    return forecasts, Outcomes(data.target[ids].astype(float), data.valid[ids])
