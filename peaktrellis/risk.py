"""Upper-tail risk primitives, including fractional mass at the quantile."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .calendar import F


def mass(weights: F, n: int) -> F:
    w = np.asarray(weights, dtype=float)
    if (
        w.shape != (n,)
        or n < 1
        or not np.isfinite(w).all()
        or w.min() < 0
        or not 0 < w.sum() < np.inf
    ):
        raise ValueError("expected a nonzero finite probability vector")
    return w / w.sum()


@dataclass(frozen=True, slots=True)
class Risk:
    alpha: float = 0.8
    tail: float = 0.7
    smooth: float = 0.04

    def __post_init__(self):
        if not 0 <= self.alpha <= 0.9999 or not 0 <= self.tail <= 1 or not 0 <= self.smooth <= 1:
            raise ValueError("invalid CVaR parameters or variation penalty")

    def score(self, loss: F, weights: F | None = None) -> F:
        """The final axis enumerates scenarios. All earlier dimensions are batched."""
        values = np.asarray(loss, dtype=float)
        if values.ndim < 1 or not values.shape[-1] or not np.isfinite(values).all():
            raise ValueError("expected a nonempty finite loss vector")
        n = values.shape[-1]
        w = mass(np.ones(n) if weights is None else weights, n)
        order = np.argsort(-values, axis=-1)
        sorted_mass = w[order]
        before = sorted_mass.cumsum(axis=-1) - sorted_mass
        take = np.clip(1 - self.alpha - before, 0, sorted_mass)
        cvar = (np.take_along_axis(values, order, -1) * take).sum(-1) / (1 - self.alpha)
        return (1 - self.tail) * (values * w).sum(-1) + self.tail * cvar

    def variation(self, x: F) -> float:
        return float(np.abs(np.diff(x, axis=1, prepend=0.0, append=0.0)).mean())

    def objective(self, scenarios: F, plan: F, weights: F | None = None) -> float:
        losses = (scenarios + plan).max(axis=(1, 2))
        return float(self.score(losses, weights)) + self.smooth * self.variation(plan)


DEFAULT_RISK = Risk()
