"""Delayed residual transport. A day is an indivisible multivariate sample."""

from __future__ import annotations

from collections import deque

import numpy as np

from .calendar import LAG, F
from .foundation import LEVELS


def _sides(q: F, floor: float) -> tuple[F, F, F]:
    m = q[..., 3]
    return m, np.maximum(m - q[..., 1], floor), np.maximum(q[..., 5] - m, floor)


class Bank:
    """A chronological queue with explicit missing-day and blackout handling.

    At D, supply the label for D-2 only. Record D's prior after settling D-2.
    A missing label is skipped, never converted to a residual of zero.
    """

    def __init__(self, sites: int, window: int = 84, floor: float = 0.012):
        if sites < 1 or not 2 <= window <= 4096 or not 0 < floor < 1:
            raise ValueError("invalid calibration bank")
        self.shape = (sites, 24)
        self._waiting: dict[int, F] = {}
        self._observations: deque[tuple[int, F]] = deque(maxlen=window)
        self._last: int | None = None
        self.floor = floor

    @property
    def sources(self) -> tuple[int, ...]:
        return tuple(t for t, _ in self._observations)

    def issue(self, day: int, prior: F, observed_day: int, feedback: F | None) -> None:
        if self._last is not None and day != self._last + 1:
            raise ValueError("issue days must be consecutive, including missing days")
        if observed_day != day - LAG - 1:
            raise ValueError("label violates the availability clock")
        if (
            prior.shape != (*self.shape, len(LEVELS))
            or not np.isfinite(prior).all()
            or (np.diff(prior, axis=-1) < 0).any()
        ):
            raise ValueError("invalid quantile panel")
        if feedback is not None and (
            feedback.shape != self.shape or not np.isfinite(feedback).all() or feedback.min() <= 0
        ):
            raise ValueError("invalid feedback")
        old = self._waiting.get(observed_day)
        if old is not None and feedback is not None:
            mid, left, right = _sides(old, self.floor)
            scaled = (feedback - mid) / np.where(feedback >= mid, right, left)
            if not np.isfinite(scaled).all():
                raise ValueError("invalid residual")
            self._observations.append((observed_day, scaled))
        self._waiting.pop(observed_day, None)
        self._waiting[day] = np.array(prior, dtype=float, copy=True)
        self._last = day

    def draws(self) -> F:
        if not self._observations:
            raise ValueError("no matured errors yet")
        scores = np.stack([e for _, e in self._observations])
        mid, left, right = _sides(self._waiting[self._last], self.floor)
        return np.maximum(0.001, mid + scores * np.where(scores >= 0, right, left))

    def interval(self, level: float = 0.9) -> tuple[F, F]:
        if not 0 < level < 1:
            raise ValueError("invalid two-sided interval")
        data = self.draws()
        lo, hi = np.quantile(data, [(1 - level) / 2, (1 + level) / 2], axis=0)
        return lo, hi


def shuffle_cells(draws: F, seed: int) -> F:
    """Remove cross-cell dependence, preserving each cell's empirical marginal."""
    if draws.ndim != 3 or len(draws) < 2:
        raise ValueError("need an empirical scenario cube")
    rng = np.random.default_rng(seed)
    indices = np.argsort(rng.uniform(size=draws.shape), axis=0)
    return np.take_along_axis(draws, indices, axis=0)
