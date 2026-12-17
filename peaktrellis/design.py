"""A dated feature matrix, with a separate channel for the foundation prior."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .calendar import CONTEXT, LAG, F, Panel
from .foundation import LEVELS

LAGS = (2, 3, 4, 7, 8, 9, 14, 21, 28, 35, 42, 49, 56)


def _calendar(panel: Panel, days: np.ndarray) -> F:
    dates = [panel.day(d) for d in days]
    week = np.eye(7)[[d.weekday() for d in dates]]
    annual = np.array([d.timetuple().tm_yday for d in dates]) * (2 * np.pi / 365.25)
    flags = np.array(
        [
            [
                float(d.day <= 2),
                float(d.day >= 28),
                float((d.month == 12 and d.day >= 23) or (d.month == 1 and d.day <= 2)),
                float((d.month == 12 and d.day in (25, 26)) or (d.month == 1 and d.day == 1)),
            ]
            for d in dates
        ]
    )
    return np.column_stack(
        (week, flags, np.cos(annual), np.sin(annual), np.cos(2 * annual), np.sin(2 * annual))
    )


def site_scale(panel: Panel, stop: int) -> F:
    """A dimensionless load of 1 means the training-window 99.5th percentile."""
    values = np.where(panel.observed[:stop], panel.load[:stop], np.nan)
    scale = np.nanquantile(values, 0.995, axis=(0, 2))
    if not np.isfinite(scale).all() or scale.min() <= 0:
        raise ValueError("a site has no valid training data")
    return scale


@dataclass(frozen=True)
class Design:
    """Row i refers to day days[i] of the panel, not calendar day i."""

    days: np.ndarray
    locations: tuple[str, ...]
    train_stop: int
    scale: F
    local: F  # [issue, site, hour, feature], excludes the external checkpoint
    prior: F  # [issue, site, hour, quantile], normalized and noncrossing
    target: F  # [issue, site, hour], labels used only by supervised fit or delayed feedback
    valid: np.ndarray  # day-level target completeness

    @property
    def train(self) -> np.ndarray:
        return np.flatnonzero((self.days < self.train_stop) & self.valid)

    @property
    def deploy(self) -> np.ndarray:
        # D = train_stop cannot yet see the last training label (D-1).
        return np.flatnonzero(self.days >= self.train_stop + LAG)

    @property
    def weekly(self) -> F:
        return self.local[..., LAGS.index(7)]

    def inputs(self) -> F:
        median = self.prior[..., 3:4]
        extras = [
            self.prior,
            median - self.weekly[..., None],
            self.prior[..., 5:6] - self.prior[..., 1:2],
        ]
        return np.concatenate((self.local, *extras), axis=-1).astype(np.float32)


def prepare(panel: Panel, forecast: F, train_stop: int) -> Design:
    """Build features without looking at the blackout day or later load values.

    Forecasts include one row per forecastable day even if a label is absent.
    Never drop rows and thereby shift the delay or the weekly alignment.
    """
    first = CONTEXT + LAG
    days = np.arange(first, len(panel.load), dtype=int)
    if not first < train_stop < len(panel.load) - LAG:
        raise ValueError("training split must leave room for an embargo and deployment")
    n, r, h = panel.load[days].shape
    if (
        forecast.shape != (n, r, h, len(LEVELS))
        or not np.isfinite(forecast).all()
        or (np.diff(forecast, axis=-1) < 0).any()
    ):
        raise ValueError("expected finite, ordered prior quantiles aligned with all days")
    scale = site_scale(panel, train_stop)
    normalized = panel.load / scale[None, :, None]
    y = normalized[days]
    fields = [normalized[days - lag] for lag in LAGS]
    weekly = np.stack([normalized[days - 7 * i] for i in range(1, 9)])
    recent = np.stack([normalized[days - i] for i in range(2, 9)])
    fields.extend(
        [
            weekly.mean(0),
            weekly.std(0),
            recent.mean(0),
            recent.std(0),
            normalized[days - 2] - normalized[days - 9],
            normalized[days - 7] - normalized[days - 14],
            normalized[days - 2].mean(-1, keepdims=True),
            normalized[days - 7].max(-1, keepdims=True),
            panel.observed[days - 2],
            panel.observed[days - 7],
        ]
    )
    theta = np.arange(24) * (2 * np.pi / 24)
    fields.extend([np.sin(theta), np.cos(theta), np.sin(2 * theta), np.cos(2 * theta)])
    for v in _calendar(panel, days).T:
        fields.append(v[:, None, None])
    local = np.stack([np.broadcast_to(f, y.shape) for f in fields], axis=-1)
    prior = forecast / scale[None, :, None, None]
    return Design(
        days,
        panel.sites,
        train_stop,
        scale,
        local.astype(np.float32),
        prior.astype(np.float32),
        y.astype(np.float32),
        panel.observed[days].all(axis=(1, 2)),
    )


def standardize(x: F, train: np.ndarray) -> tuple[F, F]:
    center = x[train].mean((0, 1, 2), dtype=np.float64)
    delta = x[train].std((0, 1, 2), dtype=np.float64)
    return center.astype(np.float32), np.maximum(delta, 0.001).astype(np.float32)


@dataclass(frozen=True)
class Ridge:
    """Independent site-hour fits, sharing no information with the foundation prior."""

    center: F
    spread: F
    weights: F

    @classmethod
    def fit(cls, data: Design, l2: float = 20.0) -> Ridge:
        if not 0 < l2 < 1e10 or not len(data.train):
            raise ValueError("invalid penalty or training rows")
        center, spread = standardize(data.local, data.train)
        x = (data.local[data.train].astype(float) - center) / spread
        x = np.concatenate((x, np.ones_like(x[..., :1])), axis=-1)
        z = x.transpose(1, 2, 0, 3)
        target = data.target[data.train].transpose(1, 2, 0)[..., None]
        xt = z.swapaxes(-1, -2)
        gram = xt @ z
        penalty = np.eye(gram.shape[-1]) * l2
        penalty[-1, -1] = 0
        weights = np.linalg.solve(gram + penalty, xt @ target)[..., 0]
        return cls(center, spread, weights)

    def predict(self, data: Design) -> F:
        x = (data.local - self.center) / self.spread
        result = np.einsum("brtf,rtf->brt", x, self.weights[..., :-1]) + self.weights[..., -1]
        return np.maximum(result, 0.001).astype(np.float32)
