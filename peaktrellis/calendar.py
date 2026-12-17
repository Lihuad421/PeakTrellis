"""UTC-day panel. All arrays follow [day, site, hour] unless noted."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .sources import LOAD, verify

SITES = ("BE", "DE", "HU", "IT", "NL", "PL")
ORIGIN = date(2015, 1, 2)  # discard the incomplete first UTC day, never backfill
STOP = date(2020, 10, 1)
TRAIN_STOP = date(2019, 1, 1)
TEST_START = date(2019, 7, 1)
LAG = 1  # At 00:00 UTC on D-1, the latest measurement is the final hour of D-2.
CONTEXT = 56
F = NDArray[np.floating]


def fill_past(load: F) -> F:
    """Same hour last week, then last hour. No backward filling."""
    clean = load.astype(float, copy=True)
    if clean.ndim != 2:
        raise ValueError("expected time by site")
    for t, j in np.argwhere(~np.isfinite(clean)):
        if t == 0:
            raise ValueError("first row missing: extend the warm-up")
        clean[t, j] = clean[t - 168 if t >= 168 else t - 1, j]
    return clean


@dataclass(frozen=True)
class Panel:
    load: F
    observed: NDArray[np.bool_]
    sites: tuple[str, ...]
    origin: date

    def __post_init__(self) -> None:
        if (
            self.load.shape != (len(self.load), len(self.sites), 24)
            or self.observed.shape != self.load.shape
        ):
            raise ValueError("expected [day,site,24] arrays")
        if self.observed.dtype != np.bool_ or len(set(self.sites)) != len(self.sites):
            raise ValueError("invalid availability flags or site names")
        if not np.isfinite(self.load).all() or np.any(self.load <= 0):
            raise ValueError("all loads must be positive and finite after imputation")

    def day(self, index: int) -> date:
        return self.origin + timedelta(days=int(index))

    def offset(self, day: date) -> int:
        return (day - self.origin).days

    def history(self, index: int, length: int = CONTEXT) -> tuple[F, np.ndarray]:
        """Return only measurements available at issue time, never the forecast day."""
        cut = index - LAG
        if index > len(self.load) or length < 1 or cut < length:
            raise ValueError("window is out of bounds")
        rows = slice(cut - length, cut)
        return self.load[rows], self.observed[rows]

    def targets(self, start: date, stop: date, complete: bool = True) -> np.ndarray:
        lo, hi = self.offset(start), self.offset(stop)
        if not CONTEXT + LAG <= lo < hi <= len(self.load):
            raise ValueError("invalid evaluation dates")
        days = np.arange(lo, hi)
        return days[self.observed[days].all(axis=(1, 2))] if complete else days


def read_opsd(path: Path) -> Panel:
    verify(path, LOAD)
    columns = [name + "_load_actual_entsoe_transparency" for name in SITES]
    values = []
    stamp = datetime.combine(ORIGIN, datetime.min.time(), UTC)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        ids = [header.index(n) for n in columns]
        for row in reader:
            dt = datetime.fromisoformat(row[0])
            if dt.date() < ORIGIN:
                continue
            if dt != stamp:
                raise ValueError(f"non-hourly clock at {row[0]}")
            values.append([float(row[i]) if row[i] else np.nan for i in ids])
            stamp += timedelta(hours=1)
    if stamp.date() != STOP or stamp.hour:
        raise ValueError("incomplete time axis")
    raw = np.asarray(values)
    raw[raw <= 0] = np.nan

    def arrange(x: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(x.reshape(-1, 24, len(SITES)).transpose(0, 2, 1))

    return Panel(arrange(fill_past(raw)), arrange(np.isfinite(raw)), SITES, ORIGIN)
