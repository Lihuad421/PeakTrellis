"""A synthetic, divisible batch-compute contract over 24 hourly slots.

Power is a fraction of each site's own nameplate. One hour at fraction x
transfers nameplate_MW * x MWh of work. None of these are grid dispatch limits.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .calendar import F


@dataclass(frozen=True, slots=True)
class Batch:
    release: int  # first available hour, inclusive
    due: int  # deadline, exclusive
    energy: float  # MWh

    def __post_init__(self):
        if (
            type(self.release) is not int
            or type(self.due) is not int
            or not 0 <= self.release < self.due <= 24
            or not 0 < self.energy < 1e9
        ):
            raise ValueError("a positive batch must fit in a valid hourly interval")


@dataclass(frozen=True)
class Contract:
    names: tuple[str, ...]
    nameplate: tuple[float, ...]
    rack: tuple[float, ...]
    ramp: tuple[float, ...]
    jobs: tuple[Batch, ...]

    def __post_init__(self):
        n = len(self.names)
        if not n or len(set(self.names)) != n or not self.jobs:
            raise ValueError("need distinct sites and positive workload")
        for value in (self.nameplate, self.rack, self.ramp):
            if len(value) != n or any(not 0 < v < 1e6 for v in value):
                raise ValueError("invalid limits")
        # Nondecreasing releases and deadlines make the prefix formulation
        # sufficient as well as necessary. A FIFO reconstruction is provided.
        for a, b in zip(self.jobs[:-1], self.jobs[1:], strict=True):
            if a.due > b.due or a.release > b.release:
                raise ValueError("jobs must have agreeable windows")
        if self.violation(self.uniform) > 1e-8:
            raise ValueError("contract does not admit the uniform fallback")

    @property
    def sites(self) -> int:
        return len(self.names)

    @property
    def energy(self) -> float:
        return sum(batch.energy for batch in self.jobs)

    @property
    def bounds(self) -> F:
        hour = np.arange(24)
        return np.minimum(
            np.asarray(self.rack)[:, None],
            np.asarray(self.ramp)[:, None] * np.minimum(hour + 1, 24 - hour),
        )

    @property
    def envelope(self) -> tuple[F, F]:
        hours = np.arange(1, 25)
        lower = sum(job.energy * (hours >= job.due) for job in self.jobs)
        upper = sum(job.energy * (hours > job.release) for job in self.jobs)
        return lower, upper

    @property
    def uniform(self) -> F:
        return np.full((self.sites, 24), self.energy / (24 * sum(self.nameplate)))

    def hourly(self, plan: F) -> F:
        return np.asarray(self.nameplate) @ plan

    def violation(self, plan: F) -> float:
        if plan.shape != (self.sites, 24) or not np.isfinite(plan).all():
            return float("inf")
        slope = np.abs(np.diff(plan, axis=-1, prepend=0.0, append=0.0))
        lower, upper = self.envelope
        work = self.hourly(plan).cumsum()
        return max(
            0.0,
            float(-plan.min()),
            float((plan - self.bounds).max()),
            float((slope - np.asarray(self.ramp)[:, None]).max()),
            float((lower - work).max()),
            float((work - upper).max()),
        )

    def allocate(self, plan: F, tol: float = 2e-6) -> F:
        """Construct [job, site, hour] in MWh under proportional site splitting."""
        if self.violation(plan) > tol:
            raise ValueError("cannot assign an infeasible plan")
        energy = plan * np.array(self.nameplate)[:, None]
        work = energy.sum(0)
        right = work.cumsum()
        left = right - work
        shares = np.divide(energy, work, out=np.zeros_like(energy), where=work > 1e-12)
        allocation = np.zeros((len(self.jobs), self.sites, 24))
        start = 0.0
        for i, job in enumerate(self.jobs):
            end = start + job.energy
            joint = np.maximum(0, np.minimum(right, end) - np.maximum(left, start))
            joint[: job.release] = 0
            joint[job.due :] = 0
            allocation[i] = shares * joint
            if abs(allocation[i].sum() - job.energy) > 2 * tol:
                raise ArithmeticError("FIFO allocation failed")
            start = end
        if np.max(np.abs(allocation.sum(0) - energy)) > 2 * tol:
            raise ArithmeticError("unassigned energy")
        return allocation


def campus(names: tuple[str, ...], utilization: float = 0.068) -> Contract:
    """Illustrative campuses. Country names identify load shapes, not physical facilities."""
    reference = {
        "BE": (11, 0.145, 0.085),
        "DE": (24, 0.135, 0.079),
        "HU": (8, 0.16, 0.09),
        "IT": (17, 0.15, 0.085),
        "NL": (13, 0.14, 0.082),
        "PL": (16, 0.15, 0.09),
    }
    specs = [reference.get(n, (12, 0.15, 0.09)) for n in names]
    mw, rack, ramp = zip(*specs, strict=True)
    energy = utilization * 24 * sum(mw)
    jobs = tuple(Batch(a, b, energy / 4) for a, b in ((0, 6), (4, 12), (10, 18), (16, 24)))
    return Contract(names, mw, rack, ramp, jobs)
