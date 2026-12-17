from datetime import date

import numpy as np
import pytest
import torch

from peaktrellis.calendar import CONTEXT, LAG, Panel
from peaktrellis.design import prepare
from peaktrellis.foundation import LEVELS


@pytest.fixture(scope="session", autouse=True)
def single_thread():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


@pytest.fixture
def panel():
    rng = np.random.default_rng(21)
    hourly = 10 + np.cos(np.arange(24) * np.pi / 12)
    load = hourly + rng.uniform(0, 2, size=(108, 3, 24))
    observed = np.ones_like(load, dtype=bool)
    observed[-1, 0, 0] = False
    return Panel(load, observed, ("A", "B", "C"), date(2021, 1, 1))


@pytest.fixture
def prior(panel):
    ids = np.arange(CONTEXT + LAG, len(panel.load))
    return panel.load[ids - 7, ..., None] + 3 * (np.array(LEVELS) - 0.5)


@pytest.fixture
def design(panel, prior):
    return prepare(panel, prior, 82)
