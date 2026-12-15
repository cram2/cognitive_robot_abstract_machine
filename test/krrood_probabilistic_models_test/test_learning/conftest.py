"""
Fixtures shared by the tests of the structure learners.
"""

from __future__ import annotations

# %% imports
import numpy as np
import pytest
from krrood.random_events.set import Set
from krrood.random_events.variable import Continuous, Symbolic
from sortedcontainers import SortedSet


# %% continuous variables


@pytest.fixture
def mixed_rows() -> np.ndarray:
    """
    Rows of a continuous variable whose half depends on a bit, and of the bit.
    """
    generator = np.random.default_rng(0)
    bit = generator.integers(0, 2, 1000)
    flipped = np.where(generator.random(1000) < 0.1, 1 - bit, bit)
    continuous = generator.random(1000) + flipped
    return np.stack([continuous, [hash(str(value)) for value in bit]], axis=1)


@pytest.fixture
def mixed_variables() -> SortedSet:
    """
    A continuous variable and a bit, in that order.
    """
    return SortedSet(
        [
            Continuous(name="a"),
            Symbolic(name="b", domain=Set.from_iterable(iterable=["0", "1"])),
        ]
    )
