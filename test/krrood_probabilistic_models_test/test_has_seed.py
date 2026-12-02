"""
Tests of the seeded random number generator of :class:`HasSeed`.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass

import numpy as np

from krrood.probabilistic_models.has_seed import HasSeed


# %% seeded draws


@dataclass(kw_only=True)
class SeededDraws(HasSeed):
    """
    A class that draws random numbers from its seed and nothing else.
    """


def test_every_access_gives_the_same_generator():
    """
    Draws continue one generator instead of restarting it from the seed.
    """
    draws = SeededDraws(seed=3)

    assert draws.random_number_generator is draws.random_number_generator


def test_the_same_seed_draws_the_same_numbers():
    """
    Two instances with the same seed draw the same numbers.
    """
    first = SeededDraws(seed=3).random_number_generator.random(5)
    second = SeededDraws(seed=3).random_number_generator.random(5)

    np.testing.assert_array_equal(first, second)


def test_the_generator_does_not_decide_equality():
    """
    Instances with the same seed are equal, whatever their generators have drawn.
    """
    drawn_from = SeededDraws(seed=3)
    drawn_from.random_number_generator.random(5)

    assert drawn_from == SeededDraws(seed=3)
