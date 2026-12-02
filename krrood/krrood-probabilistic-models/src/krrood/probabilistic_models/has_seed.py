"""
A seed as the stored configuration of whatever draws random numbers, and the generator
that it seeds.
"""

from __future__ import annotations

# %% imports
import functools
from dataclasses import dataclass

import numpy as np


# %% seeded random number generator


@dataclass(kw_only=True)
class HasSeed:
    """
    Mixin for a class that draws random numbers: it is configured by a seed, and every
    draw takes the next numbers of the one generator that the seed starts.
    """

    seed: int = 0
    """
    The seed of :attr:`random_number_generator`.
    """

    @functools.cached_property
    def random_number_generator(self) -> np.random.Generator:
        """
        :return: The generator that :attr:`seed` starts, the same one on every access.
        """
        return np.random.default_rng(self.seed)
