"""
Reproducible random numbers from a seed sequence, and independent streams of them for
the parts of a computation.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass, field

import numpy as np
from typing_extensions import Self


# %% seed sequences


@dataclass(kw_only=True, frozen=True)
class ComparableSeedSequence:
    """
    The entropy, spawn key and pool size of a :class:`numpy.random.SeedSequence`, all
    that its numbers and its children depend on.

    Two equal instances generate the same numbers.
    """

    entropy: tuple[int, ...]
    """
    The words of entropy the numbers are derived from.
    """

    spawn_key: tuple[int, ...] = ()
    """
    The indices of the children of the root sequence that lead to this sequence.
    """

    pool_size: int = 4
    """
    The number of 32 bit words of the sequence's entropy pool.
    """

    def numpy_seed_sequence(self) -> np.random.SeedSequence:
        """
        :return: A new numpy seed sequence in this state.
        """
        return np.random.SeedSequence(
            self.entropy, spawn_key=self.spawn_key, pool_size=self.pool_size
        )

    def random_number_generator(self) -> np.random.Generator:
        """
        :return: A new generator at the start of the numbers of this sequence.
        """
        return np.random.default_rng(self.numpy_seed_sequence())

    def children(self, *, number: int) -> list[Self]:
        """
        :param number: The number of children.
        :return: The first children, whose numbers are independent of each other and of
            this sequence's own; the children :meth:`numpy.random.SeedSequence.spawn`
            gives first.
        """
        return [
            type(self)(
                entropy=self.entropy,
                spawn_key=(*self.spawn_key, index),
                pool_size=self.pool_size,
            )
            for index in range(number)
        ]

    def integer_seed(self) -> int:
        """
        :return: A seed derived from this sequence, for a library that is seeded with an
            integer, such as :func:`torch.manual_seed` or scikit-learn.
        """
        return int(self.numpy_seed_sequence().generate_state(1)[0])


# %% classes that depend on a seed sequence


@dataclass(kw_only=True)
class DependsOnSeedSequence:
    """
    Mixin for a class whose results depend on random numbers, all of which come from
    its seed sequence: an operation that starts a new generator from it repeats its
    numbers, and every part that draws numbers of its own gets a child sequence.
    """

    seed_sequence: ComparableSeedSequence = field(
        default_factory=lambda: ComparableSeedSequence(entropy=(0,))
    )
    """
    The seed sequence every random number of this object is derived from.
    """
