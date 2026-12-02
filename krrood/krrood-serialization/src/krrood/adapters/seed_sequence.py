"""
The state of a numpy seed sequence as a value, which compares, hashes and serializes by
what the numbers it generates depend on.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass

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

    entropy: int | tuple[int, ...]
    """
    The entropy the numbers are derived from, one integer or several words.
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
