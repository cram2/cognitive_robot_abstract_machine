"""
Reproducible random numbers from a numpy seed sequence, and independent streams of them
for the parts of a computation.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass, field

import numpy as np
from krrood.adapters.seed_sequence import ComparableSeedSequence


# %% seed sequences


@dataclass(kw_only=True)
class DependsOnSeedSequence:
    """
    Mixin for a class whose results depend on random numbers, all of which come from
    its seed sequence: an operation that starts a new generator from it repeats its
    numbers, and every part that draws numbers of its own gets a child sequence.
    """

    seed_sequence: ComparableSeedSequence = field(
        default_factory=lambda: ComparableSeedSequence(0)
    )
    """
    The seed sequence every random number of this object is derived from.
    """

    def random_number_generator(self) -> np.random.Generator:
        """
        :return: A new generator at the start of the numbers of :attr:`seed_sequence`.
        """
        return np.random.default_rng(self.seed_sequence)

    def child_seed_sequences(self, *, number: int) -> list[ComparableSeedSequence]:
        """
        :param number: The number of children.
        :return: The first children of :attr:`seed_sequence`, whose numbers are
            independent of each other and of the sequence's own; the same children on
            every call, and :attr:`seed_sequence` is left unchanged.
        """
        return [
            ComparableSeedSequence(
                entropy=self.seed_sequence.entropy,
                spawn_key=(*self.seed_sequence.spawn_key, index),
                pool_size=self.seed_sequence.pool_size,
            )
            for index in range(number)
        ]

    @staticmethod
    def integer_seed(*, seed_sequence: np.random.SeedSequence) -> int:
        """
        :param seed_sequence: A seed sequence.
        :return: A seed derived from the sequence, for a library that is seeded with an
            integer, such as :func:`torch.manual_seed` or scikit-learn.
        """
        return int(seed_sequence.generate_state(1)[0])
