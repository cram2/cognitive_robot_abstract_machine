"""
A numpy seed sequence that compares by the numbers it generates instead of by identity,
so that the configurations holding one compare by value.
"""

from __future__ import annotations

# %% imports
import numpy as np
from typing_extensions import Any


# %% seed sequences


class ComparableSeedSequence(np.random.SeedSequence):
    """
    A :class:`numpy.random.SeedSequence` that equals every seed sequence with the same
    entropy, spawn key and pool size, the state its numbers and children depend on.

    .. note:: It is not a dataclass, since numpy's extension class holds its state.
    """

    def comparison_key(self) -> tuple[Any, ...]:
        """
        :return: The entropy, spawn key and pool size, with a list of entropy words as a
            tuple so that the key is hashable.
        """
        entropy = self.entropy
        return (
            entropy if np.ndim(entropy) == 0 else tuple(entropy),
            tuple(self.spawn_key),
            self.pool_size,
        )

    def __eq__(self, other: object) -> bool:
        """
        :return: Whether the other seed sequence has the same :meth:`comparison_key`.
        """
        if not isinstance(other, np.random.SeedSequence):
            return NotImplemented
        return self.comparison_key() == ComparableSeedSequence.comparison_key(other)

    def __hash__(self) -> int:
        """
        :return: The hash of :meth:`comparison_key`.
        """
        return hash(self.comparison_key())
