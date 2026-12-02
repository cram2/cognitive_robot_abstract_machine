"""
Reproducible random numbers from a seed sequence, and independent streams of them for
the parts of a computation.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass, field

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
        default_factory=lambda: ComparableSeedSequence(entropy=0)
    )
    """
    The seed sequence every random number of this object is derived from.
    """
