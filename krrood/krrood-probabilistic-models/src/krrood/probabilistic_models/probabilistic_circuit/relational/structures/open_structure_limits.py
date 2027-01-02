"""
How many structures of a relation left open are grounded.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from typing_extensions import TypeVar

StructureType = TypeVar("StructureType")
"""
What stands for a structure while it is weighed against others.
"""

# %% the limits of the structures of an open relation


@dataclass(kw_only=True)
class OpenStructureLimits:
    """
    How many structures of a relation left open with ``...`` are grounded, the most
    probable first among those of an allowed number of parts.
    """

    minimum_remaining_probability: float = 0.01
    """
    The share of the probability of the allowed structures left out below which no more
    are grounded.
    """

    maximum_number_of_structures: int = 64
    """
    The most structures grounded for one relation.
    """

    minimum_number_of_parts: int = 0
    """
    The fewest parts a structure gives a relation.
    """

    maximum_number_of_parts: int | None = None
    """
    The most parts a structure gives a relation; when ``None``, as many as the relation
    held in any training instance.
    """

    def allows_number_of_parts(self, *, number_of_parts: int) -> bool:
        """
        :param number_of_parts: How many parts a structure gives a relation.
        :return: Whether a structure of that many parts is grounded.
        """
        return number_of_parts >= self.minimum_number_of_parts and (
            self.maximum_number_of_parts is None
            or number_of_parts <= self.maximum_number_of_parts
        )

    def most_probable_structures(
        self,
        *,
        structures: Iterable[StructureType],
        log_weight: Callable[[StructureType], float],
    ) -> list[StructureType]:
        """
        :param structures: Structures, in whatever form they are weighed.
        :param log_weight: Gives the log of the weight of a structure.
        :return: The structures of the highest weights, highest first, at most
            :attr:`maximum_number_of_structures`.
        """
        return sorted(structures, key=log_weight, reverse=True)[
            : self.maximum_number_of_structures
        ]

    def number_of_structures_to_keep(
        self, *, probabilities: npt.NDArray[np.float64]
    ) -> int:
        """
        :param probabilities: The probabilities of the allowed structures, most probable
            first, summing to one.
        :return: How many of the first structures are kept, until those left out hold
            less than :attr:`minimum_remaining_probability` or the maximum number is
            reached.
        """
        progress = StructureSelectionProgress(limits=self)
        for kept, probability in enumerate(probabilities):
            if progress.is_complete or probability == 0.0:
                return kept
            progress.count_structure(probability=probability, is_possible=True)
        return len(probabilities)


@dataclass(kw_only=True)
class StructureSelectionProgress:
    """
    How far the selection of structures, most probable first, has come towards limits
    that only possible structures count towards.
    """

    limits: OpenStructureLimits
    """
    The limits.
    """

    number_of_possible_structures: int = field(init=False, default=0)
    """
    How many possible structures were counted.
    """

    possible_probability: float = field(init=False, default=0.0)
    """
    The probability of the possible structures counted.
    """

    remaining_probability: float = field(init=False, default=1.0)
    """
    The probability of the structures not counted yet.
    """

    def count_structure(self, *, probability: float, is_possible: bool) -> None:
        """
        :param probability: The probability of the next structure.
        :param is_possible: Whether the structure is possible.
        """
        self.remaining_probability -= probability
        if is_possible:
            self.number_of_possible_structures += 1
            self.possible_probability += probability

    @property
    def is_complete(self) -> bool:
        """
        Whether there are as many possible structures as allowed, or the structures not
        counted yet hold too small a share of the probability that may be possible.
        """
        return (
            self.number_of_possible_structures
            >= self.limits.maximum_number_of_structures
            or self.remaining_probability
            < self.limits.minimum_remaining_probability
            * (self.remaining_probability + self.possible_probability)
        )
