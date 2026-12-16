"""
The objects of the current world that a value of an entity class is chosen among.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from typing_extensions import Any

# %% candidates of entities


@dataclass(kw_only=True)
class EntityCandidates(ABC):
    """
    The objects of the current world that a drawn field holding an object of an entity
    class, one that has
    :class:`~krrood.parametrization.feature_extraction.entity_features.EntityFeatures`,
    is chosen among.
    """

    @abstractmethod
    def candidates_of(self, *, entity_class: type) -> list[Any]:
        """
        :param entity_class: An entity class.
        :return: The objects of the class, and of its subclasses, in the current world.
        """
