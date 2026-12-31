"""
How the samples of a probabilistic model bind the variables of a pattern.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from typing_extensions import Any, Hashable, Self

from krrood.entity_query_language.core.base_expressions import SymbolicExpression
from krrood.parametrization.exceptions import NoDomainObjectHasSampledFeatures
from krrood.parametrization.pattern_variable_domains import DomainObjectFeature

# %% binding pattern variables to model samples


@dataclass(kw_only=True)
class SampleBinding(ABC):
    """
    How the samples of a probabilistic model bind a variable of a match's pattern.
    """

    assigned_variable: SymbolicExpression
    """
    The pattern variable the samples bind.
    """

    @abstractmethod
    def value_in(self, *, sample: np.ndarray) -> Any:
        """
        :param sample: A sample of the model.
        :return: The value the sample gives :attr:`assigned_variable`.
        """


@dataclass(kw_only=True)
class RandomPreference:
    """
    A random order of preference among objects, which prefers each of them equally often
    and keeps preferring the same one until it is drawn anew.
    """

    _ranks: dict[int, float] = field(init=False, default_factory=dict)
    """
    The rank of every object compared so far, keyed by its hash; the lowest is
    preferred.
    """

    def draw_anew(self) -> None:
        """
        Forget the order, so that the next objects are ordered independently of it.
        """
        self._ranks.clear()

    def preferred_object(self, *, objects: Sequence[Any]) -> Any:
        """
        :param objects: Objects, at least one.
        :return: The one of them that is preferred.
        """
        if len(objects) == 1:
            return objects[0]
        for object_ in objects:
            if hash(object_) not in self._ranks:
                self._ranks[hash(object_)] = np.random.random()
        return min(objects, key=lambda object_: self._ranks[hash(object_)])


@dataclass(kw_only=True)
class DomainObjectChoice(SampleBinding):
    """
    How the samples of a probabilistic model that has no variable for the choice among
    the objects a pattern variable ranges over bind it: to the preferred one of the
    objects whose features the sample holds.
    """

    domain_objects: list[Any]
    """
    The objects the variable ranges over.
    """

    preference: RandomPreference
    """
    What chooses among objects no feature tells apart; variables that share it choose
    the same one of the same objects.
    """

    features_by_column: dict[int, DomainObjectFeature]
    """
    The features of the objects that columns of the samples hold, keyed by the index of
    their column.
    """

    @classmethod
    def from_features(
        cls,
        *,
        features_by_column: dict[int, DomainObjectFeature],
        preference: RandomPreference,
    ) -> Self:
        """
        :param features_by_column: Features of the objects one pattern variable ranges
            over, keyed by the index of the column of the samples that holds them.
        :param preference: What chooses among objects no feature tells apart.
        :return: How the samples bind that variable.
        """
        [feature, *_] = features_by_column.values()
        return cls(
            assigned_variable=feature.assigned_variable,
            domain_objects=feature.domain_objects,
            features_by_column=features_by_column,
            preference=preference,
        )

    def value_in(self, *, sample: np.ndarray) -> Any:
        matching = np.flatnonzero(self.object_matches(sample=sample))
        if matching.size == 0:
            raise NoDomainObjectHasSampledFeatures(
                assigned_variable=self.assigned_variable
            )
        return self.preference.preferred_object(
            objects=[self.domain_objects[index] for index in matching]
        )

    def object_matches(self, *, sample: np.ndarray) -> np.ndarray:
        """
        :param sample: A sample of the model.
        :return: Whether each object has the features the sample holds, one boolean
            per object in the order of :attr:`domain_objects`.
        """
        return np.isclose(
            self.feature_samples_of_objects,
            np.asarray(sample[list(self.features_by_column)], dtype=float),
        ).all(axis=1)

    @cached_property
    def feature_samples_of_objects(self) -> np.ndarray:
        """
        The features of every object as a model sample holds them, one row per object
        and one column per entry of :attr:`features_by_column`.
        """
        return np.array(
            [
                [
                    feature.model_sample_of(domain_object=domain_object)
                    for feature in self.features_by_column.values()
                ]
                for domain_object in self.domain_objects
            ],
            dtype=float,
        )


@dataclass(kw_only=True)
class SampleColumn(SampleBinding):
    """
    How one column of the samples of a probabilistic model binds the variable assigned
    to an attribute of a match's pattern.
    """

    index: int
    """
    The index of the column.
    """

    values_by_sample_value: dict[int, Hashable] | None = None
    """
    The value of the attribute for every position a symbolic column holds, or ``None``
    if the samples are the values themselves.
    """

    is_integer: bool = False
    """
    Whether the attribute holds whole numbers, which the samples store as floats.
    """

    def value_in(self, *, sample: np.ndarray) -> Any:
        value = sample[self.index]
        if self.values_by_sample_value is not None:
            return self.values_by_sample_value[int(value)]
        if self.is_integer:
            return int(value)
        return value.item()
