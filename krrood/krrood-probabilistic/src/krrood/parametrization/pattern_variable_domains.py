"""
The values the variables of a pattern range over, which a probabilistic model is
truncated to, and the features of the objects among them.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from typing_extensions import Any, Collection, Hashable, Self

import krrood.random_events.variable
from krrood.entity_query_language.core.base_expressions import SymbolicExpression
from krrood.parametrization.exceptions import ValueOutsideVariableDomain
from krrood.parametrization.feature_extraction.feature_extractor import FeatureExtractor
from krrood.parametrization.sampled_variable import SampledVariable
from krrood.probabilistic_models.probabilistic_model import EventsOverVariables
from krrood.random_events.interval import singleton
from krrood.random_events.product_algebra import Event, SimpleEvent
from krrood.random_events.set import Set
from krrood.random_events.variable import HasVariables, variable_from_name_and_type

# %% domains of the variables of a pattern


@dataclass(kw_only=True)
class FeatureDensities:
    """
    The features of the values a pattern variable ranges over, as model samples, with
    the log-likelihood a model gives each of them.
    """

    features: EventsOverVariables
    """
    The features of every value, one row per value.
    """

    log_likelihoods: np.ndarray
    """
    The log-likelihood the model gives every row of :attr:`features`.
    """


@dataclass(kw_only=True)
class CountedEvent:
    """
    An event a probabilistic model is truncated to that counts several times.
    """

    event: Event
    """
    The event.
    """

    count: int = 1
    """
    How many times the event counts, such as the number of objects at each of its
    points.
    """


@dataclass(frozen=True, kw_only=True)
class ModelledChoice:
    """
    A choice among values that a model gives a likelihood, equal for choices whose
    likelihoods are comparable: those among the same values by the same features.
    """

    options: frozenset[Hashable]
    """
    The values, or the hashes of the objects, to choose among.
    """

    feature_names: frozenset[str]
    """
    The names of the features of the values that the model has a variable for, without
    the attribute the value is chosen for.
    """


@dataclass(frozen=True, kw_only=True)
class ModelledChoices:
    """
    The choices of a pattern, in no order.
    """

    numbers_of_choices: frozenset[tuple[ModelledChoice, int]]
    """
    Every different choice with how often the pattern has it.
    """

    @classmethod
    def from_choices(cls, *, choices: Iterable[ModelledChoice]) -> Self:
        """
        :param choices: The choices of a pattern.
        :return: The choices, in no order.
        """
        return cls(numbers_of_choices=frozenset(Counter(choices).items()))


@dataclass(kw_only=True, eq=False)
class PatternVariableDomain(ABC):
    """
    The values a variable of a pattern ranges over, which a probabilistic model is
    truncated to.
    """

    @property
    @abstractmethod
    def event(self) -> Event:
        """
        The event of every value the variable ranges over.
        """

    def restricts(
        self, *, modelled_variables: Collection[krrood.random_events.variable.Variable]
    ) -> bool:
        """
        :param modelled_variables: The variables of a model.
        :return: Whether the model is truncated to this domain.
        """
        return True

    def features_to_score(
        self, *, modelled_variables: Collection[krrood.random_events.variable.Variable]
    ) -> EventsOverVariables | None:
        """
        :param modelled_variables: The variables of a model.
        :return: The features of the values whose density under the model decides
            which values the model is truncated to; ``None`` if no density decides.
        """
        return None

    def truncation_events(
        self, *, densities: FeatureDensities | None
    ) -> list[CountedEvent]:
        """
        :param densities: The densities a model gives the :meth:`features_to_score`;
            ``None`` if there are none.
        :return: The disjoint events whose union the model is truncated to; none if it
            leaves no value.
        """
        return [CountedEvent(event=self.event)]

    @abstractmethod
    def modelled_choice(
        self, *, modelled_variables: Collection[krrood.random_events.variable.Variable]
    ) -> ModelledChoice | None:
        """
        :param modelled_variables: The variables of a model.
        :return: The choice among the values the variable ranges over; ``None`` if the
            model has no variable for it.
        """


@dataclass(kw_only=True, eq=False)
class ValueDomain(PatternVariableDomain):
    """
    The values a pattern variable over values of a type a random variable takes ranges
    over.
    """

    variable: krrood.random_events.variable.Variable
    """
    The random variable that takes the values.
    """

    values: list[Hashable]
    """
    The values.
    """

    @cached_property
    def event(self) -> Event:
        if isinstance(self.variable, krrood.random_events.variable.Symbolic):
            return SimpleEvent.from_data(
                {self.variable: Set.from_iterable(iterable=self.values)}
            ).as_composite_set()
        return Event.from_simple_sets(
            *(
                SimpleEvent.from_data({self.variable: singleton(value)})
                for value in self.values
            )
        )

    def restricts(
        self, *, modelled_variables: Collection[krrood.random_events.variable.Variable]
    ) -> bool:
        """
        Unlike :meth:`PatternVariableDomain.restricts`, only a model over the variable
        is truncated to the values.
        """
        return self.variable in modelled_variables

    def modelled_choice(
        self, *, modelled_variables: Collection[krrood.random_events.variable.Variable]
    ) -> ModelledChoice | None:
        if self.variable not in modelled_variables:
            return None
        return ModelledChoice(
            options=frozenset(self.values),
            feature_names=frozenset([self.variable.name.rpartition(".")[-1]]),
        )


@dataclass(kw_only=True, eq=False)
class DomainObjectPoints(PatternVariableDomain, HasVariables):
    """
    The objects a pattern variable ranges over, each as the point of its identifier and
    its features that a model is truncated to.
    """

    identifier: krrood.random_events.variable.Symbolic
    """
    The variable whose values, the hashes of the objects, tell the objects apart.
    """

    feature_values_by_object_hash: dict[
        int, dict[krrood.random_events.variable.Variable, Any]
    ]
    """
    The value of every feature of every object, keyed by the hash of the object.
    """

    @classmethod
    def from_feature_values(
        cls, *, feature_values: FeatureValuesOfObjects, access_path: str
    ) -> Self:
        """
        :param feature_values: The objects' features and the values of them.
        :param access_path: The name of the attribute the pattern variable is assigned
            to, which names the identifier and prefixes the name of every feature.
        :return: The points of the objects.
        """
        feature_variables = [
            variable_from_name_and_type(
                name=f"{access_path}.{feature.get_clean_name_from_mapped_variable()}",
                type_=feature._type_,
            )
            for feature in feature_values.extractor.features
        ]
        return cls(
            identifier=krrood.random_events.variable.Symbolic(
                name=access_path,
                domain=Set.from_iterable(iterable=feature_values.hashes),
            ),
            feature_values_by_object_hash={
                object_hash: dict(zip(feature_variables, values))
                for object_hash, values in zip(
                    feature_values.hashes, feature_values.values
                )
            },
        )

    @cached_property
    def feature_variables(self) -> list[krrood.random_events.variable.Variable]:
        """
        The variables of the features of the objects.
        """
        [first_values, *_] = self.feature_values_by_object_hash.values()
        return list(first_values)

    @property
    def variables(self) -> list[krrood.random_events.variable.Variable]:
        """
        The variables of the features, followed by the identifier.
        """
        return [*self.feature_variables, self.identifier]

    def domain_object_features(
        self, *, assigned_variable: SymbolicExpression, domain_objects: list[Any]
    ) -> list[DomainObjectFeature]:
        """
        :param assigned_variable: The pattern variable that ranges over the objects.
        :param domain_objects: The objects, in the order the variable offers them.
        :return: Every feature of the objects, with its value for every object.
        """
        return [
            DomainObjectFeature(
                assigned_variable=assigned_variable,
                domain_objects=domain_objects,
                variable=variable_,
                values_by_object_hash={
                    object_hash: values[variable_]
                    for object_hash, values in self.feature_values_by_object_hash.items()
                },
            )
            for variable_ in self.feature_variables
        ]

    def point_event(self, *, object_hash: int) -> SimpleEvent:
        """
        :param object_hash: The hash of one of the objects.
        :return: The point of the object's identifier and features.
        """
        return SimpleEvent.from_data(
            {
                self.identifier: object_hash,
                **self.feature_values_by_object_hash[object_hash],
            }
        )

    @cached_property
    def event(self) -> Event:
        return Event.from_simple_sets(
            *(
                self.point_event(object_hash=object_hash)
                for object_hash in self.feature_values_by_object_hash
            )
        )

    def restricts(
        self, *, modelled_variables: Collection[krrood.random_events.variable.Variable]
    ) -> bool:
        """
        Unlike :meth:`PatternVariableDomain.restricts`, only a model over the identifier
        or a feature is truncated to the points.
        """
        return not {self.identifier, *self.feature_variables}.isdisjoint(
            modelled_variables
        )

    def features_to_score(
        self, *, modelled_variables: Collection[krrood.random_events.variable.Variable]
    ) -> EventsOverVariables | None:
        """
        Unlike :meth:`PatternVariableDomain.features_to_score`, the features of the
        objects the model has a variable of are scored.
        """
        features = [
            variable_
            for variable_ in modelled_variables
            if variable_ in self.feature_variables
        ]
        if not features:
            return None
        return EventsOverVariables(
            variables=features,
            events=np.array(
                [
                    [
                        SampledVariable(variable=variable_).value_to_sample(
                            value=values[variable_]
                        )
                        for variable_ in features
                    ]
                    for values in self.feature_values_by_object_hash.values()
                ],
                dtype=float,
            ),
        )

    def truncation_events(
        self, *, densities: FeatureDensities | None
    ) -> list[CountedEvent]:
        """
        Unlike :meth:`PatternVariableDomain.truncation_events`, only the points of the
        objects whose features have a positive density are kept, one event for every
        number of objects whose features in the model are equal.
        """
        if densities is None:
            return super().truncation_events(densities=densities)
        points_by_sample: dict[tuple[float, ...], list[SimpleEvent]] = {}
        for object_hash, sample, log_likelihood in zip(
            self.feature_values_by_object_hash,
            map(tuple, densities.features.events),
            densities.log_likelihoods,
        ):
            if log_likelihood > -np.inf:
                points_by_sample.setdefault(sample, []).append(
                    self.point_event(object_hash=object_hash)
                )
        points_by_count: dict[int, list[SimpleEvent]] = {}
        for points in points_by_sample.values():
            points_by_count.setdefault(len(points), []).append(points[0])
        return [
            CountedEvent(event=Event.from_simple_sets(*points), count=count)
            for count, points in points_by_count.items()
        ]

    def modelled_choice(
        self, *, modelled_variables: Collection[krrood.random_events.variable.Variable]
    ) -> ModelledChoice | None:
        feature_names = frozenset(
            variable_.name.removeprefix(self.identifier.name)
            for variable_ in self.feature_variables
            if variable_ in modelled_variables
        )
        if not feature_names:
            return None
        return ModelledChoice(
            options=frozenset(self.feature_values_by_object_hash),
            feature_names=feature_names,
        )


@dataclass(kw_only=True)
class FeatureValuesOfObjects:
    """
    The features of the objects a pattern variable ranges over, with their values.
    """

    extractor: FeatureExtractor
    """
    What extracts the features of the objects.
    """

    values: list[list[Any]]
    """
    The value of every feature of :attr:`extractor` for every object, in their orders.
    """

    hashes: list[int]
    """
    The hash of every object, which tells the objects apart, in their order.
    """

    @classmethod
    def from_domain_objects(cls, *, domain_objects: list[Any]) -> Self:
        """
        :param domain_objects: The objects a pattern variable ranges over.
        :return: Their features and the values of them.
        """
        extractor = FeatureExtractor.from_instances(instances=domain_objects)
        return cls(
            extractor=extractor,
            values=[
                extractor.apply_mapping(instance=domain_object)
                for domain_object in domain_objects
            ],
            hashes=[hash(domain_object) for domain_object in domain_objects],
        )


# %% features of the objects a variable ranges over


@dataclass(kw_only=True)
class DomainObjectFeature:
    """
    A feature of the objects a pattern variable ranges over, which a probabilistic model
    represents as a variable of its own.
    """

    assigned_variable: SymbolicExpression
    """
    The pattern variable that ranges over the objects.
    """

    domain_objects: list[Any]
    """
    The objects the variable ranges over.
    """

    variable: krrood.random_events.variable.Variable
    """
    The variable of the model that represents the feature.
    """

    values_by_object_hash: dict[int, Any]
    """
    The value of the feature for every object in the domain, keyed by the object's hash.
    """

    def value_of(self, *, domain_object: Any) -> Any:
        """
        :param domain_object: An object in the domain of the assigned variable.
        :return: The value of the feature for that object.
        :raises ValueOutsideVariableDomain: If the object is not in the domain of the
            assigned variable.
        """
        if hash(domain_object) not in self.values_by_object_hash:
            raise ValueOutsideVariableDomain(
                variable=self.variable, value=domain_object
            )
        return self.values_by_object_hash[hash(domain_object)]

    def model_sample_of(self, *, domain_object: Any) -> Any:
        """
        :param domain_object: An object in the domain of the assigned variable.
        :return: The value a sample of the model holds for the feature of that object.
        """
        return SampledVariable(variable=self.variable).value_to_sample(
            value=self.value_of(domain_object=domain_object)
        )
