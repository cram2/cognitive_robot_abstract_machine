"""
The definition of what a model learns of the objects of a class, where the fields of the
class do not say it themselves.
"""

from __future__ import annotations

import inspect
import logging
from collections import defaultdict
from dataclasses import Field, dataclass, fields, is_dataclass
from functools import lru_cache

from typing_extensions import Any, Callable, ClassVar, Self, TypeVar

from krrood.entity_query_language.core.mapped_variable import (
    Attribute,
    DerivedAssociationValue,
    MappedVariable,
)
from krrood.entity_query_language.core.variable import Variable as SymbolicVariable
from krrood.entity_query_language.factories import variable
from krrood.ormatic.data_access_objects.helper import get_alternative_mapping
from krrood.parametrization.feature_extraction.exceptions import (
    InvalidAggregatedFieldError,
    InvalidExcludedFeatureError,
)
from krrood.patterns.classproperty import classproperty
from krrood.patterns.dataclass_association_with_delegation import DerivedAssociation
from krrood.patterns.method_marker import MethodMarker
from krrood.random_events.variable import Variable

logger = logging.getLogger(__name__)

TDescribedObject = TypeVar("TDescribedObject", bound=object)
"""
The class whose objects a :class:`FeatureDefinition` describes.
"""


def is_attribute_of_variable(reference: Any) -> bool:
    """
    :param reference: What names a field of a class.
    :return: Whether it is a symbolic attribute read directly from a variable, such as
        ``variable(Shelf).layers``.
    """
    return isinstance(reference, Attribute) and isinstance(
        reference._child_, SymbolicVariable
    )


# %% marking aggregation statistics


@dataclass(kw_only=True)
class AggregationStatisticMarker(MethodMarker):
    """
    What :func:`aggregation_statistic` puts in place of the method it marks: it
    registers the method with the feature definition that defines it and puts the plain
    method back.
    """

    field_name: str
    """
    The exchangeable-part field this statistic aggregates over.
    """

    method: Callable
    """
    The wrapped statistic method.
    """

    def register_marked_method(
        self, *, owner: type[FeatureDefinition], name: str
    ) -> None:
        if "aggregation_registry" not in owner.__dict__:
            owner.aggregation_registry = defaultdict(list)
        owner.aggregation_registry[self.field_name].append(self.method)
        setattr(owner, name, self.method)


@dataclass(kw_only=True)
class AggregationStatisticDecorator:
    """
    What ``@aggregation_statistic(...)`` applies to the method it marks.
    """

    field_name: str
    """
    The exchangeable-part field the marked statistic aggregates over.
    """

    def __call__(self, method: Callable) -> AggregationStatisticMarker:
        """
        :param method: The method computing the statistic.
        :return: The marker that registers the method.
        """
        return AggregationStatisticMarker(field_name=self.field_name, method=method)


def aggregation_statistic(aggregated_field: Attribute) -> AggregationStatisticDecorator:
    """
    Marks a method of a :class:`FeatureDefinition` as an aggregation statistic for an
    exchangeable-part field.

    Example: ``@aggregation_statistic(variable(Shelf).layers)`` marks a statistic over
    the ``layers`` of a ``Shelf``.

    :param aggregated_field: A symbolic attribute of a variable, naming the field this
        statistic aggregates for.
    :raises InvalidAggregatedFieldError: If ``aggregated_field`` is not a direct
        attribute of a variable.
    """
    if not is_attribute_of_variable(aggregated_field):
        raise InvalidAggregatedFieldError(aggregated_field=aggregated_field)
    return AggregationStatisticDecorator(field_name=aggregated_field._attribute_name_)


# %% the definition


@dataclass(kw_only=True, eq=False)
class FeatureDefinition(DerivedAssociation[TDescribedObject]):
    """
    What a model learns of an object besides its own fields, and which of them it does
    not learn: a subclass adds features as fields, marks methods that summarise the
    parts of a collection with :func:`aggregation_statistic`, and names the fields to
    leave out in :meth:`excluded_features`.
    """

    aggregation_registry: ClassVar[dict[str, list[Callable]]] = defaultdict(list)
    """
    The methods marked with :func:`aggregation_statistic` that are defined directly on
    this class, by the name of the field they aggregate.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """
        Give the subclass a registry of its own, so its statistics stay its own.
        """
        super().__init_subclass__(**kwargs)
        if "aggregation_registry" not in cls.__dict__:
            cls.aggregation_registry = defaultdict(list)

    @classmethod
    def family_root(cls) -> type[FeatureDefinition]:
        """
        Unlike :meth:`~krrood.patterns.dataclass_association_with_delegation.DerivedAsso
        ciation.family_root`, feature definitions form a family, so a described class
        has at most one.
        """
        return FeatureDefinition

    @classmethod
    def from_instance(cls, *, instance: TDescribedObject) -> Self:
        """
        Unlike :meth:`~krrood.patterns.dataclass_association_with_delegation.DerivedAsso
        ciation.from_instance`, implemented for a definition without additional
        features; one that has any overrides it.
        """
        return cls(associated_object=instance)

    @classproperty
    def symbolic_object(cls) -> SymbolicVariable:
        """
        A symbolic variable of the described class, whose attributes name its fields.
        """
        return variable(cls.associated_type())

    # %% excluded features

    @classmethod
    def excluded_features(cls) -> list[Attribute]:
        """
        :return: The fields of the described class that are not learned, each as a
            symbolic attribute such as ``cls.symbolic_object.serial_number``. Nothing an
            excluded field leads to is learned either, its aggregation statistics
            included.
        """
        return []

    @classmethod
    @lru_cache(maxsize=None)
    def excluded_field_names(cls) -> frozenset[str]:
        """
        :return: The names of the :meth:`excluded_features`.
        :raises InvalidExcludedFeatureError: If one of them is not a field of the
            described class or of the alternative mapping it is stored through.
        """
        excluded_features = cls.excluded_features()
        described_class = cls.bound_domain_class()
        field_names = {
            field_.name
            for class_ in (described_class, get_alternative_mapping(described_class))
            if is_dataclass(class_)
            for field_ in fields(class_)
        }
        for feature in excluded_features:
            if (
                not is_attribute_of_variable(feature)
                or feature._attribute_name_ not in field_names
            ):
                raise InvalidExcludedFeatureError(
                    definition=cls, excluded_feature=feature
                )
        return frozenset(feature._attribute_name_ for feature in excluded_features)

    @classmethod
    def field_names_excluded_of(cls, *, described_class: type) -> frozenset[str]:
        """
        :param described_class: A class.
        :return: The names of its fields that are not learned; none for a class without
            a definition.
        """
        definition = cls.nearest_bound_class(domain_class=described_class)
        return frozenset() if definition is None else definition.excluded_field_names()

    # %% additional features

    @classmethod
    def additional_feature_fields(cls) -> tuple[Field, ...]:
        """
        :return: The fields that are features, which are all but the
            :attr:`~krrood.patterns.dataclass_association_with_delegation.DataclassAssociationWithDelegation.associated_object`.
        """
        return tuple(
            field_
            for field_ in fields(cls)
            if field_.name not in DerivedAssociation.declared_field_names()
        )

    @classmethod
    def symbolic_additional_features(
        cls, *, symbolic_object: SymbolicVariable | MappedVariable
    ) -> list[MappedVariable]:
        """
        :param symbolic_object: The symbolic variable that stands for a described object.
        :return: A symbolic variable for every additional feature of the object.
        """
        symbolic_definition = symbolic_object._get_mapped_variable_(
            type_=DerivedAssociationValue, _association_class_=cls
        )
        return [
            getattr(symbolic_definition, field_.name)
            for field_ in cls.additional_feature_fields()
        ]

    # %% aggregation statistics

    @classmethod
    def _registered_names_for_field(cls, *, field_name: str) -> set[str]:
        """
        Collect the names of all statistics registered for ``field_name`` across the MRO
        so inherited registrations are included.

        :param field_name: The exchangeable-part field to look up.
        :return: Names of all callables registered under ``field_name``.
        """
        names: set[str] = set()
        for ancestor in cls.__mro__:
            if not issubclass(ancestor, FeatureDefinition):
                continue
            for func in ancestor.aggregation_registry[field_name]:
                names.add(func.__name__)
        return names

    @classmethod
    def aggregation_features_of_field(cls, *, field_name: str) -> list[Callable]:
        """
        All methods on this class marked with :func:`aggregation_statistic` for
        ``field_name``.

        :param field_name: The exchangeable-part field to look up.
        :return: The marked callable methods for the given field, sorted alphabetically
            by name.
        """
        registered = cls._registered_names_for_field(field_name=field_name)
        return [
            func
            for _, func in inspect.getmembers(cls, predicate=inspect.isfunction)
            if func.__name__ in registered
        ]

    @classmethod
    def symbolic_features_of_field(cls, *, field_name: str) -> list[MappedVariable]:
        """
        Symbolic variables for the statistic methods that aggregate ``field_name``.

        Requires no domain object, so the features of an already fitted model can be
        recreated from the class alone.

        :param field_name: The exchangeable-part field to look up.
        :return: One :class:`~krrood.entity_query_language.core.mapped_variable.MappedVariable`
            per matching statistic method, in alphabetical order.
        """
        definition_variable = variable(cls, [])
        return [
            getattr(definition_variable, func.__name__)()
            for func in cls.aggregation_features_of_field(field_name=field_name)
        ]

    def aggregation_statistics_of_field(self, *, field_name: str) -> dict[str, Any]:
        """
        :param field_name: The exchangeable-part field to aggregate.
        :return: The value of every statistic of the field for the described object, by
            the name of its method.
        """
        return {
            func.__name__: feature.apply_mapping_on_external_root(instance=self)
            for func, feature in zip(
                self.aggregation_features_of_field(field_name=field_name),
                self.symbolic_features_of_field(field_name=field_name),
            )
        }

    def latent_variable_values(
        self, *, field_name: str, latent_variables: list[Variable]
    ) -> dict[Variable, Any]:
        """
        Evaluate the aggregation statistics of one exchangeable-part field that are
        latent variables of a model.

        :param field_name: The exchangeable-part field whose statistics are evaluated.
        :param latent_variables: Latent variables that define which statistics are
            relevant, matched by name.
        :return: A mapping from matched latent variables to their observed values; a
            statistic whose value is no value of its variable is left out, so it stays
            undetermined.
        """
        latent_variable_by_name = {
            latent_variable.name: latent_variable
            for latent_variable in latent_variables
        }
        statistics = {}
        for feature in self.symbolic_features_of_field(field_name=field_name):
            if feature._name_ not in latent_variable_by_name:
                continue
            value = feature.apply_mapping_on_external_root(instance=self)
            latent_variable = latent_variable_by_name[feature._name_]
            try:
                latent_variable.make_value(value=value)
            except (ValueError, TypeError):
                logger.info(
                    "Could not determine the value of the aggregation statistic %s; it is left undetermined.",
                    latent_variable.name,
                )
                continue
            statistics[latent_variable] = value
        return statistics
