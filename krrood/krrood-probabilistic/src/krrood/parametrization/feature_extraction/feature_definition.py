"""
The definition of what a model learns of the objects of a class, where the fields of the
class do not say it themselves.
"""

from __future__ import annotations

from dataclasses import Field, dataclass, fields, is_dataclass
from functools import lru_cache

from typing_extensions import Self, TypeVar

from krrood.entity_query_language.core.mapped_variable import (
    Attribute,
    DerivedAssociationValue,
    MappedVariable,
)
from krrood.entity_query_language.core.variable import Variable as SymbolicVariable
from krrood.entity_query_language.factories import variable
from krrood.ormatic.data_access_objects.helper import get_alternative_mapping
from krrood.parametrization.feature_extraction.exceptions import (
    InvalidExcludedFeatureError,
)
from krrood.patterns.classproperty import classproperty
from krrood.patterns.dataclass_association_with_delegation import DerivedAssociation

TDescribedObject = TypeVar("TDescribedObject", bound=object)
"""
The class whose objects a :class:`FeatureDefinition` describes.
"""

# %% the definition


@dataclass(kw_only=True, eq=False)
class FeatureDefinition(DerivedAssociation[TDescribedObject]):
    """
    What a model learns of an object besides its own fields, and which of them it does
    not learn: a subclass adds features as fields, derives them from the object in
    :meth:`from_instance` and names the fields to leave out in :meth:`excluded_features`.
    """

    @classmethod
    def family_root(cls) -> type[FeatureDefinition]:
        """
        Unlike :meth:`DerivedAssociation.family_root`, feature definitions form a
        family, so a described class has at most one.
        """
        return FeatureDefinition

    @classmethod
    def from_instance(cls, *, instance: TDescribedObject) -> Self:
        """
        Unlike :meth:`DerivedAssociation.from_instance`, implemented for a definition
        without additional features; one that has any overrides it.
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
            excluded field leads to is learned either.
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
            if not (
                isinstance(feature, Attribute)
                and isinstance(feature._child_, SymbolicVariable)
                and feature._attribute_name_ in field_names
            ):
                raise InvalidExcludedFeatureError(
                    definition=cls, excluded_feature=feature
                )
        return frozenset(feature._attribute_name_ for feature in excluded_features)

    # %% additional features

    @classmethod
    def additional_feature_fields(cls) -> tuple[Field, ...]:
        """
        :return: The fields that are features, which are all but the
            :attr:`~DerivedAssociation.associated_object`.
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
        :return: A symbolic variable for every additional feature of the object, named
            as if the object declared it.
        """
        symbolic_definition = symbolic_object._get_mapped_variable_(
            type_=DerivedAssociationValue, _association_class_=cls
        )
        return [
            getattr(symbolic_definition, field_.name)
            for field_ in cls.additional_feature_fields()
        ]
