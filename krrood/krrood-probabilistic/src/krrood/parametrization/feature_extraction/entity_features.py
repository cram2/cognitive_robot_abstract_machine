"""
The features a model tells apart the objects of an entity class by: objects of a world
that a pattern refers to rather than builds, so a value of such a field is chosen among
the objects of the current world instead of constructed.
"""

from __future__ import annotations

from abc import ABC
from dataclasses import Field, dataclass, fields

from typing_extensions import TypeVar

from krrood.entity_query_language.core.mapped_variable import (
    Conversion,
    MappedVariable,
)
from krrood.entity_query_language.core.variable import Variable
from krrood.patterns.dataclass_association_with_delegation import DerivedAssociation
from krrood.patterns.specificity_ranking import concrete_subclasses

TEntity = TypeVar("TEntity", bound=object)
"""
The class whose objects an :class:`EntityFeatures` describes.
"""

# %% features of entities


@dataclass(kw_only=True, eq=False)
class EntityFeatures(DerivedAssociation[TEntity], ABC):
    """
    The data a model learns of an entity in place of the entity.

    Each feature is a field, whose value :meth:`from_instance` derives from the entity.
    A subclass binds ``TEntity`` and describes the subclasses of its entity class too.
    """

    entity: TEntity
    """
    The entity the features describe.
    """

    @classmethod
    def associated_object_field_name(cls) -> str:
        return "entity"

    @classmethod
    def feature_fields(cls) -> tuple[Field, ...]:
        """
        :return: The fields that are features, which are all but :attr:`entity`.
        """
        return tuple(
            field_
            for field_ in fields(cls)
            if field_.name != cls.associated_object_field_name()
        )

    @classmethod
    def describes_every_object_of(cls, *, entity_class: type) -> bool:
        """
        :param entity_class: A class, such as the type of a field.
        :return: Whether every object of the class is an entity: the class has entity
            features, or it has concrete subclasses, as a mixin does, and each of them
            has.
        """
        if cls.class_for(domain_class=entity_class) is not None:
            return True
        subclasses = concrete_subclasses(entity_class)
        return bool(subclasses) and all(
            cls.class_for(domain_class=subclass) is not None for subclass in subclasses
        )

    @classmethod
    def symbolic_features(
        cls, *, symbolic_entity: Variable | MappedVariable
    ) -> list[MappedVariable]:
        """
        :param symbolic_entity: The symbolic variable that stands for an entity.
        :return: A symbolic variable for every feature of the entity.
        """
        symbolic_features = symbolic_entity._get_mapped_variable_(
            type_=Conversion, _conversion_=cls.from_instance
        )
        return [
            getattr(symbolic_features, field_.name) for field_ in cls.feature_fields()
        ]
