"""
The features a model tells apart the objects of an entity class by: objects of a world
that a pattern refers to rather than builds, so a value of such a field is chosen among
the objects of the current world instead of constructed.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, fields

from typing_extensions import Generic, Self, TypeVar

from krrood.entity_query_language.core.mapped_variable import (
    Conversion,
    MappedVariable,
)
from krrood.entity_query_language.core.variable import Variable
from krrood.patterns.specificity_ranking import concrete_subclasses
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric

TEntity = TypeVar("TEntity", bound=object)
"""
The class whose objects an :class:`EntityFeatures` describes.
"""

# %% features of entities


@dataclass(kw_only=True)
class EntityFeatures(Generic[TEntity], SubClassSafeGeneric, ABC):
    """
    The data a model learns of an object of an entity class in place of the object:
    each feature is a field, whose value :meth:`from_instance` derives from the object.
    A subclass binds ``TEntity`` and describes the subclasses of its entity class too.
    """

    @classmethod
    @abstractmethod
    def from_instance(cls, *, instance: TEntity) -> Self:
        """
        :param instance: An object of the entity class.
        :return: The features of the object.
        """

    @staticmethod
    def find_declaration(
        *, entity_class: type, declarations: tuple[type[EntityFeatures], ...]
    ) -> type[EntityFeatures] | None:
        """
        :param entity_class: A class.
        :param declarations: The entity features to look among.
        :return: The one of them declared for the most specific ancestor of the class;
            ``None`` if the class is no entity class for them.
        """
        for ancestor in entity_class.__mro__:
            for declaration in declarations:
                if (
                    declaration.get_type_of_generic_parameter(parameter=TEntity)
                    is ancestor
                ):
                    return declaration
        return None

    @staticmethod
    def declares_objects_of(
        *, entity_class: type, declarations: tuple[type[EntityFeatures], ...]
    ) -> bool:
        """
        :param entity_class: A class, such as the type of a field.
        :param declarations: The entity features to look among.
        :return: Whether every object of the class is an entity of the declarations:
            the class is an entity class for them, or it has concrete subclasses, as a
            mixin does, and each of them is one.
        """
        if (
            EntityFeatures.find_declaration(
                entity_class=entity_class, declarations=declarations
            )
            is not None
        ):
            return True
        subclasses = concrete_subclasses(entity_class)
        return bool(subclasses) and all(
            EntityFeatures.find_declaration(
                entity_class=subclass, declarations=declarations
            )
            is not None
            for subclass in subclasses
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
        return [getattr(symbolic_features, field_.name) for field_ in fields(cls)]
