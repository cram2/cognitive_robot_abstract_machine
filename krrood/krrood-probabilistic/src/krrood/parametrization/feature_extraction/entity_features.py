"""
The features a model tells apart the objects of an entity class by: objects of a world
that a pattern refers to rather than builds, so a value of such a field is chosen among
the objects of the current world instead of constructed.
"""

from __future__ import annotations

import functools
from abc import ABC, abstractmethod
from dataclasses import dataclass

from typing_extensions import Generic, TypeVar

from krrood.entity_query_language.core.mapped_variable import MappedVariable
from krrood.entity_query_language.core.variable import Variable
from krrood.patterns.classproperty import classproperty
from krrood.patterns.specificity_ranking import concrete_subclasses
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric

TEntity = TypeVar("TEntity", bound=object)
"""
The class whose objects an :class:`EntityFeatures` describes.
"""

# %% features of entities


@dataclass(kw_only=True, frozen=True)
class EntityFeature:
    """
    An attribute a model learns of the objects of an entity class.
    """

    attribute_names: tuple[str, ...]
    """
    The names of the attributes that lead from an entity to the feature.
    """

    value_type: type
    """
    The type a variable of the feature ranges over.
    """


@dataclass(kw_only=True)
class EntityFeatures(Generic[TEntity], SubClassSafeGeneric, ABC):
    """
    The attributes a model learns of the objects of an entity class, in place of the
    objects they lead to, which a model never learns as parts of what it builds.

    A subclass binds ``TEntity`` and declares :attr:`features`; it describes the
    subclasses of its entity class too, wherever a model is given it.
    """

    @classproperty
    @abstractmethod
    def features(cls) -> tuple[EntityFeature, ...]:
        """
        The features of an entity.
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
        result = []
        for feature in cls.features:
            symbolic_feature = functools.reduce(
                getattr, feature.attribute_names, symbolic_entity
            )
            symbolic_feature._type_ = feature.value_type
            result.append(symbolic_feature)
        return result
