"""
Generating the fields a pattern does not state as random variables of a model.
"""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass
from types import UnionType

from typing_extensions import Any, get_args

from krrood.class_diagrams.factory_parameter import FactoryParameter
from krrood.entity_query_language.query.match import Match
from krrood.entity_query_language.query.unstated_field_generation import (
    UnstatedFieldGeneration,
)
from krrood.ormatic.data_access_objects.alternative_mappings import AlternativeMapping
from krrood.ormatic.data_access_objects.helper import get_alternative_mapping
from krrood.random_events.variable import (
    is_class_type,
    is_variable_type,
    most_appropriate_variable_type,
)

# %% generating unstated fields


@dataclass(kw_only=True)
class RandomVariableGeneration(UnstatedFieldGeneration):
    """
    Generating the unstated fields of a pattern as random variables of a model.
    """

    def can_generate(self, *, unstated_field: FactoryParameter) -> bool:
        """
        A field of a type a random variable takes can be generated, a field declared to
        hold a class, ``type[X]``, as one over the classes it allows.
        """
        declared_class_type = self.type_without_union(
            type_=unstated_field.resolved_type
        )
        value_type = (
            declared_class_type
            if is_class_type(declared_class_type)
            else self.type_without_union(type_=unstated_field.type_endpoint)
        )
        return not unstated_field.holds_collection and is_variable_type(value_type)

    def chooses_instance(self, *, pattern: Match) -> bool:
        """
        Unlike :meth:`~UnstatedFieldGeneration.chooses_instance`, a pattern ranging over
        a domain chooses one of its instances, by the features a model learned of them.
        """
        return pattern._domain_ is not None

    def value_to_generate(self, *, unstated_field: FactoryParameter) -> Any:
        """
        Unlike :meth:`~UnstatedFieldGeneration.value_to_generate`, a field whose class
        :meth:`leaves_class_open` is left as ``...``, and a field holding a class stored
        through an alternative mapping is generated as a pattern of the mapping.
        """
        if self.leaves_class_open(unstated_field=unstated_field):
            return ...
        mapping = (
            None
            if unstated_field.dataclass_type is None
            else get_alternative_mapping(unstated_field.dataclass_type)
        )
        if mapping is None:
            return super().value_to_generate(unstated_field=unstated_field)
        return self.mapping_pattern(
            mapping=mapping, domain_class=unstated_field.dataclass_type
        )

    def value_of_generated_part(self, *, part: Match) -> Match:
        """
        :param part: The pattern of a part of a relation whose structure was generated,
            which states none of its fields.
        :return: What the relation holds for the part: the pattern itself, or a pattern
            of the mapping for a part of a class stored through an alternative mapping.
        """
        mapping = get_alternative_mapping(part._type_)
        if mapping is None:
            return part
        return self.mapping_pattern(mapping=mapping, domain_class=part._type_)

    @staticmethod
    def mapping_pattern(
        *, mapping: type[AlternativeMapping], domain_class: type
    ) -> Match:
        """
        :param mapping: The alternative mapping a class is stored through.
        :param domain_class: The class.
        :return: A pattern of the mapping, whose fields a model learned, that stands for
            instances of the class.
        """
        return Match(
            _factory_=mapping,
            _declared_type_=domain_class,
            _value_conversion_=mapping.to_domain_object,
        )()

    def leaves_class_open(self, *, unstated_field: FactoryParameter) -> bool:
        """
        :param unstated_field: A field a pattern does not state.
        :return: Whether the field is left as ``...`` for a model of structures to
            generate the class of its object, which it does for none here.
        """
        return False

    @staticmethod
    def declares_itself_abstract(*, unstated_field: FactoryParameter) -> bool:
        """
        :param unstated_field: A field a pattern does not state.
        :return: Whether the field holds a dataclass that derives from :class:`ABC`
            itself, so only its subclasses are built.
        """
        return (
            unstated_field.dataclass_type is not None
            and ABC in unstated_field.dataclass_type.__bases__
        )

    @staticmethod
    def type_without_union(*, type_: Any) -> Any:
        """
        :param type_: A declared type.
        :return: The one type of it a random variable ranges over: for a union holding
            one ``type[X]``, such as ``type[X] | None``, that ``type[X]``.
        """
        if not isinstance(type_, UnionType):
            return type_
        types = get_args(type_)
        class_types = [member for member in types if is_class_type(member)]
        if len(class_types) == 1:
            return class_types[0]
        return most_appropriate_variable_type(types)


@dataclass(kw_only=True)
class RelationGeneration(RandomVariableGeneration):
    """
    Generating the unstated fields of a pattern for a model that also gives the
    structures of relations, so an unstated relation is generated as well.
    """

    def can_generate(self, *, unstated_field: FactoryParameter) -> bool:
        """
        Unlike :meth:`RandomVariableGeneration.can_generate`, a relation can be
        generated as well.
        """
        return unstated_field.holds_collection or super().can_generate(
            unstated_field=unstated_field
        )

    def leaves_class_open(self, *, unstated_field: FactoryParameter) -> bool:
        """
        Unlike :meth:`RandomVariableGeneration.leaves_class_open`, a field of a
        dataclass that :meth:`declares_itself_abstract` is left open.
        """
        return self.declares_itself_abstract(unstated_field=unstated_field)
