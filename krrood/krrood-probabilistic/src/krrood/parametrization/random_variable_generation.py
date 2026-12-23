"""
Generating the fields a pattern does not state as random variables of a model.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import UnionType

from typing_extensions import Any, get_args

from krrood.class_diagrams.factory_parameter import FactoryParameter
from krrood.entity_query_language.query.match import Match
from krrood.entity_query_language.query.unstated_field_generation import (
    UnstatedFieldGeneration,
)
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
        Unlike :meth:`~UnstatedFieldGeneration.value_to_generate`, a field holding a
        class stored through an alternative mapping is generated as a pattern of the
        mapping, whose fields the model learned.
        """
        mapping = (
            None
            if unstated_field.dataclass_type is None
            else get_alternative_mapping(unstated_field.dataclass_type)
        )
        if mapping is None:
            return super().value_to_generate(unstated_field=unstated_field)
        return Match(
            _factory_=mapping,
            _declared_type_=unstated_field.dataclass_type,
            _value_conversion_=mapping.to_domain_object,
        )()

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
