"""
Which fields a pattern does not state are generated with the instances of the pattern.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from typing_extensions import Any

from krrood.entity_query_language.exceptions import UnstatedFieldCannotBeGenerated
from krrood.entity_query_language.core.base_expressions import HasExpression
from krrood.entity_query_language.query.match import Match
from krrood.class_diagrams.factory_parameter import FactoryParameter
from krrood.entity_query_language.query.unstated_fields import UnstatedFieldTreatment

# %% generating unstated fields


@dataclass(kw_only=True)
class UnstatedFieldGeneration(ABC):
    """
    Generating instances of patterns, which fills the fields a pattern does not state.
    """

    unstated_field_treatment: UnstatedFieldTreatment = (
        UnstatedFieldTreatment.OVERWRITE_DEFAULTS
    )
    """
    Which unstated fields are generated, in a pattern whose fields were not generated
    before; a pattern's fields are generated once.
    """

    @abstractmethod
    def can_generate(self, *, unstated_field: FactoryParameter) -> bool:
        """
        :param unstated_field: A field a pattern does not state.
        :return: Whether values of the field can be generated.
        """

    def value_to_generate(self, *, unstated_field: FactoryParameter) -> Any:
        """
        :param unstated_field: A field a pattern does not state and that is generated.
        :return: What the pattern states for the field: ``...``, or a pattern of the
            dataclass the field holds.
        """
        if unstated_field.dataclass_type is None:
            return ...
        return Match(_factory_=unstated_field.dataclass_type)()

    def chooses_instance(self, *, pattern: Match) -> bool:
        """
        :param pattern: A pattern nested in another one.
        :return: Whether the instance of the pattern is chosen among the instances it
            ranges over, rather than built from generated fields.
        """
        return False

    def generates(
        self, *, unstated_field: FactoryParameter, treatment: UnstatedFieldTreatment
    ) -> bool:
        """
        :param unstated_field: A field a pattern does not state.
        :param treatment: The treatment of unstated fields that holds for the pattern.
        :return: Whether the field is generated, a field holding a dataclass as a nested
            pattern; a field that is not generated keeps its default, or is ``None`` without
            one.
        :raises UnstatedFieldCannotBeGenerated: If the field can be neither generated nor left
            to its default or ``None``.
        """
        if treatment.leaves_unset(unstated_field=unstated_field):
            return False
        if unstated_field.dataclass_type is not None:
            return True
        if self.can_generate(unstated_field=unstated_field):
            return True
        if unstated_field.can_be_omitted:
            return False
        raise UnstatedFieldCannotBeGenerated(
            owner_type=unstated_field.owner_type, field_name=unstated_field.name
        )

    def state_fields_to_generate(self, *, expression: HasExpression) -> None:
        """
        Leave every field that the patterns of the expression, its alternatives
        included, do not state and that :meth:`generates` to be generated, in nested
        patterns too.

        :param expression: A pattern, alternatives of patterns, or any other expression,
            which states no fields.
        """
        expression._state_fields_to_generate_(generation=self)
