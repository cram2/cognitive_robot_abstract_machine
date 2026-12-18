"""
Adapter from an EQL ``Match`` and the name of an attribute to RDR attribute inference:

the match's stated values filter its domain into the cases an RDR backend fills, as in
``an(Animal)(hair=True).from_(animals)`` with the target ``species``. Only a single,
scalar attribute is inferred.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import Any, Iterator

from krrood.symbol_graph.symbol_graph import SymbolGraph
from krrood.entity_query_language.core.variable import Variable
from krrood.entity_query_language.query.match import Match
from krrood.entity_query_language.rdr.exceptions import (
    UndeclaredInferenceTarget,
    UnsupportedInferenceTarget,
)

# %% match parser


@dataclass(kw_only=True)
class RippleDownRulesMatchParser:
    """
    Reads a :class:`Match` for RDR-based inference of one attribute of its cases.
    """

    match: Match
    """
    The query whose matching instances are the cases.
    """

    target_attribute_name: str
    """
    The name of the single-valued field of the case type to infer.
    """

    def __post_init__(self) -> None:
        """
        :raises UndeclaredInferenceTarget: If the target is not a field of the case type.
        :raises UnsupportedInferenceTarget: If the target holds a collection.
        """
        self._guard_single_valued()
        self.match.resolve()

    @property
    def case_type(self) -> type:
        """
        The type whose instances are being completed (e.g. ``Animal``).
        """
        return self.match._type_

    @property
    def variable(self) -> Variable:
        """
        The EQL variable the query ranges over.
        """
        return self.match._variable_

    def filtered_cases(self) -> Iterator[Any]:
        """
        Lazily yield the domain instances that satisfy the values the match states.
        """
        return self.match.evaluate()

    def _guard_single_valued(self) -> None:
        """
        :raises UndeclaredInferenceTarget: If the target is not a declared field of the
            case type.
        :raises UnsupportedInferenceTarget: If the target's field holds a collection.
        """
        wrapped_field = SymbolGraph().class_diagram.find_field(
            clazz=self.case_type, name=self.target_attribute_name
        )
        if wrapped_field is None:
            raise UndeclaredInferenceTarget(
                case_type=self.case_type, attribute_name=self.target_attribute_name
            )
        if wrapped_field.holds_collection:
            raise UnsupportedInferenceTarget(
                case_type=self.case_type, attribute_name=self.target_attribute_name
            )
