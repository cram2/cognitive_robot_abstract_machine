"""
The check of instances constructed for a pattern against everything the pattern states.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import cached_property

from typing_extensions import Generic, TYPE_CHECKING, TypeVar

from krrood.entity_query_language.core.base_expressions import Bindings
from krrood.entity_query_language.query.match import Match
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric

if TYPE_CHECKING:
    from krrood.entity_query_language.query.query import Entity

T = TypeVar("T")

# %% selecting the constructed instances a pattern would select


@dataclass(kw_only=True)
class PatternSelection:
    """
    The query that selects the objects satisfying one pattern of a match.
    """

    constructed_pattern: Match
    """
    The pattern an object is constructed for.
    """

    stating_pattern: Match
    """
    The pattern that has the conditions: the constructed one, or one it is a copy of.
    """

    @cached_property
    def selection(self) -> Entity:
        """
        The selection of the objects that satisfy the :attr:`stating_pattern`.
        """
        return self.stating_pattern._select_satisfying_(instances=[])

    def selects_constructed_object(self, *, bindings: Bindings) -> bool:
        """
        :param bindings: The object constructed for every pattern, keyed by the
            identifier of its variable.
        :return: Whether the object constructed for the pattern, if any, satisfies it.
        """
        variable_id = self.constructed_pattern._variable_._id_
        if variable_id not in bindings:
            return True
        selection = self.selection
        self.stating_pattern._variable_._update_domain_(domain=[bindings[variable_id]])
        return any(True for _ in selection._evaluate_natively_())


@dataclass(kw_only=True)
class ConstructedInstances(Generic[T], SubClassSafeGeneric):
    """
    Constructs the instances of a pattern that the pattern, every pattern nested in it
    and those they are copies of would select.
    """

    pattern: Match[T]
    """
    The pattern the instances are constructed for.
    """

    @cached_property
    def pattern_selections(self) -> list[PatternSelection]:
        """
        The selection of the instance itself and of each of its parts that has
        conditions.
        """
        return [
            PatternSelection(constructed_pattern=pattern, stating_pattern=stating)
            for pattern in self.patterns_within(pattern=self.pattern)
            for stating in pattern._matches_copied_from_
            if stating._where_conditions_ or stating is self.pattern
        ]

    @staticmethod
    def patterns_within(*, pattern: Match) -> Iterator[Match]:
        """
        :param pattern: A pattern.
        :return: The pattern and every pattern nested in it.
        """
        yield pattern
        for nested_pattern in pattern._nested_patterns_:
            yield from ConstructedInstances.patterns_within(pattern=nested_pattern)

    def satisfying_instances(self, *, rows: Iterable[Bindings]) -> Iterator[T]:
        """
        :param rows: The values of the variables of the pattern, for every instance.
        :return: The instances constructed from them that satisfy the pattern.
        """
        for bindings in rows:
            constructed = dict(bindings)
            instance = self.pattern._construct_instance_from_bindings_(
                bindings=constructed
            )
            if all(
                selection.selects_constructed_object(bindings=constructed)
                for selection in self.pattern_selections
            ):
                yield instance
