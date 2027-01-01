"""
Pairwise disjoint simple events a circuit is truncated to together.
"""

from __future__ import annotations

import functools
from collections.abc import Iterable
from dataclasses import dataclass

from krrood.random_events.product_algebra import SimpleEvent
from krrood.random_events.sigma_algebra import AbstractCompositeSet
from krrood.random_events.variable import Variable
from sortedcontainers import SortedSet


@dataclass(kw_only=True)
class DisjointSimpleEvents:
    """
    Pairwise disjoint simple events over the same variables.
    """

    simple_events: list[SimpleEvent]
    """
    The events, at least one.
    """

    def __len__(self) -> int:
        """
        :return: The number of events.
        """
        return len(self.simple_events)

    @functools.cached_property
    def varying_variables(self) -> SortedSet[Variable]:
        """
        :return: The variables some of the events assign differently. Every other
            variable is independent of which of the events holds.
        """
        first, *others = self.simple_events
        return SortedSet(
            variable
            for variable, assignment in first.items()
            if any(other[variable] != assignment for other in others)
        )

    def is_scope_split(self, *, variables: Iterable[Variable]) -> bool:
        """
        :param variables: The variables of a part of a circuit.
        :return: Whether the part holds some but not all of the varying variables, so
            that it has to be known for every event on its own.
        """
        varying = self.varying_variables.intersection(variables)
        return 0 < len(varying) < len(self.varying_variables)

    def distinct_events(self, *, variables: Iterable[Variable]) -> list[SimpleEvent]:
        """
        :param variables: Variables the events do not split.
        :return: Events that are disjoint over the variables and have the same union.
        """
        if self.varying_variables.isdisjoint(variables):
            return self.simple_events[:1]
        return self.simple_events

    def allowed_values(self, *, variable: Variable) -> AbstractCompositeSet:
        """
        :param variable: A variable of the events.
        :return: The values of the variable any of the events allows.
        """
        assignments = [event[variable] for event in self.simple_events]
        if len(assignments) == 1:
            return assignments[0]
        return (
            type(assignments[0])
            .from_simple_sets(
                *(
                    simple_set
                    for assignment in assignments
                    for simple_set in assignment.simple_sets
                )
            )
            .make_disjoint()
        )
