"""
What the verbalization of a match says: what it selects, the values its pattern states
or leaves to predict, grouped by the object they belong to, and its where conditions.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass


from krrood.entity_query_language.core.base_expressions import SymbolicExpression
from krrood.entity_query_language.core.expression_structure import walk_chain
from krrood.entity_query_language.core.mapped_variable import Attribute
from krrood.entity_query_language.core.variable import Literal
from krrood.entity_query_language.operators.comparator import Comparator
from krrood.entity_query_language.query.match import AttributeMatch, Match
from krrood.entity_query_language.verbalization.grammar.framework.planner import Planner
from krrood.entity_query_language.verbalization.microplanning.coordination import (
    OwnedPayload,
    group_by_owner,
)


@dataclass(kw_only=True, frozen=True)
class AttributeAssignment:
    """
    One ``object.attribute == value`` equality from a match's construction pattern.
    """

    attribute: Attribute
    """
    The matched attribute (``position.x``).
    """

    value: SymbolicExpression
    """
    The value the attribute is equated to.
    """

    is_predicted: bool
    """
    ``True`` when the value is ``...`` (Ellipsis) — the attribute is to be generated,
    verbalised as *"predict …"* rather than an equality.
    """

    comparator: Comparator | None
    """
    The source ``attribute == value`` equality, so an ungrouped concrete assignment can
    be said through the shared comparator-predicate path (and pronominalised by
    coreference) rather than a hand-built genitive; ``None`` for a predicted attribute.
    """


@dataclass(kw_only=True, frozen=True)
class AttributeGroup:
    """
    The equality assignments that share one object — e.g. the *x*, *y*, *z* of one
    position — so they can be aggregated into *"x, y, and z of the position are 1, 2,
    and 3 respectively"*.
    """

    object: SymbolicExpression
    """
    The object whose attributes these are — the selection itself for a direct attribute,
    or a sub-object chain (``pose.position``) for a nested match's attributes.
    """

    assignments: list[AttributeAssignment]
    """
    The attribute assignments on *object*, in construction order.
    """

    @property
    def concrete(self) -> list[AttributeAssignment]:
        """:return: The assignments with a concrete value (the *"given that …"* part).

        >>> from krrood.entity_query_language.verbalization.grammar.match.planner import MatchPlanner
        >>> robot = a(Robot)(name="R2", operational=True)
        >>> ProbabilisticBackend().state_fields_to_generate(expression=robot)
        >>> plan = MatchPlanner(node=robot).plan()
        >>> len(plan.groups[0].concrete)
        2
        """
        return [a for a in self.assignments if not a.is_predicted]

    @property
    def predicted(self) -> list[AttributeAssignment]:
        """:return: The assignments left to be generated (the *"predict …"* part).

        >>> from krrood.entity_query_language.verbalization.grammar.match.planner import MatchPlanner
        >>> robot = a(Robot)(name="R2", operational=True)
        >>> ProbabilisticBackend().state_fields_to_generate(expression=robot)
        >>> plan = MatchPlanner(node=robot).plan()
        >>> len(plan.groups[0].predicted)
        1
        """
        return [a for a in self.assignments if a.is_predicted]


@dataclass(kw_only=True, frozen=True)
class MatchPlan:
    """
    The *what to say* decomposition of a match: what it selects, the grouped
    construction-pattern equalities, and the free ``where`` conditions.

    A match carries no selective/generative distinction of its own — a domain-less match can
    still resolve selectively via the ``SymbolGraph`` (see :func:`~krrood.entity_query_language.factories.variable`)
    — so the opening verb is decided solely by the backend given to ``verbalize_expression``
    (:class:`~krrood.entity_query_language.verbalization.context.MicroplanningServices.performative_override`),
    defaulting to *"Generate"* when none is given. See :class:`MatchAssembler`.
    """

    selection: SymbolicExpression
    """
    The variable the match constructs/selects.
    """

    groups: list[AttributeGroup]
    """
    Single-hop construction equalities, grouped by their object.
    """

    other_conditions: list[SymbolicExpression]
    """
    Construction conditions that don't group (multi-hop chains, type filters); rendered
    as individual *"given that"* points.
    """

    where_conditions: list[SymbolicExpression]
    """
    The conditions added via ``.where(...)``.

    The plan only classifies them as the ``where`` part; deciding how to say a list of
    conditions (including folding bound pairs into a *between*) belongs to the condition
    verbalizer, not here.
    """


@dataclass(kw_only=True)
class MatchPlanner(Planner[Match, MatchPlan]):
    """
    Decompose a ``Match`` into a ``MatchPlan``: split the construction-pattern
    equalities (which become *"given that"*) from the ``where`` conditions, and
    aggregate the single-hop equalities by their object so related attributes
    (a position's x/y/z) verbalise together.

    Reference: :cite:t:`reiter2000building` — content determination + aggregation (microplanning).

    >>> plan = MatchPlanner(node=a(Robot)(name="R2", battery=80)).plan()
    >>> len(plan.groups), len(plan.groups[0].assignments)
    (1, 2)
    """

    def plan(self) -> MatchPlan:
        """:return: The match plan.

        >>> plan = MatchPlanner(node=a(Robot)(name="R2", battery=80)).plan()
        >>> (type(plan.selection).__name__, len(plan.groups))
        ('Variable', 1)
        """
        match = self.node
        match.resolve()
        # Aggregate single-hop equalities by their object via the shared owner-grouping primitive;
        # conditions that are not such an equality (``_classify_equality`` → ``None``) are the remainder.
        predicted = [
            attribute_match
            for attribute_match in match._matches_with_variables_
            if attribute_match.is_assigned_to_ellipsis
            and attribute_match.index_access is None
        ]
        classified = {
            **{
                id(condition): self._classify_equality(condition=condition)
                for condition in match._conditions_
            },
            **{
                id(attribute_match): self._classify_predicted_attribute(
                    attribute_match=attribute_match
                )
                for attribute_match in predicted
            },
        }
        owner_groups, other = group_by_owner(
            [*match._conditions_, *predicted], lambda item: classified[id(item)]
        )
        groups = [
            AttributeGroup(object=group.owner, assignments=group.items)
            for group in owner_groups
        ]
        return MatchPlan(
            selection=match._variable_,
            groups=groups,
            other_conditions=other,
            where_conditions=list(match._where_conditions_),
        )

    @staticmethod
    def _classify_predicted_attribute(
        *,
        attribute_match: AttributeMatch,
    ) -> OwnedPayload[AttributeAssignment]:
        """
        :param attribute_match: An attribute, not an element of a list, the pattern
            assigns ``...``.
        :return: The assignment, owned by the attribute's immediate owner, as
            :meth:`_classify_equality` groups an equality.
        """
        chain, root = walk_chain(attribute_match.attribute)
        return OwnedPayload(
            owner=chain[-2] if len(chain) >= 2 else root,
            payload=AttributeAssignment(
                attribute=chain[-1],
                value=attribute_match.assigned_variable,
                is_predicted=True,
                comparator=None,
            ),
        )

    @staticmethod
    def _classify_equality(
        *,
        condition: SymbolicExpression,
    ) -> OwnedPayload[AttributeAssignment] | None:
        """
        :param condition: A construction-pattern condition.
        :return: The assignment, owned by its object, when *condition* is an attribute equality
            (``object.attr == value``) — grouping by the attribute's immediate owner so a nested
            match's attributes aggregate per sub-object (``pose.position.x/y/z`` group under
            ``pose.position``) — else ``None`` (a non-equality or non-attribute condition).

        >>> MatchPlanner._classify_equality(condition=variable(Robot, []).battery > 50) is None
        True
        >>> owned = MatchPlanner._classify_equality(condition=variable(Robot, []).name == "R2")
        >>> owned.payload.is_predicted
        False
        """
        if not (
            isinstance(condition, Comparator) and condition.operation is operator.eq
        ):
            return None
        chain, root = walk_chain(condition.left)
        if not chain or not isinstance(chain[-1], Attribute):
            return None
        # The attribute's owner is the previous hop (``pose.position`` for ``pose.position.x``), or
        # the chain root for a direct attribute (``pose.frame``); group the assignments by it.
        value = condition.right
        return OwnedPayload(
            owner=chain[-2] if len(chain) >= 2 else root,
            payload=AttributeAssignment(
                attribute=chain[-1],
                value=value,
                is_predicted=isinstance(value, Literal) and value._value_ is Ellipsis,
                comparator=condition,
            ),
        )
