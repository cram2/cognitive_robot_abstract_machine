"""
What a pattern states for a field: a single value, or the elements of a collection,
matched one by one by position or as distinct elements of a set.
"""

from __future__ import annotations

import collections.abc
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import cached_property
from inspect import isclass

from typing_extensions import (
    TYPE_CHECKING,
    AbstractSet,
    Any,
    Collection,
    Iterator,
    Sequence,
    get_origin,
)

from krrood.class_diagrams.collection_kind import CollectionKind
from krrood.entity_query_language.core.base_expressions import (
    Bindings,
    MatchAssignedValue,
)
from krrood.entity_query_language.core.mapped_variable import CanBehaveLikeAVariable
from krrood.entity_query_language.core.variable import Variable
from krrood.entity_query_language.exceptions import (
    SequencePatternForUnorderedCollection,
    StatedElementsBetweenEllipsesInPattern,
)
from krrood.entity_query_language.operators.core_logical_operators import (
    AND,
    chained_logic,
)
from krrood.entity_query_language.operators.logical_quantifiers import (
    ExistsDistinctElements,
    QuantifiedElement,
)
from krrood.entity_query_language.predicate import Length
from krrood.entity_query_language.query.match_expression import (
    AbstractMatchExpression,
)

if TYPE_CHECKING:
    from krrood.entity_query_language.factories import ConditionType
    from krrood.entity_query_language.query.match import AttributeMatch, Match

# %% values a pattern states for a field


@dataclass(kw_only=True)
class ResolvedStatedValue:
    """
    The attribute matches and conditions a value a pattern states for a field resolves
    into.
    """

    attribute_matches: list[AttributeMatch]
    """
    The resolved attribute match of the field, or of every element stated for it.
    """

    conditions: list[ConditionType]
    """
    The conditions that the field has the stated value.
    """


@dataclass(kw_only=True)
class StatedValue(ABC):
    """
    What a pattern states for a field: a single value, or the elements of a collection,
    which are matched one by one.
    """

    @classmethod
    def from_value(cls, *, value: Any) -> StatedValue:
        """
        :param value: The value a pattern states for a field.
        :return: For a collection of
            :attr:`~krrood.class_diagrams.collection_kind.CollectionKind.ELEMENT_SEQUENCE`
            with a pattern, a variable or ``...`` among its elements, a
            :class:`CollectionPattern` if it is a set and a :class:`SequencePattern`
            otherwise; a :class:`SingleStatedValue` for any other value.
        """
        if not isinstance(value, CollectionKind.ELEMENT_SEQUENCE.value) or not any(
            ElementwisePattern.is_matched_alone(element=element) for element in value
        ):
            return SingleStatedValue(value=value)
        if isinstance(value, collections.abc.Set):
            return CollectionPattern(elements=value)
        return SequencePattern(elements=value)

    @staticmethod
    def is_left_open(*, value: Any) -> bool:
        """
        :param value: A value a pattern states for a field or for an element of one.
        :return: Whether it leaves the value open, as ``...`` does.
        """
        return value is ...

    @staticmethod
    def values_within(*, value: Any) -> Iterator[Any]:
        """
        :param value: A value a pattern states for a field.
        :return: The value itself, or those a collection holds at any depth.
        """
        if not isinstance(value, CollectionKind.ELEMENT_SEQUENCE.value):
            yield value
            return
        for element in value:
            yield from StatedValue.values_within(value=element)

    @staticmethod
    def fixes_a_literal(*, value: Any) -> bool:
        """
        :param value: A value a pattern states that is no collection.
        :return: Whether it is a literal other than ``None``, or a pattern that states
            one.
        """
        if isinstance(value, MatchAssignedValue):
            return value._states_a_literal_
        return value is not None and not StatedValue.is_left_open(value=value)

    @property
    @abstractmethod
    def values(self) -> list[Any]:
        """
        The values stated: the value itself, or every element stated for it other than
        ``...``.
        """

    @abstractmethod
    def resolve(
        self, *, match: Match, field_name: str, parent: AbstractMatchExpression
    ) -> ResolvedStatedValue:
        """
        :param match: The match whose pattern states the value.
        :param field_name: The name of the field the value is stated for.
        :param parent: The match whose variable owns the field.
        :return: The attribute matches and conditions the value resolves into.
        """

    @abstractmethod
    def construct_value(
        self, *, attribute_matches: list[AttributeMatch], bindings: Bindings
    ) -> Any:
        """
        :param attribute_matches: The attribute matches :meth:`resolve` gave.
        :param bindings: The values of the pattern's variables, keyed by the identifier
            of the variable assigned to each attribute.
        :return: The value the field takes under the bindings.
        """


@dataclass(kw_only=True)
class SingleStatedValue(StatedValue):
    """
    A value a pattern states for a field as a whole, such as a literal, a variable or a
    nested pattern.
    """

    value: Any
    """
    The value the pattern states.
    """

    @property
    def values(self) -> list[Any]:
        return [self.value]

    def resolve(
        self, *, match: Match, field_name: str, parent: AbstractMatchExpression
    ) -> ResolvedStatedValue:
        attribute_match = match._match_attribute_(
            parent=parent, attribute_name=field_name, assigned_value=self.value
        )
        return ResolvedStatedValue(
            attribute_matches=[attribute_match],
            conditions=list(attribute_match._conditions_),
        )

    def construct_value(
        self, *, attribute_matches: list[AttributeMatch], bindings: Bindings
    ) -> Any:
        return attribute_matches[0].construct_value_from_bindings(bindings=bindings)


@dataclass(kw_only=True)
class ElementwisePattern(StatedValue, ABC):
    """
    The elements a pattern states for a collection, each matched on its own, where a
    ``...`` stands for elements the pattern does not state.
    """

    elements: Collection[Any]
    """
    The collection the pattern states, of
    :attr:`~krrood.class_diagrams.collection_kind.CollectionKind.ELEMENT_SEQUENCE`.
    """

    @staticmethod
    def is_matched_alone(*, element: Any) -> bool:
        """
        :param element: An element a pattern states for a collection.
        :return: Whether it is a pattern, a variable or ``...``, which make a collection
            be matched element by element rather than as one value.
        """
        return StatedValue.is_left_open(value=element) or isinstance(
            element, (AbstractMatchExpression, Variable)
        )

    @property
    def leaves_elements_open(self) -> bool:
        """
        Whether the pattern contains a ``...``.
        """
        return any(StatedValue.is_left_open(value=element) for element in self.elements)

    @property
    def values(self) -> list[Any]:
        return [
            element
            for element in self.elements
            if not StatedValue.is_left_open(value=element)
        ]

    def construct_value(
        self, *, attribute_matches: list[AttributeMatch], bindings: Bindings
    ) -> Any:
        """
        The collection is rebuilt, of the :attr:`constructed_type`, from the value of
        every attribute match.
        """
        return self.constructed_type(
            attribute_match.construct_value_from_bindings(bindings=bindings)
            for attribute_match in attribute_matches
        )

    @property
    def constructed_type(self) -> type:
        """
        The type of the collection built from the elements.
        """
        return type(self.elements)


@dataclass(kw_only=True)
class SequencePattern(ElementwisePattern):
    """
    The elements a pattern states for a list or tuple, in which every ``...`` stands for
    any number of elements, none included, at its place.
    """

    elements: Sequence[Any]
    """
    The list or tuple the pattern states.
    """

    @cached_property
    def stated_elements_by_position(self) -> dict[int, Any]:
        """
        Every element other than ``...``, keyed by its position in a list the pattern
        matches: counted from the start before the first ``...``, and from the end, as a
        negative index, after the last one.

        :raises StatedElementsBetweenEllipsesInPattern: If an element lies between two
            ``...``.
        """
        ellipses = [
            index
            for index, element in enumerate(self.elements)
            if StatedValue.is_left_open(value=element)
        ]
        if not ellipses:
            return dict(enumerate(self.elements))
        if any(
            not StatedValue.is_left_open(value=element)
            for element in self.elements[ellipses[0] : ellipses[-1]]
        ):
            raise StatedElementsBetweenEllipsesInPattern(elements=self.elements)
        after_the_last_ellipsis = self.elements[ellipses[-1] + 1 :]
        return {
            **dict(enumerate(self.elements[: ellipses[0]])),
            **{
                index - len(after_the_last_ellipsis): element
                for index, element in enumerate(after_the_last_ellipsis)
            },
        }

    def resolve(
        self, *, match: Match, field_name: str, parent: AbstractMatchExpression
    ) -> ResolvedStatedValue:
        """
        Every stated element is matched by the element at its position; a ``...`` states
        no element.

        :raises SequencePatternForUnorderedCollection: If the field holds a collection
            without order.
        """
        parameter = match._factory_parameters_.get(field_name)
        collection_class = (
            None if parameter is None else get_origin(parameter.resolved_type)
        )
        if isclass(collection_class) and issubclass(
            collection_class, collections.abc.Set
        ):
            raise SequencePatternForUnorderedCollection(
                match=match, field_name=field_name
            )
        return self.resolve_by_position(
            match=match, field_name=field_name, parent=parent
        )

    def resolve_by_position(
        self, *, match: Match, field_name: str, parent: AbstractMatchExpression
    ) -> ResolvedStatedValue:
        """
        :param match: The match whose pattern states the elements.
        :param field_name: The name of the field they are stated for.
        :param parent: The match whose variable owns the field.
        :return: The match of every stated element with the element at its position, and
            their conditions.
        """
        attribute_matches = [
            match._match_attribute_(
                parent=parent,
                attribute_name=field_name,
                index_access=position,
                assigned_value=element,
            )
            for position, element in self.stated_elements_by_position.items()
        ]
        conditions = [
            condition
            for attribute_match in attribute_matches
            for condition in attribute_match._conditions_
        ]
        if self.leaves_elements_open:
            conditions.append(
                Length(iterable=getattr(parent._variable_, field_name))
                >= len(self.stated_elements_by_position)
            )
        return ResolvedStatedValue(
            attribute_matches=attribute_matches, conditions=conditions
        )


@dataclass(kw_only=True)
class PositionedCollectionPattern(SequencePattern):
    """
    The elements a pattern states for a collection without order, such as a set, each at
    a position of its own, for a backend that draws them by position.
    """

    collection_type: type
    """
    The type of the collection the field holds.
    """

    @property
    def constructed_type(self) -> type:
        """
        Unlike :attr:`ElementwisePattern.constructed_type`, the type of the field.
        """
        return self.collection_type

    def resolve(
        self, *, match: Match, field_name: str, parent: AbstractMatchExpression
    ) -> ResolvedStatedValue:
        """
        Unlike :meth:`SequencePattern.resolve`, takes a field without order.
        """
        return self.resolve_by_position(
            match=match, field_name=field_name, parent=parent
        )


@dataclass(kw_only=True)
class CollectionPattern(ElementwisePattern):
    """
    The elements a pattern states for a collection without order, each matched by a
    distinct element of it, where a ``...`` allows further elements besides them.
    """

    elements: AbstractSet[Any]
    """
    The set the pattern states.
    """

    def resolve(
        self, *, match: Match, field_name: str, parent: AbstractMatchExpression
    ) -> ResolvedStatedValue:
        """
        Every stated element is matched by an element of its own; the collection holds
        as many elements as stated, or at least as many with ``...``.
        """
        element_matches = [
            match._match_attribute_(
                parent=parent,
                attribute_name=field_name,
                assigned_value=element,
                ranges_over_elements=True,
            )
            for element in self.values
        ]
        return ResolvedStatedValue(
            attribute_matches=element_matches,
            conditions=self._conditions(
                collection=getattr(parent._variable_, field_name),
                element_matches=element_matches,
            ),
        )

    def _conditions(
        self,
        *,
        collection: CanBehaveLikeAVariable,
        element_matches: list[AttributeMatch],
    ) -> list[ConditionType]:
        """
        :param collection: The collection the pattern constrains.
        :param element_matches: The resolved match of every stated element, each
            standing for an element of the collection.
        :return: The conditions that the collection holds as many elements as stated,
            or at least as many with ``...``, and that distinct elements of it match the
            stated ones; a stated element that states nothing needs only its place.
        """
        number_stated = len(element_matches)
        length = Length(iterable=collection)
        length_condition = (
            length >= number_stated
            if self.leaves_elements_open
            else length == number_stated
        )
        elements = [
            QuantifiedElement(
                variable=element_match.attribute,
                condition=(
                    chained_logic(AND, *element_match._conditions_)
                    if element_match._conditions_
                    else None
                ),
            )
            for element_match in element_matches
        ]
        conditions = [element.condition for element in elements if element.condition]
        if not conditions:
            return [length_condition]
        return [
            length_condition,
            ExistsDistinctElements(
                left=collection,
                right=chained_logic(AND, *conditions),
                elements=elements,
            ),
        ]
