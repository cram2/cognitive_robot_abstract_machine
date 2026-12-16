"""
The base of the expressions a match pattern is made of: the match itself and the matches
of the attributes it states.
"""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field

from typing_extensions import TYPE_CHECKING, Any, Generic, Iterator, Self

from krrood.entity_query_language.core.base_expressions import MatchAssignedValue
from krrood.entity_query_language.core.mapped_variable import CanBehaveLikeAVariable
from krrood.entity_query_language.core.variable import Variable
from krrood.entity_query_language.utils import T

if TYPE_CHECKING:
    from krrood.entity_query_language.factories import ConditionType
    from krrood.entity_query_language.query.match import AttributeMatch, Match

# %% match expressions


@dataclass(kw_only=True)
class AbstractMatchExpression(MatchAssignedValue, Generic[T], ABC):
    """
    Abstract base class for constructing and handling a match expression.

    This class is intended to provide a framework for defining and managing match
    expressions, which are used to structural pattern matching in the form of nested
    match expressions with keyword arguments.
    """

    _declared_type_: type[T] | None = field(default=None, kw_only=True)
    """
    The matched type as explicitly given (or inferred from the factory); ``None`` until
    known.
    """

    _variable_: Variable[T] | None = field(default=None, kw_only=True)
    """
    The created variable from the type and keyword arguments.
    """

    _conditions_: list[ConditionType] = field(init=False, default_factory=list)
    """
    The conditions that define the match.
    """

    _parent_: AbstractMatchExpression | None = field(init=False, default=None)
    """
    The parent match if this is a nested match.
    """

    _resolved_: bool = field(init=False, default=False)
    """
    Whether the match is resolved or not.
    """

    _id_: uuid.UUID = field(init=False, default_factory=uuid.uuid4)
    """
    The unique identifier of the match expression.
    """

    _children_: list[AttributeMatch] = field(init=False, default_factory=list)
    """
    The child matches of this match expression.
    """

    @property
    @abstractmethod
    def _symbolic_expression_(self) -> CanBehaveLikeAVariable[T] | T:
        """
        :return: The expression this match expression stands for, on which every symbolic
            operation written on it is built.
        """
        ...

    def _assigned_variable_(self, *, attribute_type: type | None) -> Variable[T] | None:
        return self._variable_

    def resolve(self, **kwargs: Any) -> Self:
        """
        Resolve the match by creating the variable and conditions expressions.
        """
        if self._resolved_:
            return self
        self._resolve(**kwargs)
        self._resolved_ = True
        return self

    @abstractmethod
    def _resolve(self, **kwargs: Any) -> None:
        """
        This method serves as an abstract definition to be implemented by subclasses,
        aimed at handling specific resolution logic for the derived class.

        Subclasses take the arguments of :meth:`resolve` as keywords.
        """
        ...

    @property
    @abstractmethod
    def _name_(self) -> str:
        """
        The name the match is shown with in the graph of a match expression.
        """

    @property
    def _type_(self) -> type[T] | None:
        """
        If the declared type is available return it, else if the variable is available
        return its type, else return None.
        """
        if self._declared_type_ is not None:
            return self._declared_type_
        if self._variable_ is None:
            return None
        return self._variable_._type_

    @property
    def _root_(self) -> Match:
        """
        :return: The root match expression.
        """
        parent = self
        while parent._parent_ is not None:
            parent = parent._parent_
        return parent

    def __eq__(self, other: object) -> bool:
        """
        Two match expressions are equal if they are the same node of a pattern.
        """
        return hash(self) == hash(other)

    def __hash__(self) -> int:
        """
        :return: The hash of the node's identifier.
        """
        return hash(self._id_)

    @property
    def _descendants_(self) -> Iterator[AbstractMatchExpression]:
        """
        :return: All descendants of this expression in breadth first order
        """
        queue = deque(self._children_)
        while queue:
            node = queue.popleft()
            yield node
            queue.extend(node._children_)

    @property
    def _matches_with_variables_(self) -> Iterator[AttributeMatch]:
        """
        :return: All attribute matches where the assigned variable is a variable, or
            where the pattern assigns an expression derived from one, such as its
            attribute or its flattened values. These matches are typically the leaves of
            a match expression.
        """
        self.resolve()
        for expression in self._descendants_:
            if isinstance(expression.assigned_variable, Variable) or isinstance(
                expression.assigned_value, CanBehaveLikeAVariable
            ):
                yield expression
