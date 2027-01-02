"""
Random variables and the sets of values they can take.
"""

from __future__ import annotations

import copy
import enum
from abc import abstractmethod
from dataclasses import dataclass, field
from typing_extensions import (
    Self,
    Any,
    Optional,
    Iterable,
    Type,
    Union,
    assert_never,
    get_args,
    get_origin,
)

from krrood.patterns.interface import Interface
from krrood.patterns.specificity_ranking import concrete_subclasses


from krrood.random_events import random_events_lib as rl
from krrood.random_events.exceptions import UnknownVariableNameError
from krrood.random_events.interval import (
    reals,
    Interval,
    closed,
    singleton,
    SimpleInterval,
)
from krrood.random_events.set import Set, SetElement
from krrood.random_events.sigma_algebra import AbstractCompositeSet
from krrood.random_events.utils import CPPWrapper

compatible_types = (
    int,
    float,
    bool,
    enum.Enum,
)  # types that can be expressed variable


@dataclass(kw_only=True)
class Variable(CPPWrapper):
    """
    Parent class for all random variables.
    """

    name: str
    """
    The name of the variable.
    """

    domain: AbstractCompositeSet = field(kw_only=True, default=None)
    """
    The domain of the variable.

    The domain is a composite set that can be used to create values of the variable.
    """

    def __lt__(self, other: Self) -> bool:
        return self.cpp_object < other.cpp_object

    def __hash__(self) -> int:
        return self.name.__hash__()

    def __deepcopy__(self, memo: dict[int, Any] | None = None) -> Self:
        """
        Variables are immutable, so a deep copy shares them.

        :param memo: The objects already copied during this deep copy, by their id.
        :return: This variable.
        """
        return self

    def __eq__(self, other):
        return self.cpp_object == other.cpp_object

    def __str__(self):
        return f"{self.__class__.__name__}({self.name}, {self.domain})"

    def __repr__(self):
        return f"{self.__class__.__name__}({self.name})"

    @property
    @abstractmethod
    def is_numeric(self):
        """
        :return: Rather, this variable has a numeric domain or not.
        """
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def _from_cpp(cls, *, cpp_object):
        """
        Create a variable from a C++ object.
        """
        if type(cpp_object) == rl.Symbolic:
            return Symbolic._from_cpp(cpp_object=cpp_object)
        elif type(cpp_object) == rl.Continuous:
            return Continuous._from_cpp(cpp_object=cpp_object)
        elif type(cpp_object) == rl.Integer:
            return Integer._from_cpp(cpp_object=cpp_object)

    @abstractmethod
    def make_value(self, *, value: Any) -> AbstractCompositeSet:
        """
        Create a value of the domain from an arbitrary value.

        This method tries to parse the value and wrap it in a composite set.

        :param value: The value.
        :return: The value wrapped in a composite set.
        """
        raise NotImplementedError


@dataclass(eq=False, repr=False, kw_only=True)
class Continuous(Variable):
    """
    Class for continuous random variables.

    The domain of a continuous variable is the real line.
    """

    domain: Interval = field(kw_only=True, default=reals())

    def __post_init__(self):
        self.cpp_object = rl.Continuous(self.name)

    @property
    def is_numeric(self):
        return True

    @classmethod
    def _from_cpp(cls, *, cpp_object):
        return cls(name=cpp_object.name)

    def make_value(self, *, value: Any) -> Interval:
        if isinstance(value, (int, float)):
            return singleton(value)
        elif isinstance(value, SimpleInterval):
            return value.as_composite_set()
        elif isinstance(value, Interval):
            return value
        elif isinstance(value, Iterable):
            return closed(*value)
        else:
            raise ValueError(f"Value {value} cannot be parsed to an interval.")


@dataclass(eq=False, repr=False, kw_only=True)
class Symbolic(Variable):
    """
    Class for unordered, finite, discrete random variables.

    The domain of a symbolic variable is a set.
    """

    domain: Set = field(kw_only=True)

    def __post_init__(self):
        self.domain = copy.deepcopy(self.domain)
        self.cpp_object = rl.Symbolic(self.name, self.domain.cpp_object)

    @property
    def is_numeric(self):
        return False

    @classmethod
    def _from_cpp(cls, *, cpp_object):
        return cls(
            name=cpp_object.name,
            domain=cpp_object.domain._from_cpp(cpp_object=cpp_object.domain),
        )

    def make_value(self, *, value: Any) -> Set:
        """
        Like :meth:`Variable.make_value`; a set over other elements than the domain
        stands for those of its elements the domain holds, and a set element over other
        elements for its element of the domain.
        """
        if isinstance(value, Set):
            if self.holds_positions_in_domain(value=value):
                return value
            return Set.from_simple_sets(
                *[
                    set_element
                    for set_element in (
                        self.domain.set_element_of(element=simple_set.element)
                        for simple_set in value.simple_sets
                    )
                    if set_element is not None
                ]
            )
        if self.names_one_element(value=value):
            value = [value]

        parsed_value = []

        for given_element in value:
            if isinstance(given_element, SetElement) and self.holds_positions_in_domain(
                value=given_element
            ):
                parsed_value.append(given_element)
            else:
                match = self.domain.set_element_of(
                    element=(
                        given_element.element
                        if isinstance(given_element, SetElement)
                        else given_element
                    )
                )
                if match is None:
                    raise ValueError(
                        f"Value {value} not in domain of variable {self}. "
                        f"Domain is {self.domain}"
                    )
                parsed_value.append(match)

        return Set.from_simple_sets(*parsed_value)

    def holds_positions_in_domain(self, *, value: Set | SetElement) -> bool:
        """
        :param value: A set or set element.
        :return: Whether the value is over the elements of the domain, so that its
            positions are positions in the domain.
        """
        return (
            value.all_elements is self.domain.all_elements
            or value.all_elements == self.domain.all_elements
        )

    @staticmethod
    def names_one_element(*, value: Any) -> bool:
        """
        Whether a value stands for one element of this variable's domain rather than for
        a collection of them.

        A string is one value rather than the characters it iterates as, which is what a
        member of a string-valued enum is; so is anything that is not iterable at all,
        and an element itself.

        :param value: The value given where this variable's value is expected.
        :return: Whether it names one element.
        """
        return isinstance(value, (str, SetElement)) or not isinstance(value, Iterable)


@dataclass(eq=False, repr=False, kw_only=True)
class Integer(Variable):
    """
    Class for ordered, discrete random variables.

    The domain of an integer variable is the number line.
    """

    domain: Interval = field(kw_only=True, default=reals())

    def __post_init__(self):
        self.cpp_object = rl.Integer(self.name)

    @property
    def is_numeric(self):
        return True

    @classmethod
    def _from_cpp(cls, *, cpp_object):
        return cls(name=cpp_object.name)

    def make_value(self, *, value: Any) -> Interval:
        return Continuous.make_value(self, value=value)


def is_class_type(type_: Any) -> bool:
    """
    :param type_: A type hint.
    :return: Whether it is ``type[X]``, the type of the class ``X`` and its subclasses.
    """
    return get_origin(type_) is type


def is_variable_type(type_: Any) -> bool:
    """
    :param type_: A type hint.
    :return: Whether a variable of :func:`variable_from_name_and_type` ranges over
        values of the type: one of :data:`compatible_types`, or ``type[X]`` of a class
        ``X``.
    """
    if is_class_type(type_):
        return all(isinstance(argument, type) for argument in get_args(type_))
    return isinstance(type_, type) and issubclass(type_, compatible_types)


def variable_from_name_and_type(name: str, type_: type) -> Variable:
    """
    Create a variable from a name and type.

    A variable of ``type[X]`` ranges over ``X`` and its concrete subclasses.

    :param name: The name of the variable
    :param type_: The type of the variable
    :return: The created variable
    """
    if is_class_type(type_):
        [base] = get_args(type_)
        result = Symbolic(
            name=name,
            domain=Set.from_iterable(iterable=[base, *concrete_subclasses(base)]),
        )
    elif issubclass(type_, enum.Enum):
        result = Symbolic(name=name, domain=Set.from_iterable(iterable=type_))
    elif issubclass(type_, bool):
        result = Symbolic(name=name, domain=Set.from_iterable(iterable=[True, False]))
    elif issubclass(type_, int):
        result = Integer(name=name)
    elif issubclass(type_, float):
        result = Continuous(name=name)
    else:
        assert_never((name, type_))

    return result


def most_appropriate_variable_type(
    union: Iterable[type],
) -> type[Union[*compatible_types,]] | None:
    """
    Get the most appropriate type for a random events variable from a union of types.
    The most appropriate type is the one, where the mathematical interpretation as set
    has the highest cardinality.

    :param union: The union of types.
    :return: The most appropriate type.
    """
    if float in union:
        return float

    elif int in union:
        return int

    elif enum.Enum in union:
        return enum.Enum

    elif bool in union:
        return bool
    else:
        return None


# %% what has variables


class HasVariables(Interface):
    """
    Interface of everything that is over some random variables, such as an event or a
    probabilistic model.
    """

    variables: Iterable[Variable]
    """
    The variables, each once.
    """

    def get_variable_by_name(self, *, name: str) -> Variable:
        """
        :param name: The name of one of the :attr:`variables`.
        :return: The variable.
        :raises ValueError: If not exactly one variable has the name.
        """
        [variable] = [variable for variable in self.variables if variable.name == name]
        return variable

    def get_variable(self, *, key: str | Variable) -> Variable:
        """
        :param key: A variable, or the name of one of the :attr:`variables`.
        :return: The variable, the first one of that name if several have it.
        :raises UnknownVariableNameError: If no variable has the name.
        """
        if isinstance(key, Variable):
            return key
        for variable in self.variables:
            if variable.name == key:
                return variable
        raise UnknownVariableNameError(
            name=key, known_names=[variable.name for variable in self.variables]
        )
