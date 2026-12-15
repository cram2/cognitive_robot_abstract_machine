"""
Sets of symbolic values and the sigma algebra they form.
"""

from __future__ import annotations

from functools import cached_property

from typing_extensions import Hashable, Optional, Any, Iterable, Self, Tuple
from dataclasses import field, dataclass

from krrood.adapters.json_serializer import to_json, from_json
from krrood.random_events.sigma_algebra import AbstractSimpleSet, AbstractCompositeSet
from krrood.random_events import random_events_lib as rl

# Type Definitions
AllElements: tuple[Hashable]


@dataclass(eq=False, kw_only=True)
class SetElement(AbstractSimpleSet):
    """
    One element of a tuple of all possible elements, or the empty set element, whose
    element is ``None``. It wraps the C++ class SetElement, which knows the element by
    its position in that tuple. A set element is never changed once it is made.

    .. attention::
        Use :py:func:`from_data` class method to create a set element from a dictionary, do not use the constructor directly.
    """

    cpp_object: rl.SetElement = field(default_factory=lambda: rl.SetElement(0))
    """
    The C++ set element, which holds the position of the element and the number of all
    elements.
    """

    element: Hashable = field(init=False)
    """
    The element, ``None`` for the empty set element.
    """

    all_elements: AllElements = field(init=False)
    """
    The set of all elements.
    """

    @classmethod
    def from_data(cls, *, element: Hashable, all_elements: AllElements) -> Self:
        """
        Create a set element from data.

        :param element: The element to create the set element from. If None, create an
            empty set element.
        :param all_elements: The set of all elements.
        """
        if element is not None and element not in all_elements:
            raise ValueError(
                f"Element {element} is not in the set of all elements. "
                f"All elements: {all_elements}"
            )
        all_elements = tuple(all_elements)
        if element is None:
            instance = cls.__new__(cls)
            instance.all_elements = all_elements
            instance.element = None
            instance.cpp_object = rl.SetElement(len(all_elements))
            return instance
        return cls.from_index(
            index=all_elements.index(element), all_elements=all_elements
        )

    @classmethod
    def from_index(cls, *, index: int, all_elements: AllElements) -> Self:
        """
        :param index: The position of the element in ``all_elements``.
        :param all_elements: The tuple of all elements.
        :return: The set element of the element at that position.
        """
        instance = cls.__new__(cls)
        instance.all_elements = all_elements
        instance.element = all_elements[index]
        instance.cpp_object = rl.SetElement(index, len(all_elements))
        return instance

    def _from_cpp(self, *, cpp_object: rl.SetElement) -> Self:
        instance = SetElement.__new__(SetElement)
        instance.all_elements = self.all_elements
        instance.element = (
            None
            if cpp_object.element_index == -1
            else self.all_elements[cpp_object.element_index]
        )
        instance.cpp_object = cpp_object
        return instance

    @property
    def element_index(self) -> int:
        """
        The position of the element in :attr:`all_elements`, ``-1`` for the empty set
        element.
        """
        return self.cpp_object.element_index

    def contains(self, *, item: Self) -> bool:
        return self == item

    @property
    def size(self) -> float:
        """
        :return: The number of elements this set element holds, which is one unless it is
            the empty set element.
        """
        return 0.0 if self.is_empty() else 1.0

    def non_empty_to_string(self) -> str:
        return str(self.element)

    def __eq__(self, other: SetElement) -> bool:
        """
        Two set elements are equal if they are the same element of the same tuple of all
        elements.
        """
        return (
            self.all_elements is other.all_elements
            or self.all_elements == other.all_elements
        ) and self.cpp_object == other.cpp_object

    def __hash__(self) -> int:
        """
        Like :meth:`AbstractSimpleSet.__hash__`, but hashes the element instead of its
        position.
        """
        return hash(self.element)

    def __repr__(self):
        return self.non_empty_to_string()

    def to_json(self) -> dict[str, Any]:
        return {
            **super().to_json(),
            "value": to_json(self.element),
            "content": to_json(list(self.all_elements)),
        }

    @classmethod
    def _from_json(cls, *, data: dict[str, Any], **kwargs) -> Self:
        return cls.from_data(
            element=from_json(data["value"]), all_elements=from_json(data["content"])
        )

    def as_composite_set(self) -> AbstractCompositeSet:
        return Set.from_simple_sets(self)

    def __deepcopy__(self, memo: dict[int, Any] | None = None) -> Self:
        return self._from_cpp(cpp_object=self.cpp_object)


@dataclass(eq=False, kw_only=True)
class Set(AbstractCompositeSet):
    """
    Represents a set.

    A set is a union of simple sets.

    A set is simplified if no element is contained twice.

    This class is a wrapper for the C++ class Set.

    Beware that an empty set is an invariant of this class.
    All elements are not consistent with invariants of this class.

    .. attention::
        Use :py:func:`from_simple_sets` class method to create a set from a list of simple sets, do not use the constructor directly.
    """

    cpp_object: rl.Set = field(default_factory=lambda: rl.Set(0))
    """
    The C++ set, which holds the C++ set elements and the number of all elements.
    """

    simple_set_example: SetElement = field(init=False)
    all_elements: tuple[Hashable] = field(init=False)

    @classmethod
    def from_simple_sets(cls, *simple_sets: SetElement) -> Self:
        instance = cls.__new__(cls)
        if len(simple_sets) > 0:
            instance.simple_set_example = simple_sets[0]
            instance.all_elements = simple_sets[0].all_elements
            instance.cpp_object = rl.Set(
                {simple_set.cpp_object for simple_set in simple_sets},
                len(instance.all_elements),
            )
        else:
            instance.simple_set_example = SetElement.from_data(
                element=None, all_elements=()
            )
            instance.all_elements = tuple()
            instance.cpp_object = rl.Set(0)
        return instance

    def __deepcopy__(self, memo: dict[int, Any] | None = None) -> Self:
        """
        Like :meth:`AbstractCompositeSet.__deepcopy__`, but the copy holds the set
        elements of this set, which are values.
        """
        return self._from_cpp(
            cpp_object=rl.Set(set(self.cpp_object.simple_sets), len(self.all_elements))
        )

    def _from_cpp(self, *, cpp_object: rl.Set) -> Self:
        instance = Set.__new__(Set)
        instance.simple_set_example = self.simple_set_example
        instance.all_elements = self.all_elements
        instance.cpp_object = cpp_object
        return instance

    @classmethod
    def from_iterable(cls, *, iterable: Iterable) -> Self:
        """
        :param iterable: The elements; a repeated element is one element.
        :return: The set of every element, over all of them.
        """
        all_elements = tuple(dict.fromkeys(iterable))
        return cls.from_simple_sets(
            *[
                SetElement.from_index(index=index, all_elements=all_elements)
                for index in range(len(all_elements))
            ]
        )

    @cached_property
    def element_indices(self) -> dict[Hashable, int]:
        """
        The position of every element in :attr:`all_elements`, by element.
        """
        return {element: index for index, element in enumerate(self.all_elements)}

    @cached_property
    def cpp_set_elements(self) -> dict[Hashable, rl.SetElement]:
        """
        The C++ set element of every element this set holds, by element.
        """
        return {
            self.all_elements[cpp_element.element_index]: cpp_element
            for cpp_element in self.cpp_object.simple_sets
            if cpp_element.element_index != -1
        }

    def set_element_of(self, *, element: Hashable) -> SetElement | None:
        """
        :param element: An element.
        :return: The set element of it, if this set holds it; ``None`` otherwise.
        """
        cpp_element = self.cpp_set_elements.get(element)
        if cpp_element is None:
            return None
        return self.simple_set_example._from_cpp(cpp_object=cpp_element)

    def is_singleton(self) -> bool:
        """
        :return: Whether the set contains exactly one element.
        """
        return len(self.simple_sets) == 1
