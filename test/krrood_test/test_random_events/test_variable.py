import unittest
from enum import IntEnum, StrEnum

import numpy as np

from krrood.adapters.json_serializer import from_json, to_json
from krrood.random_events.interval import *
from krrood.random_events.product_algebra import SimpleEvent
from krrood.random_events.variable import *

str_set = {"a", "c", "b"}

shape_set = {"cube", "disk"}
"""
Two elements whose names are words, so a value naming one of them is a string of several
characters rather than a single one.
"""


class ContinuousTestCase(unittest.TestCase):
    x = Continuous(name="x")

    def test_creation(self):
        self.assertEqual(self.x.name, "x")
        self.assertEqual(self.x.domain, reals())

    def test_to_json(self):
        x_ = from_json(to_json(self.x))
        self.assertEqual(self.x, x_)


class IntegerTestCase(unittest.TestCase):
    def test_creation(self):
        x = Integer(name="x")
        self.assertEqual(x.name, "x")
        self.assertEqual(x.domain, reals())


class SymbolicTestCase(unittest.TestCase):
    def test_creation(self):
        a = SetElement.from_data(element="a", all_elements=str_set)
        b = SetElement.from_data(element="b", all_elements=str_set)
        c = SetElement.from_data(element="c", all_elements=str_set)
        x = Symbolic(name="x", domain=Set.from_simple_sets(a, b, c))
        self.assertEqual(x.name, "x")
        self.assertEqual(x.domain, Set.from_simple_sets(a, b, c))

    def test_to_json(self):
        a = SetElement.from_data(element="a", all_elements=str_set)
        b = SetElement.from_data(element="b", all_elements=str_set)
        c = SetElement.from_data(element="c", all_elements=str_set)
        x = Symbolic(name="x", domain=Set.from_simple_sets(a, b, c))
        x_ = from_json(to_json(x))
        self.assertEqual(x, x_)

    def test_a_string_names_one_element_rather_than_the_characters_it_iterates_as(self):
        """
        A string is one value: it is iterable, but the elements it stands for are its
        whole self rather than each of its characters.
        """
        cube = SetElement.from_data(element="cube", all_elements=shape_set)
        disk = SetElement.from_data(element="disk", all_elements=shape_set)
        x = Symbolic(name="x", domain=Set.from_simple_sets(cube, disk))

        self.assertEqual(x.make_value(value="cube"), Set.from_simple_sets(cube))

    def test_a_member_of_a_string_valued_enum_names_one_element(self):
        """
        A member of a string-valued enum is a string, so naming an element with one says
        that element and not the letters of its name.
        """
        shapes = StrEnum("Shape", {"CUBE": "cube", "DISK": "disk"})
        x = Symbolic(name="x", domain=Set.from_iterable(iterable=shapes))

        self.assertEqual(x.make_value(value=shapes.CUBE), x.make_value(value="cube"))

    def test_several_values_are_still_taken_as_several(self):
        """
        A collection of values stands for each of them, which is what makes an iterable
        value ambiguous in the first place.
        """
        cube = SetElement.from_data(element="cube", all_elements=shape_set)
        disk = SetElement.from_data(element="disk", all_elements=shape_set)
        x = Symbolic(name="x", domain=Set.from_simple_sets(cube, disk))

        self.assertEqual(
            x.make_value(value=["cube", "disk"]), Set.from_simple_sets(cube, disk)
        )

    def test_empty_domain(self):
        def make_variable():
            domain_cls = IntEnum("Domain", {"A": 1, "B": 2})
            x = Symbolic(name="x", domain=Set.from_iterable(iterable=domain_cls))
            return x

        result = make_variable()
        self.assertEqual(len(result.domain.simple_sets), 2)


@dataclass(eq=False, kw_only=True)
class InheritedContinuous(Continuous):
    mean: int


class InheritanceTestCase(unittest.TestCase):
    def test_conversion(self):
        v1 = InheritedContinuous(name="david", mean=2)
        event = SimpleEvent.from_data({v1: open_closed(-np.inf, 0)}).as_composite_set()
        event2 = event.complement()
        v2 = event2.variables[0]
        self.assertIsInstance(v2, InheritedContinuous)


class HashableTestClass:
    value: int

    def __init__(self, value):
        self.value = value

    def __hash__(self):
        return hash(self.value)


class CustomObjectSetTestCase(unittest.TestCase):
    def test_variables(self):
        e1 = HashableTestClass(1)
        e2 = HashableTestClass(2)
        e3 = HashableTestClass(3)
        x = Symbolic(name="x", domain=Set.from_iterable(iterable={e1, e2, e3}))
        self.assertEqual(x.name, "x")
        se = SimpleEvent.from_data({x: e1}).as_composite_set()
        self.assertFalse(se.is_empty())


if __name__ == "__main__":
    unittest.main()


# %% variables of classes


class Vessel:
    """
    The root of a diamond of classes.
    """


class Cup(Vessel):
    """
    One side of the diamond.
    """


class Bowl(Vessel):
    """
    The other side of the diamond.
    """


class SoupMug(Cup, Bowl):
    """
    The class both sides of the diamond lead to.
    """


def test_a_variable_of_a_class_with_a_diamond_of_subclasses_takes_each_once():
    variable_ = variable_from_name_and_type("vessel", type[Vessel])
    event = SimpleEvent.from_data({variable_: SoupMug})
    assert [element.element for element in variable_.domain.simple_sets] == [
        Vessel,
        Cup,
        Bowl,
        SoupMug,
    ]
    assert [element.element for element in event[variable_].simple_sets] == [SoupMug]


def test_a_set_given_as_the_value_of_a_symbolic_variable_is_the_value():
    variable_ = Symbolic(
        name="colour", domain=Set.from_iterable(iterable=("red", "blue"))
    )
    assert variable_.make_value(value=variable_.domain) is variable_.domain


def test_a_set_over_other_elements_is_read_as_its_elements_of_the_domain():
    variable_ = Symbolic(
        name="colour", domain=Set.from_iterable(iterable=("red", "green", "blue"))
    )
    value = variable_.make_value(value=Set.from_iterable(iterable=["blue"]))
    assert value.all_elements == variable_.domain.all_elements
    assert [simple_set.element for simple_set in value.simple_sets] == ["blue"]


def test_a_set_over_more_elements_is_read_as_those_the_domain_holds():
    variable_ = Symbolic(name="colour", domain=Set.from_iterable(iterable=("blue",)))
    value = variable_.make_value(value=Set.from_iterable(iterable=["red", "blue"]))
    assert value.all_elements == variable_.domain.all_elements
    assert [simple_set.element for simple_set in value.simple_sets] == ["blue"]


def test_a_set_element_over_other_elements_is_read_as_its_element_of_the_domain():
    variable_ = Symbolic(
        name="colour", domain=Set.from_iterable(iterable=("red", "green", "blue"))
    )
    value = variable_.make_value(
        value=[SetElement.from_data(element="blue", all_elements=("blue",))]
    )
    assert value.all_elements == variable_.domain.all_elements
    assert [simple_set.element for simple_set in value.simple_sets] == ["blue"]


def test_the_type_of_a_class_is_a_variable_type():
    assert is_variable_type(type[Vessel])


def test_the_type_of_a_union_of_classes_is_no_variable_type():
    assert not is_variable_type(type[Cup | Bowl])
