from krrood.adapters.json_serializer import to_json, from_json
from krrood.random_events.set import SetElement, Set
import enum
import unittest

from krrood.random_events.sigma_algebra import AbstractSimpleSet

str_set = {"a", "c", "b"}
int_set = {1, 2, 3}
float_set = {1.001, 2.3845, 3.4345345}


class SetElementTestCase(unittest.TestCase):
    def test_intersection_with(self):
        a = SetElement.from_data(element="a", all_elements=str_set)
        b = SetElement.from_data(element="b", all_elements=str_set)

        intersection_a_b = a.intersection_with(other=b)
        self.assertTrue(intersection_a_b.is_empty())
        self.assertEqual(a.intersection_with(other=a), a)

    def test_size_of_one_element(self):
        self.assertEqual(
            SetElement.from_data(element="a", all_elements=str_set).size, 1
        )
        self.assertEqual(
            SetElement.from_data(element=None, all_elements=str_set).size, 0
        )

    def test_complement(self):
        a = SetElement.from_data(element="a", all_elements=str_set)
        b = SetElement.from_data(element="b", all_elements=str_set)
        c = SetElement.from_data(element="c", all_elements=str_set)
        # a1 = SetElement.from_data(1, int_set)
        # a2 = SetElement.from_data(2, int_set)
        # a3 = SetElement.from_data(3, int_set)
        complement_a = a.complement()
        complement_b = b.complement()
        complement_c = c.complement()
        # complement_a1 = a1.complement()
        self.assertEqual({*complement_a}, {b, c})
        self.assertEqual({*complement_b}, {a, c})
        self.assertEqual({*complement_c}, {a, b})
        # self.assertEqual(complement_a1, {a2, a3})

    def test_contains(self):
        a = SetElement.from_data(element="a", all_elements=str_set)
        b = SetElement.from_data(element="b", all_elements=str_set)
        c = SetElement.from_data(element="c", all_elements=str_set)
        self.assertTrue(a.contains(item=a))
        self.assertFalse(a.contains(item=b))
        self.assertFalse(a.contains(item=c))

    def test_to_json(self):
        a = SetElement.from_data(element="a", all_elements=str_set)
        b = from_json(to_json(a))
        self.assertEqual(a, b)
        self.assertEqual(a.all_elements, b.all_elements)


class SetTestCase(unittest.TestCase):
    def test_simplify(self):
        a = SetElement.from_data(element="a", all_elements=str_set)
        b = SetElement.from_data(element="b", all_elements=str_set)
        c = SetElement.from_data(element="c", all_elements=str_set)
        s = Set.from_simple_sets(a, b, c, c)
        self.assertEqual(3, len(s.simple_sets))
        ss = Set.from_simple_sets(a, b, c)
        self.assertEqual(ss, s.simplify())

    def test_difference(self):
        a = SetElement.from_data(element="a", all_elements=str_set)
        b = SetElement.from_data(element="b", all_elements=str_set)
        s = Set.from_simple_sets(a, b)
        s_ = Set.from_simple_sets(a)
        self.assertEqual(s.difference_with(other=s_), Set.from_simple_sets(b))

    def test_complement(self):
        a = SetElement.from_data(element="a", all_elements=str_set)
        b = SetElement.from_data(element="b", all_elements=str_set)
        c = SetElement.from_data(element="c", all_elements=str_set)
        s = Set.from_simple_sets(a, b)
        self.assertEqual(s.complement(), Set.from_simple_sets(c))

    def test_size_counts_the_elements(self):
        a = SetElement.from_data(element="a", all_elements=str_set)
        b = SetElement.from_data(element="b", all_elements=str_set)
        self.assertEqual(Set.from_simple_sets(a, b).size, 2)
        self.assertEqual(Set.from_iterable(iterable=str_set).size, 3)

    def test_to_json(self):
        a = SetElement.from_data(element="a", all_elements=str_set)
        b = SetElement.from_data(element="b", all_elements=str_set)
        s = Set.from_simple_sets(a, b)
        s_ = from_json(to_json(s))
        self.assertEqual(s, s_)

    def test_from_iterable(self):
        s = Set.from_iterable(iterable=str_set)
        self.assertEqual(
            s,
            Set.from_simple_sets(
                SetElement.from_data(element="a", all_elements=str_set),
                SetElement.from_data(element="b", all_elements=str_set),
                SetElement.from_data(element="c", all_elements=str_set),
            ),
        )

    def test_from_enum(self):
        class TestEnum(enum.IntEnum):
            A = 1
            B = 2

        s = Set.from_iterable(iterable=TestEnum)
        self.assertIsNotNone(s.__str__())

    def test_one_element_is_a_singleton(self):
        a = SetElement.from_data(element="a", all_elements=str_set)
        b = SetElement.from_data(element="b", all_elements=str_set)
        self.assertTrue(Set.from_simple_sets(a).is_singleton())
        self.assertFalse(Set.from_simple_sets(a, b).is_singleton())
        self.assertFalse(Set.from_simple_sets().is_singleton())


class SetTypeTestCase(unittest.TestCase):
    def test_int(self):
        a = SetElement.from_data(element=1, all_elements=int_set)
        b = SetElement.from_data(element=2, all_elements=int_set)
        c = SetElement.from_data(element=3, all_elements=int_set)

        s = Set.from_simple_sets(a, b, c)
        s2 = Set.from_simple_sets(a, b)
        inter = s.intersection_with(other=s2)
        self.assertEqual(inter, s2)

    def test_call_temporary_result(self):
        def make_set():
            x = {"a", "b"}
            return Set.from_iterable(iterable=x)

        self.assertEqual(len(make_set().simple_sets), 2)

    def test_str(self):
        a = SetElement.from_data(element="a", all_elements=str_set)
        b = SetElement.from_data(element="b", all_elements=str_set)
        c = SetElement.from_data(element="c", all_elements=str_set)

        s = Set.from_simple_sets(a, b, c)
        s2 = Set.from_simple_sets(a, b)
        inter = s.intersection_with(other=s2)
        self.assertEqual(inter, s2)

    def test_float(self):
        a = SetElement.from_data(element=1.001, all_elements=float_set)
        b = SetElement.from_data(element=2.3845, all_elements=float_set)
        c = SetElement.from_data(element=3.4345345, all_elements=float_set)

        s = Set.from_simple_sets(a, b, c)
        s2 = Set.from_simple_sets(a, b)
        inter = s.intersection_with(other=s2)
        self.assertEqual(inter, s2)


# %% order of the simple sets


def test_simple_sets_of_a_set_follow_its_elements():
    elements = tuple(range(40, 0, -3))
    domain = Set.from_iterable(iterable=elements)

    assert tuple(simple_set.element for simple_set in domain.simple_sets) == elements


# %% the set element of a value


def test_the_set_element_of_a_held_value_is_its_element():
    domain = Set.from_iterable(iterable=("red", "green", "blue"))
    element = domain.set_element_of(element="green")
    assert element == SetElement.from_data(
        element="green", all_elements=domain.all_elements
    )


def test_a_value_the_set_does_not_hold_has_no_set_element():
    all_elements = ("red", "green", "blue")
    domain = Set.from_simple_sets(
        SetElement.from_data(element="red", all_elements=all_elements)
    )
    assert domain.set_element_of(element="green") is None


def test_a_set_holding_an_empty_set_element_finds_its_other_elements():
    all_elements = ("red", "green", "blue")
    green = SetElement.from_data(element="green", all_elements=all_elements)
    domain = Set.from_simple_sets(
        SetElement.from_data(element=None, all_elements=all_elements), green
    )
    assert domain.set_element_of(element="green") == green
    assert domain.set_element_of(element="blue") is None


def test_a_set_from_values_that_include_none_holds_none_at_its_position():
    domain = Set.from_iterable(iterable=(None, "red", "green"))
    assert (
        domain.set_element_of(element=None).element_index
        == domain.element_indices[None]
    )


# %% elements with equal hashes


def test_a_set_holds_elements_whose_hashes_are_equal():
    assert hash(-1) == hash(-2)
    domain = Set.from_iterable(iterable=(-2, -1))
    assert [simple_set.element for simple_set in domain.simple_sets] == [-2, -1]


def test_the_complement_of_an_element_holds_an_element_with_an_equal_hash():
    element = SetElement.from_data(element=-1, all_elements=(-2, -1))
    assert element.complement() == (
        SetElement.from_data(element=-2, all_elements=(-2, -1)),
    )


def test_the_empty_set_element_has_no_element():
    assert SetElement.from_data(element=None, all_elements=("red",)).element is None


if __name__ == "__main__":
    unittest.main()


# %% positions of elements


def test_element_indices_hold_the_position_of_every_element():
    assert Set.from_iterable(iterable=(-1, -2, "c")).element_indices == {
        -1: 0,
        -2: 1,
        "c": 2,
    }


def test_a_set_element_knows_the_position_of_its_element():
    all_elements = (-1, -2)
    assert (
        SetElement.from_data(element=-2, all_elements=all_elements).element_index == 1
    )


def test_the_empty_set_element_has_no_position():
    assert SetElement.from_data(element=None, all_elements=(1, 2)).element_index == -1


# %% equality of set elements over different elements


def test_set_elements_at_the_same_position_of_other_elements_differ():
    assert SetElement.from_data(
        element="red", all_elements=("red", "green")
    ) != SetElement.from_data(element="cat", all_elements=("cat", "dog"))


def test_set_elements_of_equal_tuples_of_all_elements_are_equal():
    assert SetElement.from_data(
        element="green", all_elements=("red", "green")
    ) == SetElement.from_data(element="green", all_elements=("red", "green"))
