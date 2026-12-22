from __future__ import annotations

import copy

import pytest

from krrood.random_events.interval import closed, SimpleInterval, Bound
from krrood.random_events.product_algebra import SimpleEvent, Event
from krrood.random_events.set import Set, SetElement
from krrood.random_events.variable import Continuous, Symbolic, Integer, Variable

# %% fixtures


@pytest.fixture
def horizontal() -> Continuous:
    return Continuous(name="horizontal")


@pytest.fixture
def color() -> Symbolic:
    return Symbolic(name="color", domain=Set.from_iterable(iterable=["red", "green"]))


@pytest.fixture
def event(horizontal: Continuous, color: Symbolic) -> Event:
    return SimpleEvent.from_data(
        {horizontal: closed(0, 1), color: "red"}
    ).as_composite_set()


# %% variables


@pytest.mark.parametrize(
    "variable",
    [
        Continuous(name="horizontal"),
        Integer(name="count"),
        Symbolic(name="color", domain=Set.from_iterable(iterable=["red", "green"])),
    ],
)
def test_a_deep_copy_of_a_variable_is_the_variable(variable: Variable):
    assert copy.deepcopy(variable) is variable


# %% sets


def test_a_deep_copy_of_a_simple_interval_is_an_equal_simple_interval():
    simple_interval = SimpleInterval.from_data(
        lower=0, upper=1, left=Bound.CLOSED, right=Bound.OPEN
    )
    copied = copy.deepcopy(simple_interval)
    assert copied == simple_interval
    assert copied is not simple_interval


def test_a_deep_copy_of_an_interval_is_an_equal_interval():
    interval = closed(0, 1) | closed(2, 3)
    copied = copy.deepcopy(interval)
    assert copied == interval
    assert copied is not interval


def test_a_deep_copy_of_a_set_element_is_an_equal_set_element(color: Symbolic):
    element = SetElement.from_data(
        element="red", all_elements=color.domain.all_elements
    )
    copied = copy.deepcopy(element)
    assert copied == element
    assert copied is not element


def test_a_deep_copy_of_a_set_is_an_equal_set(color: Symbolic):
    copied = copy.deepcopy(color.domain)
    assert copied == color.domain
    assert copied is not color.domain


def test_a_deep_copy_of_an_event_is_an_equal_event(event: Event):
    copied = copy.deepcopy(event)
    assert copied == event
    assert copied is not event


def test_a_deep_copy_of_an_event_shares_its_variables(event: Event):
    [original] = event.simple_sets
    [copied] = copy.deepcopy(event).simple_sets
    assert all(
        copied_variable is original_variable
        for copied_variable, original_variable in zip(copied.keys(), original.keys())
    )


def test_a_deep_copy_of_an_event_shares_none_of_its_assignments(
    event: Event, horizontal: Continuous
):
    [original] = event.simple_sets
    [copied] = copy.deepcopy(event).simple_sets
    assert copied[horizontal] is not original[horizontal]


def test_a_container_of_sets_deep_copies(event: Event):
    container = {"event": event, "interval": closed(0, 1)}
    copied = copy.deepcopy(container)
    assert copied == container
    assert copied["interval"] is not container["interval"]
