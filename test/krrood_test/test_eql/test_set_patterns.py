"""
Patterns of collections without order: every stated element is matched by a distinct
element of the collection, and ``...`` allows further elements besides them.
"""

from __future__ import annotations

import pytest

from krrood.entity_query_language.backends import (
    EntityQueryLanguageBackend,
    EntityQueryLanguageGenerativeBackend,
)
from krrood.entity_query_language.exceptions import (
    MisplacedEllipsis,
    SequencePatternForUnorderedCollection,
)
from krrood.entity_query_language.factories import a, variable
from krrood.entity_query_language.operators.logical_quantifiers import (
    DistinctElementAssignment,
)
from krrood.entity_query_language.verbalization.pipeline import verbalize_expression

from ..dataset.set_patterns import (
    FrozenLightRack,
    Light,
    LightColour,
    LightRack,
    LightRow,
    LightShelf,
    LightSwitch,
    SortedLightRack,
)

# %% racks to select from


@pytest.fixture
def racks() -> dict[str, LightRack]:
    """
    Racks with every mix of up to two lights.
    """
    return {
        "empty": LightRack(),
        "red": LightRack(lights={Light(colour=LightColour.RED)}),
        "blue": LightRack(lights={Light(colour=LightColour.BLUE)}),
        "red and blue": LightRack(
            lights={Light(colour=LightColour.RED), Light(colour=LightColour.BLUE)}
        ),
        "two red": LightRack(
            lights={Light(colour=LightColour.RED), Light(colour=LightColour.RED)}
        ),
    }


def selected_racks(*, pattern: set, racks: dict[str, LightRack]) -> set[str]:
    """
    :param pattern: The pattern of the lights of a rack.
    :param racks: The racks to select from, keyed by their names.
    :return: The names of the racks the pattern selects.
    """
    names = {id(rack): name for name, rack in racks.items()}
    query = a(LightRack)(lights=pattern).from_(domain=list(racks.values()))
    return {names[id(rack)] for rack in query.evaluate()}


# %% selecting


def test_a_set_pattern_without_ellipsis_selects_exactly_the_stated_elements(racks):
    assert selected_racks(pattern={a(Light)(colour=LightColour.RED)}, racks=racks) == {
        "red"
    }


def test_a_set_pattern_with_ellipsis_allows_further_elements(racks):
    assert selected_racks(
        pattern={a(Light)(colour=LightColour.RED), ...}, racks=racks
    ) == {"red", "red and blue", "two red"}


def test_two_equal_stated_elements_need_two_distinct_elements(racks):
    assert selected_racks(
        pattern={
            a(Light)(colour=LightColour.RED),
            a(Light)(colour=LightColour.RED),
            ...,
        },
        racks=racks,
    ) == {"two red"}


def test_a_set_pattern_of_only_ellipsis_selects_every_collection(racks):
    assert selected_racks(pattern={...}, racks=racks) == set(racks)


def test_a_set_pattern_matches_a_list_in_any_order():
    rows = [
        LightRow(
            lights=[Light(colour=LightColour.BLUE), Light(colour=LightColour.RED)]
        ),
        LightRow(lights=[Light(colour=LightColour.BLUE)]),
    ]
    query = a(LightRow)(
        lights={a(Light)(colour=LightColour.RED), a(Light)(colour=LightColour.BLUE)}
    ).from_(domain=rows)
    assert list(query.evaluate()) == rows[:1]


@pytest.mark.parametrize(
    "holder_of_a_set",
    [LightRack, FrozenLightRack, SortedLightRack, LightShelf],
    ids=["set", "frozenset", "SortedSet", "collections.abc.Set"],
)
def test_a_list_pattern_for_a_field_declared_as_any_kind_of_set_raises(
    holder_of_a_set: type,
):
    with pytest.raises(SequencePatternForUnorderedCollection):
        a(holder_of_a_set)(lights=[a(Light)(colour=LightColour.RED)]).resolve()


def test_ellipsis_for_a_field_names_every_kind_of_collection():
    with pytest.raises(MisplacedEllipsis):
        a(LightRack)(lights=...)


def test_a_stated_element_moves_aside_for_one_only_its_element_matches():
    assignment = DistinctElementAssignment(candidate_positions=[{0, 1}, {0}])
    assert assignment.exists()
    assert assignment.looked_for_by_position == {0: 1, 1: 0}


def test_two_stated_elements_matched_by_one_element_alone_have_no_assignment():
    assert not DistinctElementAssignment(candidate_positions=[{0}, {0}]).exists()


def test_a_set_pattern_is_said_as_distinct_elements_of_the_collection():
    query = a(LightRack)(lights={a(Light)(colour=LightColour.RED), ...})
    assert verbalize_expression(query, backend=EntityQueryLanguageBackend()) == (
        "Find a LightRack given that the length of its lights is at least 1, and there "
        "exist distinct elements of the lights of the LightRack such that the colour of "
        "the lights of the lights of the LightRack is RED"
    )


def test_positioned_elements_of_a_set_resolve_by_position():
    red = a(Light)(colour=LightColour.RED)
    rack = a(LightRack)(lights={red})._pattern_copy_(
        replaced_values={"lights": [red]}, positioned_collections={"lights": set}
    )
    rack.resolve()
    assert [child.index_access for child in rack._children_] == [0]


def test_a_copy_keeps_which_fields_state_positioned_elements():
    positioned = a(LightRack)(lights={a(Light)})._pattern_copy_(
        replaced_values={"lights": [a(Light)]},
        positioned_collections={"lights": frozenset},
    )
    copy = positioned._pattern_copy_(replaced_values={})
    assert copy._positioned_collections_ == {"lights": frozenset}
    replaced = positioned._pattern_copy_(replaced_values={"lights": {a(Light)}})
    assert replaced._positioned_collections_ == {}


@pytest.mark.parametrize("collection_type", [set, frozenset])
def test_positioned_elements_are_built_into_the_collection_of_their_field(
    collection_type,
):
    light = Light(colour=LightColour.RED)
    rack = a(LightRack)()._pattern_copy_(
        replaced_values={"lights": [light]},
        positioned_collections={"lights": collection_type},
    )
    built = rack._construct_instance_from_bindings_(bindings={})
    assert built.lights == {light}
    assert type(built.lights) is collection_type


# %% generating


def test_a_generative_backend_builds_a_set_for_a_set_pattern():
    racks = list(
        a(LightRack)(lights={a(Light)}).evaluate(
            backend=EntityQueryLanguageGenerativeBackend()
        )
    )
    assert all(isinstance(rack.lights, set) for rack in racks)
    assert {tuple(light.colour for light in rack.lights) for rack in racks} == {
        (colour,) for colour in LightColour
    }


# %% elements that are falsy


def test_a_falsy_element_is_matched():
    of_the_first_light = LightSwitch(light_numbers={0})
    of_two_lights = LightSwitch(light_numbers={0, 1})
    of_the_second_light = LightSwitch(light_numbers={1})
    switches = [of_the_first_light, of_two_lights, of_the_second_light]
    first_light = variable(int, domain=[0])

    alone = a(LightSwitch)(light_numbers={first_light})
    among_others = a(LightSwitch)(light_numbers={first_light, ...})

    assert list(alone.from_(domain=switches).evaluate()) == [of_the_first_light]
    assert list(among_others.from_(domain=switches).evaluate()) == [
        of_the_first_light,
        of_two_lights,
    ]
