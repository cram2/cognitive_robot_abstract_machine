"""
Fields a pattern does not state: ``...`` stands for elements of a list or the value of
an optional field, a selective backend reads an unstated field as any value, and a
generative backend generates it as its treatment of unstated fields says.
"""

from __future__ import annotations

import pytest

from krrood.entity_query_language.backends import (
    EntityQueryLanguageBackend,
    EntityQueryLanguageGenerativeBackend,
)
from krrood.entity_query_language.exceptions import (
    MisplacedEllipsis,
    RequiredFieldsFormACycle,
    UnstatedFieldCannotBeGenerated,
)
from krrood.entity_query_language.factories import a, variable
from krrood.entity_query_language.query.unstated_fields import UnstatedFieldTreatment

from ..dataset.unstated_fields import (
    Bulb,
    ChainedLamp,
    Colour,
    DefaultColouredLamp,
    Lamp,
    LampShelf,
    LitShelf,
    MountedLamp,
    PairedLamp,
    ShadedLamp,
    Torch,
)

# %% ... stands for elements of a list or the value of an optional field


def test_ellipsis_for_a_field_is_rejected():
    with pytest.raises(MisplacedEllipsis):
        a(Lamp)(colour=...)


def test_a_selective_backend_reads_ellipsis_for_an_optional_field_as_any_value():
    lamps = [
        Lamp(colour=Colour.RED, brightness=2.0),
        Lamp(colour=Colour.GREEN, brightness=3.0),
    ]
    query = a(Lamp)(brightness=...).from_(domain=lamps)
    assert list(query.evaluate(backend=EntityQueryLanguageBackend())) == lamps


def test_a_generative_backend_generates_an_optional_field_stated_as_ellipsis():
    backend = EntityQueryLanguageGenerativeBackend(
        unstated_field_treatment=UnstatedFieldTreatment.KEEP_DEFAULTS
    )
    lamps = list(a(DefaultColouredLamp)(colour=...).evaluate(backend=backend))
    assert {lamp.colour for lamp in lamps} == set(Colour)


def test_a_positional_ellipsis_is_rejected():
    with pytest.raises(MisplacedEllipsis):
        a(Lamp)(...)


# %% selective backends


def test_a_selective_backend_reads_an_unstated_field_as_any_value():
    lamps = [
        Lamp(colour=Colour.RED, brightness=2.0),
        Lamp(colour=Colour.GREEN, brightness=2.0),
        Lamp(colour=Colour.GREEN, brightness=3.0),
    ]
    query = a(Lamp)(brightness=2.0).from_(domain=lamps)
    assert list(query.evaluate(backend=EntityQueryLanguageBackend())) == lamps[:2]


# %% generative backends


def test_a_generative_backend_generates_every_unstated_field_it_can_generate():
    lamps = list(
        a(Lamp)(brightness=2.0).evaluate(backend=EntityQueryLanguageGenerativeBackend())
    )
    assert {lamp.colour for lamp in lamps} == set(Colour)
    assert {lamp.label for lamp in lamps} == {Lamp(colour=Colour.RED).label}


def test_filling_every_value_generates_a_field_with_a_default():
    backend = EntityQueryLanguageGenerativeBackend(
        unstated_field_treatment=UnstatedFieldTreatment.FILL_EVERY_VALUE
    )
    lamps = list(a(DefaultColouredLamp)().evaluate(backend=backend))
    assert {lamp.colour for lamp in lamps} == set(Colour)


def test_an_enumerating_backend_keeps_defaults_unless_told_otherwise():
    lamps = list(
        a(DefaultColouredLamp)().evaluate(
            backend=EntityQueryLanguageGenerativeBackend()
        )
    )
    assert [lamp.colour for lamp in lamps] == [DefaultColouredLamp().colour]


def test_keeping_defaults_keeps_the_default_of_an_unstated_field():
    backend = EntityQueryLanguageGenerativeBackend(
        unstated_field_treatment=UnstatedFieldTreatment.KEEP_DEFAULTS
    )
    lamps = list(a(DefaultColouredLamp)().evaluate(backend=backend))
    assert [lamp.colour for lamp in lamps] == [DefaultColouredLamp().colour]


def test_an_unstated_field_that_cannot_be_generated_and_has_no_default_raises():
    with pytest.raises(UnstatedFieldCannotBeGenerated):
        list(a(Bulb)().evaluate(backend=EntityQueryLanguageGenerativeBackend()))


def test_the_unstated_fields_of_a_nested_pattern_are_generated():
    shelves = list(
        a(LampShelf)(lamp=a(Lamp)(brightness=2.0)).evaluate(
            backend=EntityQueryLanguageGenerativeBackend()
        )
    )
    assert {(shelf.colour, shelf.lamp.colour) for shelf in shelves} == {
        (shelf_colour, lamp_colour) for shelf_colour in Colour for lamp_colour in Colour
    }


def test_the_unstated_fields_of_a_factory_that_is_no_dataclass_are_generated():
    backend = EntityQueryLanguageGenerativeBackend(
        unstated_field_treatment=UnstatedFieldTreatment.FILL_EVERY_VALUE
    )
    torches = list(a(Torch)().evaluate(backend=backend))
    assert {torch.colour for torch in torches} == set(Colour)


def test_the_unstated_fields_of_a_resolved_pattern_are_generated():
    lamp = a(Lamp)(brightness=2.0)
    lamp.resolve()
    lamps = list(lamp.evaluate(backend=EntityQueryLanguageGenerativeBackend()))
    assert {lamp.colour for lamp in lamps} == set(Colour)


def test_a_field_stated_as_a_variable_is_not_generated():
    lamps = list(
        a(Lamp)(colour=variable(Colour, [Colour.GREEN])).evaluate(
            backend=EntityQueryLanguageGenerativeBackend()
        )
    )
    assert [lamp.colour for lamp in lamps] == [Colour.GREEN]


def test_an_unstated_field_holding_a_dataclass_is_generated_as_a_nested_pattern():
    shelves = list(
        a(LampShelf)().evaluate(backend=EntityQueryLanguageGenerativeBackend())
    )
    assert {(shelf.colour, shelf.lamp.colour) for shelf in shelves} == {
        (shelf_colour, lamp_colour) for shelf_colour in Colour for lamp_colour in Colour
    }


def test_an_unstated_field_holding_a_dataclass_with_a_default_keeps_it():
    shelves = list(
        a(LitShelf)().evaluate(backend=EntityQueryLanguageGenerativeBackend())
    )
    assert {shelf.colour for shelf in shelves} == set(Colour)
    assert [shelf.lamp for shelf in shelves] == [
        LitShelf(colour=shelf.colour).lamp for shelf in shelves
    ]


# %% optional fields holding dataclasses


def test_an_optional_part_is_left_unset_by_default():
    lamps = list(
        a(ShadedLamp)().evaluate(backend=EntityQueryLanguageGenerativeBackend())
    )
    assert {(lamp.colour, lamp.shade) for lamp in lamps} == {
        (colour, None) for colour in Colour
    }


def test_an_optional_part_without_a_default_left_unset_is_none():
    lamps = list(
        a(MountedLamp)().evaluate(backend=EntityQueryLanguageGenerativeBackend())
    )
    assert [lamp.shade for lamp in lamps] == [None]


def test_filling_every_part_generates_an_optional_part_as_a_nested_pattern():
    lamps = list(
        a(ShadedLamp)().evaluate(
            backend=EntityQueryLanguageGenerativeBackend(
                unstated_field_treatment=UnstatedFieldTreatment.FILL_EVERY_FIELD_AND_PART
            )
        )
    )
    assert {(lamp.colour, lamp.shade.colour) for lamp in lamps} == {
        (lamp_colour, shade_colour) for lamp_colour in Colour for shade_colour in Colour
    }


def test_filling_every_part_generates_a_part_with_a_default():
    shelves = list(
        a(LitShelf)().evaluate(
            backend=EntityQueryLanguageGenerativeBackend(
                unstated_field_treatment=UnstatedFieldTreatment.FILL_EVERY_FIELD_AND_PART
            )
        )
    )
    assert {(shelf.colour, shelf.lamp.colour) for shelf in shelves} == {
        (shelf_colour, lamp_colour) for shelf_colour in Colour for lamp_colour in Colour
    }


def test_keeping_defaults_keeps_an_optional_part_at_its_default():
    lamps = list(
        a(ShadedLamp)().evaluate(
            backend=EntityQueryLanguageGenerativeBackend(
                unstated_field_treatment=UnstatedFieldTreatment.KEEP_DEFAULTS,
            )
        )
    )
    assert {lamp.shade for lamp in lamps} == {ShadedLamp.shade}


def test_an_optional_part_of_an_enclosing_class_keeps_its_default():
    lamps = list(
        a(ChainedLamp)().evaluate(
            backend=EntityQueryLanguageGenerativeBackend(
                unstated_field_treatment=UnstatedFieldTreatment.FILL_EVERY_FIELD_AND_PART
            )
        )
    )
    assert {(lamp.colour, lamp.next_lamp) for lamp in lamps} == {
        (colour, ChainedLamp.next_lamp) for colour in Colour
    }


def test_required_fields_that_form_a_cycle_raise():
    with pytest.raises(RequiredFieldsFormACycle):
        list(a(PairedLamp)().evaluate(backend=EntityQueryLanguageGenerativeBackend()))
