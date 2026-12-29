import pytest

from krrood.entity_query_language.exceptions import (
    NoAttributeWithAccessPathName,
    UnboundPatternVariable,
)
from krrood.entity_query_language.factories import (
    a,
    variable,
)
from ..dataset.derived_attributes import Rectangle
from ..dataset.example_classes import (
    KRROODPose,
    KRROODPosition,
    KRROODOrientation,
    KRROODPositions,
)
from krrood.entity_query_language.query.match import Match
from krrood.parametrization.random_variable_generation import RandomVariableGeneration


def marked_for_generation(pattern: Match) -> Match:
    """
    :param pattern: A pattern.
    :return: The pattern, with every field it does not state left to be generated.
    """
    RandomVariableGeneration().state_fields_to_generate(expression=pattern)
    return pattern


def test_query_writing_with_match_and_copy():
    pose_pattern = marked_for_generation(
        a(KRROODPose)(position=a(KRROODPosition)(x=0.1), orientation=None)
    )

    pose = pose_pattern.construct_instance()
    assert pose.position.x == 0.1
    assert pose.position.y == ...
    assert pose.position.z == ...
    assert pose.orientation is None


def test_probable_variable_with_concrete_kwarg():
    query = marked_for_generation(
        a(KRROODPose)(
            position=a(KRROODPosition),
            orientation=KRROODOrientation(x=0.0, y=0.0, z=0.0, w=1.0),
        )
    )
    query.where(query.position.x > 0.5)
    instance = query.construct_instance()

    correct_instance = KRROODPose(
        position=KRROODPosition(x=..., y=..., z=...),
        orientation=KRROODOrientation(x=0.0, y=0.0, z=0.0, w=1.0),
    )

    assert instance == correct_instance
    assert len(list(query._matches_with_variables_)) == 4


def test_new_underspecified_with_factory():

    query = marked_for_generation(
        a(KRROODPose)(
            position=a(KRROODPosition.from_abc, target_type=KRROODPosition),
            orientation=KRROODOrientation(x=0.0, y=0.0, z=0.0, w=1.0),
        )
    )
    query.where(query.position.x > 0.5)
    query._get_expression_().build()
    r = query.construct_instance()
    assert r == KRROODPose(
        position=KRROODPosition(x=..., y=..., z=...),
        orientation=KRROODOrientation(x=0.0, y=0.0, z=0.0, w=1.0),
    )


# %% constructing an instance from the bindings of its pattern's variables


def test_match_constructs_an_instance_from_bindings_of_its_nested_pattern():
    stated_y, stated_z, bound_x = 1.0, 2.0, 5.0
    orientation = KRROODOrientation(x=0.0, y=0.0, z=0.0, w=1.0)
    query = marked_for_generation(
        a(KRROODPose)(
            position=a(KRROODPosition)(y=stated_y, z=stated_z),
            orientation=orientation,
        )
    )
    x = query._find_assigned_variable_(access_path_name="KRROODPose.position.x")
    instance = query._construct_instance_from_bindings_(bindings={x._id_: bound_x})
    assert instance == KRROODPose(
        position=KRROODPosition(x=bound_x, y=stated_y, z=stated_z),
        orientation=orientation,
    )


def test_match_constructs_list_elements_from_bindings():
    stated_x, bound_y, bound_z = 1.0, 0.0, 3.0
    stated_position = KRROODPosition(x=1, y=2, z=3)
    some_strings = ["a", "b"]
    query = marked_for_generation(
        a(KRROODPositions)(
            positions=[a(KRROODPosition)(x=stated_x), stated_position],
            some_strings=some_strings,
        )
    )
    y = query._find_assigned_variable_(
        access_path_name="KRROODPositions.positions[0].y"
    )
    z = query._find_assigned_variable_(
        access_path_name="KRROODPositions.positions[0].z"
    )
    instance = query._construct_instance_from_bindings_(
        bindings={y._id_: bound_y, z._id_: bound_z}
    )
    assert instance == KRROODPositions(
        positions=[KRROODPosition(x=stated_x, y=bound_y, z=bound_z), stated_position],
        some_strings=some_strings,
    )


def test_constructing_from_bindings_leaves_the_pattern_unchanged():
    query = marked_for_generation(a(KRROODPosition)(y=1.0, z=2.0))
    x = query._find_assigned_variable_(access_path_name="KRROODPosition.x")
    query._construct_instance_from_bindings_(bindings={x._id_: 5.0})
    assert query._kwargs_ == {"x": ..., "y": 1.0, "z": 2.0}
    assert x._value_ is ...


def test_constructing_from_bindings_rejects_an_unbound_pattern_variable():
    query = a(Rectangle)(width=variable(int, [1, 2]), height=3)
    with pytest.raises(UnboundPatternVariable):
        query._construct_instance_from_bindings_(bindings={})


# %% finding the variable a pattern assigns to an attribute


def test_match_finds_the_variable_its_pattern_assigns_to_an_attribute():
    stated_y, stated_z, bound_x = 1.0, 2.0, 5.0
    query = marked_for_generation(a(KRROODPosition)(y=stated_y, z=stated_z))
    x = query._find_assigned_variable_(access_path_name="KRROODPosition.x")
    instance = query._construct_instance_from_bindings_(bindings={x._id_: bound_x})
    assert instance == KRROODPosition(x=bound_x, y=stated_y, z=stated_z)


def test_finding_the_variable_of_an_attribute_the_pattern_lacks_is_refused():
    query = a(KRROODPosition)(y=1.0, z=2.0)
    with pytest.raises(NoAttributeWithAccessPathName):
        query._find_assigned_variable_(access_path_name="KRROODPosition.w")
