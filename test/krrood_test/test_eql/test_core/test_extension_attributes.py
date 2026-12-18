"""
A field that a role or a derived association of a class declares is read off a variable
of the class as if the class declared it, only inside queries.
"""

from __future__ import annotations

import pytest

from krrood.entity_query_language.core.mapped_variable import (
    Attribute,
    Conversion,
    TakenRole,
)
from krrood.entity_query_language.factories import entity, variable
from krrood.patterns.exceptions import SeveralAssociationsDeclareField

from ...dataset.extended_grippers import (
    GraspStep,
    Gripper,
    GripperFeatures,
    RackSlotOccupant,
    SuctionGripper,
    Tray,
)

# %% fixtures


@pytest.fixture
def grasp_steps() -> list[GraspStep]:
    """
    :return: A step grasping with a low gripper, then one with a high gripper.
    """
    return [
        GraspStep(gripper=Gripper(mount_height=0.5)),
        GraspStep(gripper=Gripper(mount_height=1.5)),
    ]


# %% a field of a derived association


def test_a_field_of_a_derived_association_selects_by_its_derived_value(grasp_steps):
    step = variable(GraspStep, domain=grasp_steps)

    assert entity(step).where(step.gripper.is_mounted_high).tolist() == [grasp_steps[1]]


def test_a_field_of_a_derived_association_is_read_through_its_alternative_constructor(
    grasp_steps,
):
    step = variable(GraspStep, domain=grasp_steps)
    is_mounted_high = step.gripper.is_mounted_high

    assert isinstance(is_mounted_high._child_, Conversion)
    assert is_mounted_high._child_._conversion_ == GripperFeatures.from_instance
    assert is_mounted_high._type_ is bool


def test_a_field_of_a_derived_association_is_named_like_a_field_of_the_class(
    grasp_steps,
):
    step = variable(GraspStep, domain=grasp_steps)
    is_mounted_high = step.gripper.is_mounted_high

    assert is_mounted_high._name_ == f"{step.gripper._name_}.is_mounted_high"
    assert (
        is_mounted_high.get_clean_name_from_mapped_variable()
        == "gripper.is_mounted_high"
    )


def test_a_field_of_a_derived_association_is_read_off_a_value_outside_a_query(
    grasp_steps,
):
    step = variable(GraspStep, domain=grasp_steps)

    assert [
        step.gripper.is_mounted_high.apply_mapping_on_external_root(instance=grasp_step)
        for grasp_step in grasp_steps
    ] == [
        GripperFeatures.from_instance(instance=grasp_step.gripper).is_mounted_high
        for grasp_step in grasp_steps
    ]


def test_a_field_of_a_derived_association_of_an_ancestor_is_read_off_a_subclass():
    gripper = SuctionGripper(mount_height=1.5)

    assert variable(SuctionGripper, domain=[gripper]).is_mounted_high.tolist() == [True]


def test_a_field_of_a_derived_association_is_no_attribute_of_the_object_itself(
    grasp_steps,
):
    with pytest.raises(AttributeError):
        grasp_steps[0].gripper.is_mounted_high


# %% a field of a role


def test_a_field_of_a_role_selects_the_takers_that_have_that_role(grasp_steps):
    occupants = [
        RackSlotOccupant(role_taker=grasp_step.gripper, slot_number=slot_number)
        for slot_number, grasp_step in enumerate(grasp_steps)
    ]
    step = variable(GraspStep, domain=grasp_steps)

    assert entity(step).where(step.gripper.slot_number == 1).tolist() == [
        grasp_step
        for grasp_step in grasp_steps
        if grasp_step.gripper is occupants[1].role_taker
    ]


def test_a_field_of_a_role_ranges_over_every_role_the_taker_takes():
    gripper = Gripper(mount_height=1.0)
    occupants = [
        RackSlotOccupant(role_taker=gripper, slot_number=slot_number)
        for slot_number in (3, 4)
    ]

    assert variable(Gripper, domain=[gripper]).slot_number.tolist() == [
        occupant.slot_number for occupant in occupants
    ]


def test_a_field_of_a_role_has_no_value_for_a_taker_without_the_role():
    gripper = Gripper(mount_height=1.0)

    assert variable(Gripper, domain=[gripper]).slot_number.tolist() == []


def test_a_field_of_a_role_is_read_through_the_roles_of_the_taker():
    slot_number = variable(Gripper, domain=[]).slot_number

    assert isinstance(slot_number._child_, TakenRole)
    assert slot_number._child_._type_ is RackSlotOccupant
    assert slot_number.get_clean_name_from_mapped_variable() == "slot_number"


# %% fields the class declares itself


def test_a_field_the_class_declares_is_read_off_the_object_itself(grasp_steps):
    gripper = variable(GraspStep, domain=grasp_steps).gripper
    mount_height = gripper.mount_height

    assert isinstance(mount_height, Attribute)
    assert mount_height._child_ is gripper


def test_a_field_no_extension_declares_is_read_off_the_object_itself(grasp_steps):
    gripper = variable(GraspStep, domain=grasp_steps).gripper

    assert gripper.serial_number._child_ is gripper


# %% several extensions declaring one field


def test_a_field_two_unrelated_extensions_declare_is_refused():
    with pytest.raises(SeveralAssociationsDeclareField):
        variable(Tray, domain=[]).load
