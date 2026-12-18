"""
A field that a role or a derived association of a class declares is read off a variable
of the class as if the class declared it, only inside queries, and a declaration of it
nearer to the class must be substitutable for one farther up.
"""

from __future__ import annotations

import pytest

from krrood.entity_query_language.core.mapped_variable import (
    Attribute,
    DerivedAssociationValue,
    TakenRole,
)
from krrood.entity_query_language.factories import entity, variable
from krrood.exceptions import DomainModellingSkillIssue
from krrood.class_diagrams.exceptions import (
    AssociationFieldClashesWithMember,
    AssociationFieldNarrowedByRedeclaration,
    AssociationFieldNeverRead,
    AssociationFieldNotSubstitutable,
    SeveralAssociationsDeclareField,
)

from ...dataset.extended_grippers import (
    GraspStep,
    Gripper,
    GripperFeatures,
    RackSlotOccupant,
    SuctionGripper,
    Tray,
)
from ...dataset.narrowed_role_fields import (
    Barrel,
    CoveredBarrel,
    CoveredGlassBarrel,
    GlassBarrel,
    WoodenPallet,
)
from ...dataset.overridden_association_fields import (
    Bin,
    Crate,
    CubeBox,
    GlassCupboard,
    DeskLamp,
    ElectricCart,
    GlassShelf,
    GlassShelfFeatures,
    Lamp,
    LampFeatures,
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


def test_a_field_of_a_derived_association_is_read_through_the_association(
    grasp_steps,
):
    step = variable(GraspStep, domain=grasp_steps)
    is_mounted_high = step.gripper.is_mounted_high

    assert isinstance(is_mounted_high._child_, DerivedAssociationValue)
    assert is_mounted_high._child_._type_ is GripperFeatures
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
        RackSlotOccupant(associated_object=grasp_step.gripper, slot_number=slot_number)
        for slot_number, grasp_step in enumerate(grasp_steps)
    ]
    step = variable(GraspStep, domain=grasp_steps)

    assert entity(step).where(step.gripper.slot_number == 1).tolist() == [
        grasp_step
        for grasp_step in grasp_steps
        if grasp_step.gripper is occupants[1].associated_object
    ]


def test_a_field_of_a_role_ranges_over_every_role_the_taker_takes():
    gripper = Gripper(mount_height=1.0)
    occupants = [
        RackSlotOccupant(associated_object=gripper, slot_number=slot_number)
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


# %% fields declared again nearer to the class


def test_a_subclass_association_narrowing_the_type_through_a_type_parameter_is_read_off_the_subclass():
    material = variable(GlassShelf, domain=[]).material

    assert material._child_._type_ is GlassShelfFeatures


def test_a_subclass_association_changing_the_type_is_refused():
    with pytest.raises(AssociationFieldNotSubstitutable):
        variable(DeskLamp, domain=[]).brightness


def test_a_conflict_is_refused_whichever_field_is_read_first():
    with pytest.raises(AssociationFieldNotSubstitutable):
        variable(DeskLamp, domain=[]).power


def test_the_ancestor_of_a_conflicting_subclass_is_read_as_before():
    assert variable(Lamp, domain=[]).brightness._child_._type_ is LampFeatures


def test_a_subclass_role_hiding_a_derived_association_field_is_refused():
    with pytest.raises(AssociationFieldNotSubstitutable):
        variable(ElectricCart, domain=[]).owner_name


def test_a_subclass_field_of_a_subtype_hides_the_association_field():
    volume = variable(Crate, domain=[]).volume

    assert isinstance(volume, Attribute)
    assert volume._child_._type_ is Crate


def test_a_subclass_method_hiding_an_association_field_is_refused():
    with pytest.raises(AssociationFieldClashesWithMember):
        variable(CubeBox, domain=[]).volume


def test_an_association_field_the_class_declares_itself_is_refused():
    with pytest.raises(AssociationFieldNeverRead):
        variable(Bin, domain=[]).capacity


def test_a_conflict_between_association_fields_is_a_modelling_mistake():
    with pytest.raises(DomainModellingSkillIssue):
        variable(Bin, domain=[]).capacity


# %% roles narrowing the type of a field


def test_a_role_narrowing_a_field_through_a_type_parameter_is_read_off_the_subclass():
    assert variable(GlassBarrel, domain=[]).cover._child_._type_ is CoveredGlassBarrel


def test_the_role_binding_the_wider_type_is_read_off_the_ancestor():
    assert variable(Barrel, domain=[]).cover._child_._type_ is CoveredBarrel


def test_a_role_narrowing_a_field_by_redeclaring_it_is_refused():
    with pytest.raises(AssociationFieldNarrowedByRedeclaration):
        variable(WoodenPallet, domain=[]).load


def test_a_derived_association_narrowing_a_field_by_redeclaring_it_is_refused():
    with pytest.raises(AssociationFieldNarrowedByRedeclaration):
        variable(GlassCupboard, domain=[]).door_material
