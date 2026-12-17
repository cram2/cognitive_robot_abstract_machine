"""
The domain of a field that a generated instance may or may not have: it holds wherever a
pattern builds the class of the field, and nowhere else.
"""

from __future__ import annotations

import pytest

from krrood.entity_query_language.backends import (
    EntityQueryLanguageBackend,
    EntityQueryLanguageGenerativeBackend,
)
from krrood.entity_query_language.exceptions import (
    DomainOfCollectionField,
    InvalidFieldOfDomain,
    MisplacedDomainIfPresent,
)
from krrood.entity_query_language.factories import (
    a,
    and_,
    domain_if_present,
    variable,
)

from ..dataset.plan_step_grippers import GripperRack
from ..dataset.plan_steps import (
    GraspStep,
    Gripper,
    Heading,
    LiftStep,
    RegraspStep,
    StepPlan,
    TurnSpeed,
    TurnStep,
)

# %% fixtures


@pytest.fixture
def rack() -> GripperRack:
    return GripperRack()


def generated(pattern) -> list:
    """
    :return: The instances generated for the pattern by enumeration.
    """
    return list(pattern.evaluate(backend=EntityQueryLanguageGenerativeBackend()))


# %% where the domain holds


def test_an_unstated_field_is_chosen_among_the_domain(rack):
    grasps = generated(
        a(GraspStep)().where(
            domain_if_present(variable(GraspStep).gripper, rack.grippers)
        )
    )
    assert [grasp.gripper for grasp in grasps] == rack.grippers


def test_the_domain_holds_for_a_part_that_has_the_field(rack):
    plans = generated(
        a(StepPlan)(steps=[a(GraspStep)(), a(LiftStep)()]).where(
            domain_if_present(variable(GraspStep).gripper, rack.grippers)
        )
    )
    assert {id(plan.steps[0].gripper) for plan in plans} == {
        id(gripper) for gripper in rack.grippers
    }


def test_a_pattern_without_the_field_is_unaffected(rack):
    lifts = generated(
        a(LiftStep)().where(
            domain_if_present(variable(GraspStep).gripper, rack.grippers)
        )
    )
    assert lifts and all(isinstance(lift, LiftStep) for lift in lifts)


def test_a_stated_field_keeps_its_value(rack):
    stated_gripper = Gripper(mount_height=1.0, serial_number=3)
    [grasp] = generated(
        a(GraspStep)(gripper=stated_gripper).where(
            domain_if_present(variable(GraspStep).gripper, rack.grippers)
        )
    )
    assert grasp.gripper is stated_gripper


def test_every_field_chooses_independently(rack):
    regrasps = generated(
        a(RegraspStep)().where(
            domain_if_present(variable(RegraspStep).releasing_gripper, rack.grippers),
            domain_if_present(variable(RegraspStep).taking_gripper, rack.grippers),
        )
    )
    assert len(regrasps) == len(rack.grippers) ** 2


# %% optional fields


def test_an_optional_field_the_treatment_leaves_unset_stays_unset(rack):
    turns = generated(
        a(TurnStep)(heading=Heading(), speed=TurnSpeed.SLOW, signal=None).where(
            domain_if_present(variable(TurnStep).watched_gripper, rack.grippers)
        )
    )
    assert {turn.watched_gripper for turn in turns} == {None}


def test_an_optional_field_asked_for_is_chosen_among_the_domain(rack):
    turns = generated(
        a(TurnStep)(
            heading=Heading(),
            speed=TurnSpeed.SLOW,
            signal=None,
            watched_gripper=...,
        ).where(domain_if_present(variable(TurnStep).watched_gripper, rack.grippers))
    )
    assert [turn.watched_gripper for turn in turns] == rack.grippers


# %% refused uses


def test_a_domain_stated_for_something_other_than_a_field_is_refused(rack):
    with pytest.raises(InvalidFieldOfDomain):
        domain_if_present(GraspStep, rack.grippers)


def test_a_domain_of_a_collection_is_refused():
    pattern = a(StepPlan)().where(domain_if_present(variable(StepPlan).steps, []))
    with pytest.raises(DomainOfCollectionField):
        generated(pattern)


def test_a_domain_inside_a_logical_operator_is_refused(rack):
    with pytest.raises(MisplacedDomainIfPresent):
        and_(domain_if_present(variable(GraspStep).gripper, rack.grippers))


def test_a_selecting_backend_refuses_a_pattern_with_a_domain(rack):
    pattern = (
        a(GraspStep)()
        .from_(domain=[GraspStep(gripper=rack.low_gripper)])
        .where(domain_if_present(variable(GraspStep).gripper, rack.grippers))
    )
    with pytest.raises(MisplacedDomainIfPresent):
        list(pattern.evaluate(backend=EntityQueryLanguageBackend()))
