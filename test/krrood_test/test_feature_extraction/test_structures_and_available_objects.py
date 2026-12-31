"""
Weighing the structures of drawn plans by how well the objects of the current world fit
the steps that refer to them.
"""

from __future__ import annotations

import numpy as np
import pytest

from krrood.entity_query_language.factories import (
    a,
    for_all,
    implies,
    in_,
    or_,
    variable,
    variable_from,
)
from krrood.entity_query_language.predicate import HasType
from krrood.entity_query_language.query.match import Match
from krrood.parametrization.model_registries import RelationalCircuitRegistry
from krrood.parametrization.probabilistic_backend import ProbabilisticBackend
from krrood.probabilistic_models.probabilistic_circuit.relational.relational_probabilistic_circuit import (
    RelationalProbabilisticCircuit,
)

from ..dataset.plan_step_grippers import GripperRack
from ..dataset.plan_steps import (
    GraspStep,
    Gripper,
    GripperUsePlanWriter,
    InspectMountStep,
    LiftStep,
    PlanStep,
    RegraspPlanWriter,
    RegraspStep,
    StepPlan,
)

# %% plans whose steps choose among the grippers of a world


@pytest.fixture(scope="module")
def registry() -> RelationalCircuitRegistry:
    """
    Learned from plans of which 40% grasp, 40% inspect a mount and 20% lift.
    """
    return RelationalCircuitRegistry(
        relational_probabilistic_circuit=RelationalProbabilisticCircuit().fit(
            instances=GripperUsePlanWriter().plans(repetitions=10)
        )
    )


def plan_choosing_among(
    *, grasping_grippers: list[Gripper], inspected_grippers: list[Gripper]
) -> Match[StepPlan]:
    """
    :param grasping_grippers: The grippers a grasp chooses among.
    :param inspected_grippers: The grippers an inspection of a mount chooses among.
    :return: A plan that leaves its steps open.
    """
    plan = a(StepPlan)()
    step = variable_from(plan.steps)
    plan.where(
        for_all(
            step,
            implies(
                HasType(variable=step, types_=GraspStep),
                in_(step.gripper, grasping_grippers),
            ),
        ),
        for_all(
            step,
            implies(
                HasType(variable=step, types_=InspectMountStep),
                in_(step.inspected_mount, inspected_grippers),
            ),
        ),
    )
    return plan


def probabilities_of_steps(
    *, registry: RelationalCircuitRegistry, plan: Match[StepPlan]
) -> dict[type[PlanStep], float]:
    """
    :param registry: The registry of the learned circuit.
    :param plan: A plan of one step, which it leaves open.
    :return: The probability of every kind of step the plan may take.
    """
    grounding = registry.structure_grounding(
        field_generation=ProbabilisticBackend(model_registry=registry),
        are_instances_checked=True,
    )
    structures = grounding.structures_to_draw(query=plan).most_probable_structures()
    return {
        structure.part_classes["steps"][0]: float(np.exp(structure.log_weight))
        for structure in structures
    }


def test_objects_that_fit_one_step_better_make_it_more_probable(registry):
    high = [GripperRack().high_gripper]
    probabilities = probabilities_of_steps(
        registry=registry,
        plan=plan_choosing_among(grasping_grippers=high, inspected_grippers=high),
    )
    assert probabilities == pytest.approx(
        {GraspStep: 0.6, InspectMountStep: 0.2, LiftStep: 0.2}
    )


def test_a_world_like_that_of_the_training_plans_keeps_the_learned_probabilities(
    registry,
):
    grippers = GripperRack().grippers
    probabilities = probabilities_of_steps(
        registry=registry,
        plan=plan_choosing_among(
            grasping_grippers=grippers, inspected_grippers=grippers
        ),
    )
    assert probabilities == pytest.approx(
        {GraspStep: 0.4, InspectMountStep: 0.4, LiftStep: 0.2}
    )


def test_steps_that_choose_among_different_objects_are_not_compared(registry):
    rack = GripperRack()
    probabilities = probabilities_of_steps(
        registry=registry,
        plan=plan_choosing_among(
            grasping_grippers=[rack.high_gripper],
            inspected_grippers=[rack.low_gripper],
        ),
    )
    assert probabilities == pytest.approx(
        {GraspStep: 0.4, InspectMountStep: 0.4, LiftStep: 0.2}
    )


def test_a_step_that_no_object_fits_is_not_taken(registry):
    unlike_any_seen = [Gripper(mount_height=30.0, serial_number=0)]
    probabilities = probabilities_of_steps(
        registry=registry,
        plan=plan_choosing_among(
            grasping_grippers=unlike_any_seen,
            inspected_grippers=GripperRack().grippers,
        ),
    )
    assert probabilities == pytest.approx({InspectMountStep: 2 / 3, LiftStep: 1 / 3})


def test_every_object_counts_even_if_no_feature_tells_it_from_another(registry):
    grippers = [
        Gripper(mount_height=mount_height, serial_number=serial_number)
        for serial_number, mount_height in enumerate([0.5, 1.5, 1.5])
    ]
    probabilities = probabilities_of_steps(
        registry=registry,
        plan=plan_choosing_among(
            grasping_grippers=grippers, inspected_grippers=grippers
        ),
    )
    assert probabilities == pytest.approx(
        {GraspStep: 7 / 15, InspectMountStep: 1 / 3, LiftStep: 0.2}
    )


def test_drawn_plans_follow_the_probabilities_the_objects_give(registry):
    high = [GripperRack().high_gripper]
    np.random.seed(0)
    plans = list(
        plan_choosing_among(grasping_grippers=high, inspected_grippers=high)
        .limit(n=500)
        .evaluate(backend=ProbabilisticBackend(model_registry=registry))
    )
    share = np.mean([isinstance(plan.steps[0], GraspStep) for plan in plans])
    assert share == pytest.approx(0.6, abs=0.07)


def test_using_one_object_twice_does_not_make_a_step_more_probable_in_a_small_world():
    writer = GripperUsePlanWriter()
    plans = [
        *(
            plan
            for mount_height in (writer.low_mount_height, writer.high_mount_height)
            for plan in RegraspPlanWriter(
                lowest_mount_height=mount_height, highest_mount_height=mount_height
            ).plans(count=20, seed=0)
        ),
        *(
            plan
            for plan in writer.plans(repetitions=20)
            if isinstance(plan.steps[0], LiftStep)
        ),
    ]
    registry = RelationalCircuitRegistry(
        relational_probabilistic_circuit=RelationalProbabilisticCircuit().fit(
            instances=plans
        )
    )
    high = [GripperRack().high_gripper]
    plan = or_(
        a(StepPlan)(
            steps=[
                a(RegraspStep)(
                    releasing_gripper=variable(Gripper, high),
                    taking_gripper=variable(Gripper, high),
                )
            ]
        ),
        a(StepPlan)(steps=[a(LiftStep)()]),
    )
    assert probabilities_of_steps(registry=registry, plan=plan) == pytest.approx(
        {RegraspStep: 0.5, LiftStep: 0.5}
    )
