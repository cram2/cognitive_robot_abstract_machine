"""
Weighing the structures of drawn plans by how well the objects of the current world fit
the steps that refer to them.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy.special import logsumexp

from krrood.entity_query_language.factories import (
    a,
    for_all,
    implies,
    in_,
    or_,
    variable,
    variable_from,
)
from krrood.entity_query_language.operators.core_logical_operators import OR
from krrood.entity_query_language.predicate import HasType
from krrood.entity_query_language.query.match import Match
from krrood.parametrization.model_registries import RelationalCircuitRegistry
from krrood.parametrization.parameterizer import UnderspecifiedParameters
from krrood.parametrization.probabilistic_backend import ProbabilisticBackend
from krrood.parametrization.sampled_variable import SampledVariable
from krrood.probabilistic_models.learning.structure.jpt.jpt import JointProbabilityTree
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.open_structure_limits import (
    OpenStructureLimits,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.part_learning_methods import (
    PartLearningMethods,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.relational_probabilistic_circuit import (
    RelationalProbabilisticCircuit,
)

from ..dataset.plan_step_grippers import GripperRack
from ..dataset.plan_steps import (
    GraspStep,
    Gripper,
    GripperFeatures,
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


def grippers_of_which_two_tie() -> list[Gripper]:
    """
    :return: A low gripper and two high ones that no feature tells apart.
    """
    return [
        Gripper(mount_height=mount_height, serial_number=serial_number)
        for serial_number, mount_height in enumerate([0.5, 1.5, 1.5])
    ]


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
    return {
        step: probability
        for (step,), probability in probabilities_of_plans(
            registry=registry, plan=plan
        ).items()
    }


def probabilities_of_plans(
    *, registry: RelationalCircuitRegistry, plan: Match[StepPlan] | OR
) -> dict[tuple[type[PlanStep], ...], float]:
    """
    :param registry: The registry of the learned circuit.
    :param plan: A plan, or alternatives of them, whose steps are left open.
    :return: The probability of every sequence of kinds of steps the plan may take.
    """
    grounding = registry.structure_grounding(
        field_generation=ProbabilisticBackend(model_registry=registry),
        validate_samples_with_query=True,
    )
    return {
        tuple(structure.part_classes["steps"]): float(np.exp(structure.log_weight))
        for structure in grounding.structures_to_sample(
            query=plan
        ).most_probable_structures()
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
    grippers = grippers_of_which_two_tie()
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


# %% one variable assigned to several attributes


@pytest.fixture(scope="module")
def registry_of_changed_grippers() -> RelationalCircuitRegistry:
    """
    Learned from plans of which half regrasp and half lift, where no regrasp takes with
    the gripper it releases with: two thirds change between heights, a third changes
    between two high grippers.
    """
    low, high, other_high = [
        Gripper(mount_height=mount_height, serial_number=serial_number)
        for serial_number, mount_height in enumerate([0.5, 1.5, 1.5])
    ]
    regrasps = [
        RegraspStep(releasing_gripper=releasing, taking_gripper=taking)
        for releasing, taking in [(low, high), (high, low), (high, other_high)]
    ]
    [lift, _] = [
        step
        for plan in GripperUsePlanWriter().plans(repetitions=1)
        for step in plan.steps
        if isinstance(step, LiftStep)
    ]
    return RelationalCircuitRegistry(
        relational_probabilistic_circuit=RelationalProbabilisticCircuit(
            part_learning_methods=PartLearningMethods(
                default=JointProbabilityTree(minimum_samples_per_leaf=1)
            )
        ).fit(
            instances=[StepPlan(steps=[step]) for step in [*regrasps, *[lift] * 3] * 10]
        )
    )


def regrasp_with_one_of(*, grippers: list[Gripper]) -> Match[StepPlan]:
    """
    :param grippers: The grippers to choose among.
    :return: A plan of one regrasp that takes with the gripper it releases with.
    """
    gripper = variable(Gripper, grippers)
    return a(StepPlan)(
        steps=[a(RegraspStep)(releasing_gripper=gripper, taking_gripper=gripper)]
    )


def test_an_object_chosen_for_two_attributes_fits_both_of_them(
    registry_of_changed_grippers,
):
    grippers = [
        Gripper(mount_height=mount_height, serial_number=serial_number)
        for serial_number, mount_height in enumerate([0.5, 1.5, 1.5])
    ]
    np.random.seed(0)
    steps = [
        plan.steps[0]
        for plan in regrasp_with_one_of(grippers=grippers)
        .limit(n=100)
        .evaluate(
            backend=ProbabilisticBackend(model_registry=registry_of_changed_grippers)
        )
    ]
    assert all(step.releasing_gripper is step.taking_gripper for step in steps)
    assert {step.releasing_gripper.serial_number for step in steps} == {1, 2}


def test_a_step_is_not_taken_if_no_object_fits_both_of_its_attributes(
    registry_of_changed_grippers,
):
    low = [GripperRack().low_gripper]
    probabilities = probabilities_of_plans(
        registry=registry_of_changed_grippers,
        plan=or_(regrasp_with_one_of(grippers=low), a(StepPlan)(steps=[a(LiftStep)()])),
    )
    assert probabilities == pytest.approx({(LiftStep,): 1.0})


def test_choosing_one_object_for_two_attributes_is_not_compared_to_choosing_it_for_one():
    gripper = variable(Gripper, GripperRack().grippers)
    parameters_of_one, parameters_of_two = [
        UnderspecifiedParameters(statement=statement)
        for statement in (
            a(GraspStep)(gripper=gripper),
            a(RegraspStep)(releasing_gripper=gripper, taking_gripper=gripper),
        )
    ]
    assert parameters_of_one.modelled_choices(
        modelled_variables=parameters_of_one.variables.values()
    ) != parameters_of_two.modelled_choices(
        modelled_variables=parameters_of_two.variables.values()
    )


# %% plans of several steps


@pytest.fixture(scope="module")
def registry_of_two_steps() -> RelationalCircuitRegistry:
    """
    Learned from plans of two steps, where both grasp or both inspect a mount, or one
    does either and the other lifts.
    """
    [grasp_high, _, _, grasp_low, inspect_low, _, _, inspect_high, lift, _] = [
        step
        for plan in GripperUsePlanWriter().plans(repetitions=1)
        for step in plan.steps
    ]
    sequences = [
        *([[grasp_high, grasp_high]] * 3),
        [grasp_low, grasp_low],
        *([[inspect_low, inspect_low]] * 3),
        [inspect_high, inspect_high],
        *([[grasp_high, lift]] * 3),
        [grasp_low, lift],
        *([[inspect_low, lift]] * 3),
        [inspect_high, lift],
        *([[lift, lift]] * 4),
    ]
    return RelationalCircuitRegistry(
        relational_probabilistic_circuit=RelationalProbabilisticCircuit(
            part_learning_methods=PartLearningMethods(
                default=JointProbabilityTree(minimum_samples_per_leaf=1)
            )
        ).fit(instances=[StepPlan(steps=steps) for steps in sequences * 10])
    )


def test_only_plans_that_choose_equally_often_are_weighed_against_each_other(
    registry_of_two_steps,
):
    high = [GripperRack().high_gripper]
    probabilities = probabilities_of_plans(
        registry=registry_of_two_steps,
        plan=plan_choosing_among(grasping_grippers=high, inspected_grippers=high),
    )
    likelihood_of_grasping, likelihood_of_inspecting = 0.75, 0.25
    two_choices = likelihood_of_grasping**2 + likelihood_of_inspecting**2
    assert probabilities == pytest.approx(
        {
            (GraspStep, GraspStep): 0.4 * likelihood_of_grasping**2 / two_choices,
            (InspectMountStep, InspectMountStep): (
                0.4 * likelihood_of_inspecting**2 / two_choices
            ),
            (GraspStep, LiftStep): 0.4 * likelihood_of_grasping,
            (InspectMountStep, LiftStep): 0.4 * likelihood_of_inspecting,
            (LiftStep, LiftStep): 0.2,
        }
    )


def test_the_probability_of_the_objects_is_the_sum_over_all_choices(
    registry_of_two_steps,
):
    grippers = grippers_of_which_two_tie()
    parameters = UnderspecifiedParameters(
        statement=a(StepPlan)(
            steps=[
                a(GraspStep)(gripper=variable(Gripper, grippers)),
                a(GraspStep)(gripper=variable(Gripper, grippers)),
            ]
        )
    )
    model = registry_of_two_steps.get_model(parameters=parameters)
    features = model.marginal(
        variables=[
            variable_ for variable_ in model.variables if ".gripper." in variable_.name
        ]
    )
    choices = [
        [
            SampledVariable(variable=variable_).value_to_sample(
                value=(
                    gripper.mount_height
                    if variable_.name.endswith(".mount_height")
                    else GripperFeatures.from_instance(instance=gripper).is_mounted_high
                )
            )
            for variable_ in features.variables
            for gripper in [first if "steps[0]" in variable_.name else second]
        ]
        for first, second in itertools.product(grippers, repeat=2)
    ]
    assert parameters.log_truncated_to_domains(
        model=model
    ).log_probability == pytest.approx(
        logsumexp(features.log_likelihood(events=np.array(choices, dtype=float)))
    )


def test_structures_no_object_fits_do_not_count_towards_the_limit(registry):
    unlike_any_seen = [Gripper(mount_height=30.0, serial_number=0)]
    grippers = GripperRack().grippers
    limited = RelationalCircuitRegistry(
        relational_probabilistic_circuit=registry.relational_probabilistic_circuit,
        open_structure_limits=OpenStructureLimits(maximum_number_of_structures=2),
    )
    probabilities = probabilities_of_steps(
        registry=limited,
        plan=plan_choosing_among(
            grasping_grippers=unlike_any_seen, inspected_grippers=grippers
        ),
    )
    assert probabilities == pytest.approx({InspectMountStep: 2 / 3, LiftStep: 1 / 3})
