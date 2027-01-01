"""
Learning and drawing plans whose steps get their parameters from parameter mixins, look
for a class of item, and drive to a spot that computes from its coordinates.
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
    type_,
    variable,
    variable_from,
)
from krrood.entity_query_language.predicate import HasType
from krrood.entity_query_language.query.unstated_fields import UnstatedFieldTreatment
from krrood.parametrization.feature_extraction.feature_extractor import (
    FeatureExtractor,
)
from krrood.parametrization.model_registries import RelationalCircuitRegistry
from krrood.parametrization.parameterizer import UnderspecifiedParameters
from krrood.parametrization.probabilistic_backend import ProbabilisticBackend
from krrood.probabilistic_models.probabilistic_circuit.relational.relational_probabilistic_circuit import (
    RelationalProbabilisticCircuit,
)
from krrood.probabilistic_models.learning.structure.jpt.jpt import JointProbabilityTree
from krrood.probabilistic_models.probabilistic_circuit.relational.part_learning_methods import (
    PartLearningMethods,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structure_distribution import (
    StructureGrounding,
)

from ..dataset.plan_step_grippers import (
    GripperRack,
    TwinGripperRack,
)
from ..dataset.plan_steps import (
    DetourPlanWriter,
    GripPlanWriter,
    GripPreset,
    PresetGrip,
    Cup,
    DriveStep,
    FloorGoal,
    GraspStep,
    Heading,
    InspectMountPlanWriter,
    InspectStep,
    InspectionRound,
    InspectionRoundPlanWriter,
    LiftHeight,
    LiftStep,
    StepPlan,
    ParkPlanWriter,
    PatrolPlanWriter,
    Gripper,
    InspectMountStep,
    Mounted,
    ParkStep,
    RegraspPlanWriter,
    RegraspStep,
    RoutePlanWriter,
    StepPlanWriter,
    TurnPlanWriter,
    TurnSpeed,
    TurnStep,
)

# %% fixtures


@pytest.fixture
def plans() -> list[StepPlan]:
    return StepPlanWriter().plans(count=30, seed=0)


@pytest.fixture
def plan_circuit(plans) -> RelationalProbabilisticCircuit:
    return RelationalProbabilisticCircuit().fit(instances=plans)


@pytest.fixture
def plan_registry(plan_circuit) -> RelationalCircuitRegistry:
    return RelationalCircuitRegistry(relational_probabilistic_circuit=plan_circuit)


def registry_learned_from(plans: list[StepPlan]) -> RelationalCircuitRegistry:
    """
    :return: The registry of a circuit whose parts are trees of few, large leaves,
        learned from the plans.
    """
    return RelationalCircuitRegistry(
        relational_probabilistic_circuit=RelationalProbabilisticCircuit(
            part_learning_methods=PartLearningMethods(
                default=JointProbabilityTree(minimum_samples_per_leaf=0.2)
            ),
        ).fit(instances=plans)
    )


@pytest.fixture
def objects_with_extracted_features(monkeypatch) -> list:
    """
    The objects whose features were computed, one entry per computation.
    """
    computed = []
    apply_mapping = FeatureExtractor.apply_mapping
    monkeypatch.setattr(
        FeatureExtractor,
        "apply_mapping",
        lambda extractor, *, instance: (
            computed.append(instance) or apply_mapping(extractor, instance=instance)
        ),
    )
    return computed


def steps_of_structures(structures) -> set[tuple[type, ...]]:
    """
    :return: The classes of the steps of every structure of the distribution.
    """
    return {
        tuple(structure.part_classes["steps"])
        for structure in structures.most_probable_structures()
    }


def drawn_plans(registry: RelationalCircuitRegistry, query) -> list[StepPlan]:
    """
    :return: Plans the probabilistic backend draws for the query.
    """
    np.random.seed(0)
    backend = ProbabilisticBackend(model_registry=registry)
    return list(query.limit(n=20).evaluate(backend=backend))


def parks_grippers_of(*, rack: GripperRack):
    """
    :return: A plan of one step that parks one gripper of the rack.
    """
    return a(StepPlan)(
        steps=[a(ParkStep)(parked_grippers=[variable(Gripper, rack.grippers)])]
    )


def regrasp_among(*, rack: GripperRack | TwinGripperRack):
    """
    :return: A step that hands an object from one gripper of the rack to another.
    """
    return a(RegraspStep)(
        releasing_gripper=variable(Gripper, rack.grippers),
        taking_gripper=variable(Gripper, rack.grippers),
    )


# %% the fields of parameter mixins


def test_drawn_steps_hold_the_parameters_their_mixins_add(plan_registry):
    steps = [
        step
        for plan in drawn_plans(plan_registry, a(StepPlan)())
        for step in plan.steps
    ]
    assert all(
        isinstance(step.lift_height, LiftHeight)
        for step in steps
        if isinstance(step, LiftStep)
    )
    assert all(
        isinstance(step.drive_speed, float) and isinstance(step.floor_goal, FloorGoal)
        for step in steps
        if isinstance(step, DriveStep)
    )


def test_drawn_steps_hold_the_classes_they_look_for(plan_registry):
    steps = [
        step
        for plan in drawn_plans(plan_registry, a(StepPlan)())
        for step in plan.steps
        if isinstance(step, InspectStep)
    ]
    assert steps
    assert {step.looked_for for step in steps} == {Cup}


def open_steps_of_structures(plan_circuit) -> set[tuple[type, ...]]:
    """
    :return: The classes of the steps of every structure of a plan left open.
    """
    return steps_of_structures(
        StructureGrounding(relational_circuit=plan_circuit).ground(query=a(StepPlan)())
    )


@pytest.mark.parametrize(
    ["condition", "last_step"],
    [
        pytest.param(
            lambda step: step.lift_height == LiftHeight.HIGH,
            LiftStep,
            id="a parameter of a mixin",
        ),
        pytest.param(
            lambda step: step.looked_for == Cup, InspectStep, id="a class a step holds"
        ),
    ],
)
def test_a_condition_on_a_parameter_of_the_last_step_selects_structures(
    plan_circuit, plan_registry, condition, last_step
):
    plan = a(StepPlan)()
    plan.where(condition(plan.steps[-1]))
    structures = StructureGrounding(
        relational_circuit=plan_circuit, parameter_models=plan_registry
    ).ground(query=plan)
    assert steps_of_structures(structures) == {
        steps
        for steps in open_steps_of_structures(plan_circuit)
        if steps[-1] is last_step
    }


# %% parts that compute from their fields


def test_a_step_whose_goal_computes_from_its_fields_is_drawn(plan_registry):
    plan = a(StepPlan)()
    plan.where(type_(plan.steps[0]) == DriveStep)
    drives = [plan.steps[0] for plan in drawn_plans(plan_registry, plan)]
    assert len(drives) == 20
    assert all(
        drive.floor_goal.distance
        == pytest.approx(np.hypot(drive.floor_goal.x, drive.floor_goal.y))
        for drive in drives
    )


def test_drawn_steps_satisfy_a_condition_on_a_computed_field(plan_registry):
    plan = a(StepPlan)()
    plan.where(
        type_(plan.steps[0]) == DriveStep, plan.steps[0].floor_goal.distance > 5.5
    )
    plans = drawn_plans(plan_registry, plan)
    assert len(plans) == 20
    assert all(plan.steps[0].floor_goal.distance > 5.5 for plan in plans)


def test_a_computed_field_in_an_alternative_excludes_no_satisfying_plan(plan_registry):
    plan = a(StepPlan)()
    plan.where(
        type_(plan.steps[0]) == DriveStep,
        or_(plan.steps[0].floor_goal.distance > 5.5, plan.steps[0].floor_goal.x < 2.0),
    )
    goals = [plan.steps[0].floor_goal for plan in drawn_plans(plan_registry, plan)]
    assert len(goals) == 20
    assert all(goal.distance > 5.5 or goal.x < 2.0 for goal in goals)
    assert any(goal.x >= 2.0 for goal in goals)


def test_a_drawn_object_keeps_the_default_of_a_relation_its_definition_excludes(
    plan_registry,
):
    plan = a(StepPlan)()
    plan.where(type_(plan.steps[0]) == GraspStep)
    grippers = [plan.steps[0].gripper for plan in drawn_plans(plan_registry, plan)]
    assert len(grippers) == 20
    assert all(gripper.fingers == [] for gripper in grippers)


# %% domains the conditions of an open plan imply


def test_the_steps_of_a_drawn_structure_choose_from_the_domain_a_condition_implies(
    plan_registry,
):
    rack = GripperRack()
    plan = a(StepPlan)()
    step = variable_from(plan.steps)
    plan.where(
        type_(plan.steps[0]) == GraspStep,
        for_all(
            step,
            implies(
                HasType(variable=step, types_=GraspStep),
                in_(step.gripper, rack.grippers),
            ),
        ),
    )
    grasps = [
        step
        for plan in drawn_plans(plan_registry, plan)
        for step in plan.steps
        if isinstance(step, GraspStep)
    ]
    assert len(grasps) >= 20
    assert all(grasp.gripper is rack.high_gripper for grasp in grasps)


# %% values built through an alternative mapping


def holds_learned_values(heading: Heading) -> bool:
    """
    :return: Whether the heading is one, with coordinates as in the training plans.
    """
    return (
        isinstance(heading, Heading)
        and 2.0 <= heading.x <= 3.0
        and -1.0 <= heading.y <= -0.5
    )


@pytest.fixture
def turn_registry() -> RelationalCircuitRegistry:
    return registry_learned_from(TurnPlanWriter().plans(count=20, seed=0))


def test_an_optional_field_followed_but_never_set_in_training_stays_none(
    turn_registry,
):
    np.random.seed(0)
    backend = ProbabilisticBackend(
        model_registry=turn_registry,
        unstated_field_treatment=UnstatedFieldTreatment.FILL_EVERY_FIELD_AND_PART,
    )
    plans = list(a(StepPlan)().limit(n=10).evaluate(backend=backend))
    assert all(plan.steps[0].stopover is None for plan in plans)


def test_a_drawn_value_built_through_its_mapping_holds_the_learned_values(
    turn_registry,
):
    headings = [
        plan.steps[0].heading for plan in drawn_plans(turn_registry, a(StepPlan)())
    ]
    assert all(holds_learned_values(heading) for heading in headings)


def test_a_drawn_field_of_an_integer_enumeration_holds_its_members(turn_registry):
    plans = drawn_plans(turn_registry, a(StepPlan)())
    assert all(plan.steps[0].speed is TurnSpeed.SLOW for plan in plans)


def test_an_optional_field_unset_in_every_training_plan_keeps_its_default(
    turn_registry,
):
    plans = drawn_plans(turn_registry, a(StepPlan)())
    assert all(isinstance(plan.steps[0], TurnStep) for plan in plans)
    assert all(plan.steps[0].signal is None for plan in plans)


def test_an_optional_field_set_in_training_holds_the_object_whose_features_fit(
    turn_registry,
):
    rack = GripperRack()
    turn = a(TurnStep)(heading=a(Heading)(reference=variable(Gripper, rack.grippers)))
    plans = drawn_plans(turn_registry, a(StepPlan)(steps=[turn]))
    assert all(plan.steps[0].heading.reference is rack.high_gripper for plan in plans)


# %% relations of drawn parts


@pytest.fixture
def inspection_round_registry() -> RelationalCircuitRegistry:
    return RelationalCircuitRegistry(
        relational_probabilistic_circuit=RelationalProbabilisticCircuit().fit(
            instances=InspectionRoundPlanWriter().plans(count=10)
        )
    )


def inspects_twice(inspection_round: InspectionRound) -> bool:
    """
    :return: Whether the round is made of two inspections that look for a cup.
    """
    return [
        (type(inspection), inspection.looked_for)
        for inspection in inspection_round.inspections
    ] == [(InspectStep, Cup), (InspectStep, Cup)]


def test_a_drawn_part_gets_the_structure_of_its_own_relation(
    inspection_round_registry,
):
    rounds = [
        plan.steps[0] for plan in drawn_plans(inspection_round_registry, a(StepPlan)())
    ]
    assert all(isinstance(round_, InspectionRound) for round_ in rounds)
    assert all(inspects_twice(round_) for round_ in rounds)


def test_a_stated_part_gets_the_structure_of_its_own_relation(
    inspection_round_registry,
):
    rounds = [
        plan.steps[0]
        for plan in drawn_plans(
            inspection_round_registry, a(StepPlan)(steps=[a(InspectionRound)()])
        )
    ]
    assert all(
        [type(inspection) for inspection in round_.inspections]
        == [InspectStep, InspectStep]
        for round_ in rounds
    )


def test_a_drawn_collection_holds_the_objects_whose_features_fit():
    registry = registry_learned_from(ParkPlanWriter().plans(count=20, seed=0))
    rack = GripperRack()
    plans = drawn_plans(registry, parks_grippers_of(rack=rack))
    assert all(plan.steps[0].parked_grippers == [rack.high_gripper] for plan in plans)


def test_an_object_referred_to_twice_is_drawn_once_among_objects_whose_features_tie():
    rack = TwinGripperRack()
    mount_heights = dict(
        lowest_mount_height=rack.first_gripper.mount_height,
        highest_mount_height=rack.first_gripper.mount_height,
    )
    registry = registry_learned_from(
        RegraspPlanWriter(**mount_heights).plans(count=20, seed=0)
    )
    query = a(StepPlan)(steps=[regrasp_among(rack=rack)])
    steps = [plan.steps[0] for plan in drawn_plans(registry, query)]
    assert all(step.releasing_gripper is step.taking_gripper for step in steps)


def test_a_drawn_part_of_a_mapped_class_holds_the_values_of_its_mapping():
    registry = registry_learned_from(RoutePlanWriter().plans(count=20, seed=0))
    headings = [
        heading
        for plan in drawn_plans(registry, a(StepPlan)())
        for heading in plan.steps[0].headings
    ]
    assert all(holds_learned_values(heading) for heading in headings)


def test_a_field_typed_by_a_mixin_holds_the_object_whose_features_fit():
    registry = registry_learned_from(InspectMountPlanWriter().plans(count=20, seed=0))
    rack = GripperRack()
    inspection = a(InspectMountStep)(inspected_mount=variable(Mounted, rack.grippers))
    plans = drawn_plans(registry, a(StepPlan)(steps=[inspection]))
    assert all(plan.steps[0].inspected_mount is rack.high_gripper for plan in plans)


# %% relations of a single nested field


def test_a_drawn_single_field_gets_the_structure_of_its_own_relation():
    registry = registry_learned_from(PatrolPlanWriter().plans(count=20, seed=0))
    patrols = [plan.steps[0] for plan in drawn_plans(registry, a(StepPlan)())]
    assert all(inspects_twice(patrol.inspection_round) for patrol in patrols)
    assert all(0.4 <= patrol.pace <= 0.6 for patrol in patrols)


def test_objects_referred_to_twice_have_their_features_computed_once(
    objects_with_extracted_features,
):
    rack = GripperRack()
    statement = regrasp_among(rack=rack)
    UnderspecifiedParameters(statement=statement).variables
    assert sorted(map(id, objects_with_extracted_features)) == sorted(
        map(id, rack.grippers)
    )


# %% a field holding objects of a more specific class than it declares


def test_a_drawn_field_of_an_abstract_class_holds_the_learned_class_through_its_mapping():
    registry = registry_learned_from(GripPlanWriter().plans(count=20, seed=0))
    rack = GripperRack()
    plan = a(StepPlan)()
    step = variable_from(plan.steps)
    plan.where(
        for_all(
            step,
            implies(
                HasType(variable=step.grip, types_=PresetGrip),
                in_(step.grip.gripper, rack.grippers),
            ),
        )
    )
    grips = [plan.steps[0].grip for plan in drawn_plans(registry, plan)]
    assert all(type(grip) is PresetGrip for grip in grips)
    assert all(grip.gripper is rack.high_gripper for grip in grips)
    assert all(grip.preset is GripPreset.FIRM for grip in grips)


def test_the_objects_of_every_drawn_plan_have_their_features_computed_once(
    objects_with_extracted_features,
):
    registry = registry_learned_from(ParkPlanWriter().plans(count=20, seed=0))
    rack = GripperRack()
    backend = ProbabilisticBackend(model_registry=registry)
    objects_with_extracted_features.clear()
    np.random.seed(0)
    plans = list(parks_grippers_of(rack=rack).limit(n=5).evaluate(backend=backend))
    assert len(plans) == 5
    assert sorted(map(id, objects_with_extracted_features)) == sorted(
        map(id, rack.grippers)
    )


# %% an optional field asked for with ...


@pytest.fixture
def detour_registry() -> RelationalCircuitRegistry:
    return registry_learned_from(DetourPlanWriter().plans(count=20, seed=0))


def test_an_optional_field_asked_for_with_an_ellipsis_is_drawn(detour_registry):
    stopovers = [
        plan.steps[0].stopover
        for plan in drawn_plans(
            detour_registry, a(StepPlan)(steps=[a(TurnStep)(stopover=...)])
        )
    ]
    assert all(1.0 <= stopover.distance <= 2.0 for stopover in stopovers)


def test_an_optional_field_left_out_keeps_its_default(detour_registry):
    plans = drawn_plans(detour_registry, a(StepPlan)(steps=[a(TurnStep)()]))
    assert all(plan.steps[0].stopover is None for plan in plans)
