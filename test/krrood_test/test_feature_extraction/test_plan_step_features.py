"""
Learning the steps of plans whose parameters come from parameter mixins, that look for a
class of item, refer to grippers described by a feature definition, and hold a grip
stored through an alternative mapping; and choosing a gripper of the current world for a
drawn step.
"""

from __future__ import annotations

from dataclasses import fields

import numpy as np
import pandas as pd
import pytest

from krrood.entity_query_language.factories import (
    a,
    distribution_of,
    for_all,
    implies,
    in_,
    variable,
    variable_from,
)
from krrood.entity_query_language.predicate import HasType
from krrood.ormatic.exceptions import NoDAOFoundForTypeError
from krrood.entity_query_language.exceptions import NoSolutionFound
from krrood.parametrization.feature_extraction.collection_association import (
    CollectionAssociation,
)
from krrood.parametrization.feature_extraction.feature_definition import (
    FeatureDefinition,
)
from krrood.parametrization.feature_extraction.feature_extractor import (
    FeatureExtractor,
    ReachedObject,
)
from krrood.parametrization.feature_extraction.learned_fields import LearnedFields
from krrood.parametrization.model_registries import RelationalCircuitRegistry
from krrood.parametrization.pattern_variable_domains import (
    CountedEvent,
    DomainObjectPoints,
    FeatureDensities,
)
from krrood.parametrization.probabilistic_backend import ProbabilisticBackend
from krrood.probabilistic_models.distributions.gaussian import GaussianDistribution
from krrood.probabilistic_models.distributions.uniform import UniformDistribution
from krrood.probabilistic_models.probabilistic_circuit.relational.relational_probabilistic_circuit import (
    RelationalProbabilisticCircuit,
)
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    ProbabilisticCircuit,
    leaf,
)
from krrood.random_events.interval import closed
from krrood.random_events.product_algebra import Event
from krrood.random_events.set import Set
from krrood.random_events.variable import Continuous, Symbolic

from ..dataset.plan_step_grippers import GripperRack, TwinGripperRack
from ..dataset.plan_steps import (
    RecheckStep,
    Bowl,
    Cup,
    InspectedItem,
    InspectionRound,
    Search,
    TurnPlanWriter,
    TurnStep,
    DriveStep,
    GraspStep,
    GripPlanWriter,
    GripperUsePlanWriter,
    Gripper,
    GripperFeatures,
    Heading,
    InspectStep,
    ParkPlanWriter,
    ParkStep,
    PatrolPlanWriter,
    PatrolStep,
    RegraspPlanWriter,
    StepPlan,
    StepPlanWriter,
)

# %% fixtures


@pytest.fixture
def plans() -> list[StepPlan]:
    return StepPlanWriter().plans(count=30, seed=0)


@pytest.fixture
def grasps(plans) -> list[GraspStep]:
    return [
        step for plan in plans for step in plan.steps if isinstance(step, GraspStep)
    ]


@pytest.fixture
def grasp_registry(grasps) -> RelationalCircuitRegistry:
    return RelationalCircuitRegistry(
        relational_probabilistic_circuit=RelationalProbabilisticCircuit().fit(
            instances=grasps
        )
    )


def feature_names(instances: list) -> set[str]:
    """
    :return: The names of the features the extractor finds in the instances.
    """
    return {
        feature.get_clean_name_from_mapped_variable()
        for feature in FeatureExtractor.from_instances(instances=instances).features
    }


# %% the fields of parameter mixins and fields holding classes


def test_the_fields_parameter_mixins_add_are_features(plans):
    drives = [
        step for plan in plans for step in plan.steps if isinstance(step, DriveStep)
    ]
    assert {"drive_speed", "floor_goal.x", "floor_goal.y"} <= feature_names(drives)


def test_a_field_holding_a_class_is_a_feature(plans):
    inspections = [
        step for plan in plans for step in plan.steps if isinstance(step, InspectStep)
    ]
    assert "looked_for" in feature_names(inspections)


# %% what a feature definition adds and excludes


def test_the_definition_of_a_class_is_found_by_the_class():
    assert (
        FeatureDefinition.nearest_bound_class(domain_class=Gripper) is GripperFeatures
    )


def test_an_object_is_learned_by_its_fields_and_the_additional_features():
    assert feature_names([GripperRack().low_gripper]) == {
        "mount_height",
        *(field_.name for field_ in GripperFeatures.additional_feature_fields()),
    }


def test_a_definition_applies_to_an_object_a_field_holds(grasps):
    names = feature_names(grasps)
    assert {"gripper.mount_height", "gripper.is_mounted_high"} <= names
    assert "gripper.serial_number" not in names


def test_an_additional_feature_is_derived_from_the_object():
    rack = GripperRack()
    extractor = FeatureExtractor.from_instances(instances=rack.grippers)
    assert list(
        extractor.create_dataframe(instances=rack.grippers)["Gripper.is_mounted_high"]
    ) == [False, True]


def test_a_definition_holds_the_object_and_reads_the_rest_from_it():
    gripper = GripperRack().low_gripper
    features = GripperFeatures.from_instance(instance=gripper)
    assert features.associated_object is gripper
    assert features.serial_number == gripper.serial_number


def test_an_object_with_a_definition_is_learned_at_every_reference_to_it():
    plans = RegraspPlanWriter().plans(count=4, seed=0)
    names = feature_names([plan.steps[0] for plan in plans])
    assert {"releasing_gripper.mount_height", "taking_gripper.mount_height"} <= names


def test_an_object_that_leads_back_to_itself_is_visited_once():
    gripper = GripperRack().low_gripper
    root = ReachedObject(instance=gripper, symbolic=variable(Gripper))
    assert root.enter(starts_own_visit=True)
    same_object_below = root.object_below(instance=gripper, field_name="mount_height")
    assert not same_object_below.enter(starts_own_visit=True)


def test_an_object_is_generated_without_its_additional_features(grasps):
    circuit = RelationalProbabilisticCircuit().fit(
        instances=[grasp.gripper for grasp in grasps]
    )
    backend = ProbabilisticBackend(
        model_registry=RelationalCircuitRegistry(
            relational_probabilistic_circuit=circuit
        )
    )
    np.random.seed(0)
    drawn = list(
        a(Gripper)(mount_height=..., serial_number=3, fingers=[])
        .limit(n=5)
        .evaluate(backend=backend)
    )
    assert len(drawn) == 5
    assert {gripper.serial_number for gripper in drawn} == {3}


def test_a_part_template_learns_no_excluded_relations():
    circuit = RelationalProbabilisticCircuit().fit(
        instances=ParkPlanWriter().plans(count=10, seed=0)
    )
    gripper_template = (
        circuit.collection_distribution_templates["steps"]
        .template_of_part_class(part_class=ParkStep)
        .collection_distribution_templates["parked_grippers"]
        .template_of_part_class(part_class=Gripper)
    )
    assert gripper_template.collection_distribution_templates == {}


# %% a single field whose object holds a relation


def test_a_single_field_whose_object_holds_parts_is_a_relation_of_one_part():
    patrols = [plan.steps[0] for plan in PatrolPlanWriter().plans(count=4, seed=0)]
    relations = CollectionAssociation.relations_holding_parts(
        owner_class=PatrolStep, instances=patrols
    )
    assert [
        (relation.wrapped_field.name, relation.holds_one_part) for relation in relations
    ] == [("inspection_round", True)]


def test_the_part_of_a_relation_of_one_part_is_learned_by_its_template():
    patrols = [plan.steps[0] for plan in PatrolPlanWriter().plans(count=4, seed=0)]
    circuit = RelationalProbabilisticCircuit().fit(instances=patrols)
    assert set(circuit.collection_distribution_templates) == {"inspection_round"}
    assert {
        feature.get_clean_name_from_mapped_variable()
        for feature in circuit.feature_extractor.features
    } == {"pace"}


def test_a_relation_of_one_part_stated_as_none_states_no_part():
    patrols = [plan.steps[0] for plan in PatrolPlanWriter().plans(count=4, seed=0)]
    (relation,) = CollectionAssociation.relations_holding_parts(
        owner_class=PatrolStep, instances=patrols
    )
    assert relation.stated_parts_in(query=a(PatrolStep)(inspection_round=None)) == []


def test_a_relation_of_one_part_states_its_part_as_a_list_of_it():
    patrols = [plan.steps[0] for plan in PatrolPlanWriter().plans(count=4, seed=0)]
    (relation,) = CollectionAssociation.relations_holding_parts(
        owner_class=PatrolStep, instances=patrols
    )
    inspection_round = a(InspectionRound)()
    assert relation.stated_parts_in(
        query=a(PatrolStep)(inspection_round=inspection_round)
    ) == [inspection_round]


# %% enumeration features


def test_a_missing_value_of_an_enumeration_feature_stays_missing():
    turns = [plan.steps[0] for plan in TurnPlanWriter().plans(count=4, seed=0)]
    extractor = FeatureExtractor.from_instances(instances=turns)
    names = [
        feature.get_clean_name_from_mapped_variable() for feature in extractor.features
    ]
    speed_column = names.index("speed")
    rows = [extractor.apply_mapping(instance=turn) for turn in turns[:2]]
    rows[1][speed_column] = None
    dataframe = pd.DataFrame(columns=names, data=rows)
    extractor.hold_enumeration_members(dataframe=dataframe, column_names=names)
    assert dataframe["speed"][0] is turns[0].speed
    assert pd.isna(dataframe["speed"][1])


# %% classes stored through an alternative mapping


def test_an_optional_field_holding_a_class_ranges_over_the_classes_it_allows():
    rechecks = [RecheckStep(looked_for=Cup), RecheckStep(looked_for=Bowl)]
    (feature,) = FeatureExtractor.from_instances(instances=rechecks).features
    assert feature._type_ == type[InspectedItem]


def test_a_generated_optional_field_holding_a_class_holds_a_learned_class():
    rechecks = [RecheckStep(looked_for=Cup), RecheckStep(looked_for=Bowl)] * 5
    registry = RelationalCircuitRegistry(
        relational_probabilistic_circuit=RelationalProbabilisticCircuit().fit(
            instances=rechecks
        )
    )
    np.random.seed(0)
    backend = ProbabilisticBackend(model_registry=registry)
    drawn = list(a(RecheckStep)(looked_for=...).limit(n=10).evaluate(backend=backend))
    assert {recheck.looked_for for recheck in drawn} <= {Cup, Bowl}
    assert len(drawn) == 10


def test_an_unstated_field_holding_a_class_is_generated():
    inspections = [InspectStep(looked_for=Cup), InspectStep(looked_for=Bowl)] * 5
    registry = RelationalCircuitRegistry(
        relational_probabilistic_circuit=RelationalProbabilisticCircuit().fit(
            instances=inspections
        )
    )
    np.random.seed(0)
    backend = ProbabilisticBackend(model_registry=registry)
    drawn = list(a(InspectStep)().limit(n=10).evaluate(backend=backend))
    assert len(drawn) == 10
    assert all(inspection.looked_for in (Cup, Bowl) for inspection in drawn)


def test_a_column_of_classes_of_a_mapping_ranges_over_the_classes_its_hint_allows():
    searches = [Search(target=Cup()), Search(target=Bowl())]
    (feature,) = FeatureExtractor.from_instances(instances=searches).features
    assert feature._type_ == type[InspectedItem]


def test_a_class_stored_through_a_mapping_is_learned_by_the_fields_of_the_mapping():
    grips = [plan.steps[0].grip for plan in GripPlanWriter().plans(count=4, seed=0)]
    names = feature_names(grips)
    assert "preset" in names
    assert not any(name.startswith("targets") for name in names)


def test_an_unstated_field_of_a_class_stored_through_a_mapping_is_drawn_through_it():
    turns = [plan.steps[0] for plan in TurnPlanWriter().plans(count=20, seed=0)]
    registry = RelationalCircuitRegistry(
        relational_probabilistic_circuit=RelationalProbabilisticCircuit().fit(
            instances=turns
        )
    )
    np.random.seed(0)
    backend = ProbabilisticBackend(model_registry=registry)
    drawn = list(a(TurnStep)().limit(n=5).evaluate(backend=backend))
    assert len(drawn) == 5
    assert all(isinstance(turn.heading, Heading) for turn in drawn)
    assert all(2.0 <= turn.heading.components[0] <= 3.0 for turn in drawn)
    assert all(-1.0 <= turn.heading.components[1] <= -0.5 for turn in drawn)


# %% choosing an object of the current world


def test_a_generated_step_chooses_an_object_of_the_domain(grasp_registry):
    rack = GripperRack()
    np.random.seed(0)
    backend = ProbabilisticBackend(model_registry=grasp_registry)
    grasp_with_a_gripper_of_the_rack = a(GraspStep)(
        gripper=a(Gripper).from_(domain=rack.grippers)
    )
    drawn = list(grasp_with_a_gripper_of_the_rack.limit(n=20).evaluate(backend=backend))
    assert len(drawn) == 20
    assert all(
        any(grasp.gripper is gripper for gripper in rack.grippers) for grasp in drawn
    )


def test_a_step_of_a_plan_chooses_the_object_whose_features_fit(plans):
    rack = GripperRack()
    backend = ProbabilisticBackend(
        model_registry=RelationalCircuitRegistry(
            relational_probabilistic_circuit=RelationalProbabilisticCircuit().fit(
                instances=plans
            )
        )
    )
    np.random.seed(0)
    plan = a(StepPlan)(steps=[a(GraspStep)(), a(DriveStep)()])
    step = variable_from(plan.steps)
    plan.where(
        for_all(
            step,
            implies(
                HasType(variable=step, types_=GraspStep),
                in_(step.gripper, rack.grippers),
            ),
        )
    )
    drawn = list(plan.limit(n=5).evaluate(backend=backend))
    assert len(drawn) == 5
    assert all(plan.steps[0].gripper is rack.high_gripper for plan in drawn)


def test_an_implied_domain_that_a_stated_value_violates_leaves_no_solution(
    grasp_registry,
):
    rack = GripperRack()
    grasp = a(GraspStep)(gripper=rack.low_gripper)
    grasp.where(
        implies(
            HasType(variable=grasp, types_=GraspStep),
            in_(grasp.gripper, [rack.high_gripper]),
        )
    )
    with pytest.raises(NoSolutionFound):
        list(
            grasp.limit(n=1).evaluate(
                backend=ProbabilisticBackend(model_registry=grasp_registry)
            )
        )


def test_objects_their_features_cannot_tell_apart_are_drawn_equally_often(
    grasp_registry,
):
    rack = TwinGripperRack()
    np.random.seed(0)
    backend = ProbabilisticBackend(model_registry=grasp_registry)
    grasp_with_a_gripper_of_the_rack = a(GraspStep)(
        gripper=a(Gripper).from_(domain=rack.grippers)
    )
    drawn = list(
        grasp_with_a_gripper_of_the_rack.limit(n=400).evaluate(backend=backend)
    )
    share = np.mean([grasp.gripper is rack.first_gripper for grasp in drawn])
    assert share == pytest.approx(0.5, abs=0.1)


def test_every_object_counts_even_if_no_feature_tells_it_from_another():
    low, high, twin = (
        Gripper(mount_height=mount_height, serial_number=serial_number)
        for serial_number, mount_height in enumerate([0.5, 1.5, 1.5])
    )
    registry = RelationalCircuitRegistry(
        relational_probabilistic_circuit=RelationalProbabilisticCircuit().fit(
            instances=[
                step
                for plan in GripperUsePlanWriter().plans(repetitions=10)
                for step in plan.steps
                if isinstance(step, GraspStep)
            ]
        )
    )
    np.random.seed(0)
    drawn = list(
        a(GraspStep)(gripper=variable(Gripper, [low, high, twin]))
        .limit(n=1000)
        .evaluate(backend=ProbabilisticBackend(model_registry=registry))
    )
    shares = [
        np.mean([grasp.gripper is gripper for grasp in drawn])
        for gripper in (low, high, twin)
    ]
    assert shares == pytest.approx([1 / 7, 3 / 7, 3 / 7], abs=0.05)


def test_a_distribution_reads_a_stated_object_by_its_learned_features(
    grasp_registry,
):
    rack = GripperRack()
    backend = ProbabilisticBackend(model_registry=grasp_registry)
    distribution = distribution_of(a(GraspStep)(gripper=rack.high_gripper)).first(
        backend=backend
    )
    assert {variable.name for variable in distribution.variables} == {
        variable.name
        for variable in grasp_registry.relational_probabilistic_circuit.class_probabilistic_circuit.variables
    }


# %% candidates the model gives no density


def test_a_candidate_the_model_gives_no_density_is_left_out_of_the_truncation():
    mount_height = Continuous(name="mount_height")
    identifier = Symbolic(name="gripper", domain=Set.from_iterable(iterable=[1, 2]))
    circuit = ProbabilisticCircuit()
    leaf(
        UniformDistribution(
            variable=mount_height, interval=closed(1.4, 1.6).simple_sets[0]
        ),
        circuit,
    )
    domain_object_points = DomainObjectPoints(
        identifier=identifier,
        feature_values_by_object_hash={1: {mount_height: 0.5}, 2: {mount_height: 1.5}},
    )
    features = domain_object_points.features_to_score(
        modelled_variables=circuit.variables
    )
    [log_likelihoods] = circuit.marginal_log_likelihoods(event_groups=[features])
    events = domain_object_points.truncation_events(
        densities=FeatureDensities(features=features, log_likelihoods=log_likelihoods)
    )
    assert events == [
        CountedEvent(
            event=Event.from_simple_sets(
                domain_object_points.point_event(object_hash=2)
            )
        )
    ]


def test_a_candidate_whose_density_underflows_is_kept_in_the_truncation():
    mount_height = Continuous(name="mount_height")
    identifier = Symbolic(name="gripper", domain=Set.from_iterable(iterable=[1]))
    circuit = ProbabilisticCircuit()
    leaf(GaussianDistribution(variable=mount_height, location=0.0, scale=1.0), circuit)
    domain_object_points = DomainObjectPoints(
        identifier=identifier, feature_values_by_object_hash={1: {mount_height: 40.0}}
    )
    features = domain_object_points.features_to_score(
        modelled_variables=circuit.variables
    )
    [log_likelihoods] = circuit.marginal_log_likelihoods(event_groups=[features])
    assert domain_object_points.truncation_events(
        densities=FeatureDensities(features=features, log_likelihoods=log_likelihoods)
    ) == [CountedEvent(event=domain_object_points.event)]


# %% the learned fields of a class


def learned_field_names(
    domain_class: type, field_names_learned_elsewhere: frozenset[str] = frozenset()
) -> set[str]:
    """
    :return: The names of the fields of the class that are learned.
    """
    learned = LearnedFields.from_domain_class(
        domain_class=domain_class,
        field_names_learned_elsewhere=field_names_learned_elsewhere,
    )
    return {column.name for column in learned.columns} | {
        relationship.key
        for relationship in (
            *learned.single_relationships,
            *learned.collection_relationships,
        )
    }


def test_the_learned_fields_of_a_class_leave_out_those_its_definition_excludes():
    stored = {field_.name for field_ in fields(Gripper)}
    assert (
        learned_field_names(Gripper) == stored - GripperFeatures.excluded_field_names()
    )


def test_fields_learned_elsewhere_are_not_learned_fields():
    assert "gripper" in learned_field_names(GraspStep)
    assert "gripper" not in learned_field_names(
        GraspStep, field_names_learned_elsewhere=frozenset({"gripper"})
    )


def test_a_class_without_a_table_has_no_learned_fields():
    with pytest.raises(NoDAOFoundForTypeError):
        LearnedFields.from_domain_class(domain_class=GripperRack)
