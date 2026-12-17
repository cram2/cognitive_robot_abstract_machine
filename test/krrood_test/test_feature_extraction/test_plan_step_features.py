"""
Learning the steps of plans whose parameters come from parameter mixins, that look for a
class of item, refer to grippers learned by their features alone, and hold a grip stored
through an alternative mapping; and choosing a gripper of the current world for a drawn
step.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from krrood.entity_query_language.factories import a, distribution_of
from krrood.parametrization.feature_extraction.collection_association import (
    CollectionAssociation,
)
from krrood.parametrization.feature_extraction.entity_features import EntityFeatures
from krrood.parametrization.feature_extraction.feature_extractor import (
    FeatureExtractor,
)
from krrood.parametrization.model_registries import RelationalCircuitRegistry
from krrood.parametrization.parameterizer import DomainObjectPoints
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
from krrood.random_events.product_algebra import Event, SimpleEvent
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
    DriveStep,
    GraspStep,
    GripPlanWriter,
    Gripper,
    GripperFeatures,
    Mounted,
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


# %% entities learned by their features


def test_an_entity_is_learned_by_its_features_alone(grasps):
    names = feature_names(grasps)
    assert "gripper.mount_height" in names
    assert "gripper.serial_number" not in names


def test_the_features_of_an_entity_class_are_found_by_the_class():
    assert EntityFeatures.class_for(domain_class=Gripper) is GripperFeatures


def test_a_mixin_whose_every_class_has_features_describes_entities():
    assert EntityFeatures.describes_every_object_of(entity_class=Mounted)


def test_the_features_of_an_entity_hold_the_entity_and_read_the_rest_from_it():
    gripper = GripperRack().low_gripper
    features = GripperFeatures.from_instance(instance=gripper)
    assert features.entity is gripper
    assert features.serial_number == gripper.serial_number


def test_entities_given_themselves_are_learned_by_their_features_alone():
    grippers = [GripperRack().low_gripper]
    assert feature_names(grippers) == {"mount_height"}


def test_an_entity_referred_to_twice_is_learned_at_both_references():
    plans = RegraspPlanWriter().plans(count=4, seed=0)
    names = feature_names([plan.steps[0] for plan in plans])
    assert {"releasing_gripper.mount_height", "taking_gripper.mount_height"} <= names


def test_a_part_template_of_an_entity_class_learns_no_relations():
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
    extractor.hold_enumeration_members(df=dataframe, column_names=names)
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


def test_a_column_of_classes_of_a_mapping_ranges_over_the_classes_its_hint_allows():
    searches = [Search(target=Cup()), Search(target=Bowl())]
    (feature,) = FeatureExtractor.from_instances(instances=searches).features
    assert feature._type_ == type[InspectedItem]


def test_a_class_stored_through_a_mapping_is_learned_by_the_fields_of_the_mapping():
    grips = [plan.steps[0].grip for plan in GripPlanWriter().plans(count=4, seed=0)]
    names = feature_names(grips)
    assert "preset" in names
    assert not any(name.startswith("targets") for name in names)


# %% choosing an entity of the current world


def test_a_generated_step_chooses_the_entity_whose_features_fit(grasp_registry):
    rack = GripperRack()
    np.random.seed(0)
    backend = ProbabilisticBackend(
        model_registry=grasp_registry, entity_candidates=rack
    )
    drawn = list(a(GraspStep)().limit(n=20).evaluate(backend=backend))
    assert len(drawn) == 20
    assert all(grasp.gripper is rack.high_gripper for grasp in drawn)


def test_entities_their_features_cannot_tell_apart_resolve_to_the_first(
    grasp_registry,
):
    rack = TwinGripperRack()
    np.random.seed(0)
    backend = ProbabilisticBackend(
        model_registry=grasp_registry, entity_candidates=rack
    )
    drawn = list(a(GraspStep)().limit(n=5).evaluate(backend=backend))
    assert all(grasp.gripper is rack.first_gripper for grasp in drawn)


def test_a_distribution_reads_a_stated_entity_by_its_learned_features(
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
    points = [
        {identifier: 1, mount_height: 0.5},
        {identifier: 2, mount_height: 1.5},
    ]
    domain_object_points = DomainObjectPoints(points=points, identifier=identifier)
    features = domain_object_points.events_over_features(
        modelled_variables=circuit.variables
    )
    [log_likelihoods] = circuit.marginal_log_likelihoods(event_groups=[features])
    event = domain_object_points.event_of_points_of_positive_density(
        features=features, log_likelihoods=log_likelihoods
    )
    assert event == Event.from_simple_sets(SimpleEvent.from_data(points[1]))


def test_a_candidate_whose_density_underflows_is_kept_in_the_truncation():
    mount_height = Continuous(name="mount_height")
    identifier = Symbolic(name="gripper", domain=Set.from_iterable(iterable=[1]))
    circuit = ProbabilisticCircuit()
    leaf(GaussianDistribution(variable=mount_height, location=0.0, scale=1.0), circuit)
    points = [{identifier: 1, mount_height: 40.0}]
    event = Event.from_simple_sets(SimpleEvent.from_data(points[0]))
    domain_object_points = DomainObjectPoints(points=points, identifier=identifier)
    features = domain_object_points.events_over_features(
        modelled_variables=circuit.variables
    )
    [log_likelihoods] = circuit.marginal_log_likelihoods(event_groups=[features])
    assert (
        domain_object_points.event_of_points_of_positive_density(
            features=features, log_likelihoods=log_likelihoods
        )
        == event
    )
