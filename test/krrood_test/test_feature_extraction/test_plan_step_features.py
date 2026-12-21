"""
Learning the steps of plans whose parameters come from parameter mixins, that look for a
class of item, refer to grippers described by a feature definition, and hold a grip
stored through an alternative mapping.
"""

from __future__ import annotations

from dataclasses import fields

import numpy as np
import pandas as pd
import pytest

from krrood.entity_query_language.factories import (
    a,
    variable,
)
from krrood.ormatic.exceptions import NoDAOFoundForTypeError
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
from krrood.parametrization.probabilistic_backend import ProbabilisticBackend
from krrood.probabilistic_models.probabilistic_circuit.relational.relational_probabilistic_circuit import (
    RelationalProbabilisticCircuit,
)

from ..dataset.plan_step_grippers import GripperRack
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


def test_a_column_of_classes_of_a_mapping_ranges_over_the_classes_its_hint_allows():
    searches = [Search(target=Cup()), Search(target=Bowl())]
    (feature,) = FeatureExtractor.from_instances(instances=searches).features
    assert feature._type_ == type[InspectedItem]


def test_a_class_stored_through_a_mapping_is_learned_by_the_fields_of_the_mapping():
    grips = [plan.steps[0].grip for plan in GripPlanWriter().plans(count=4, seed=0)]
    names = feature_names(grips)
    assert "preset" in names
    assert not any(name.startswith("targets") for name in names)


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
