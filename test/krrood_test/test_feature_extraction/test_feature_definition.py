"""
Feature definitions: derived associations whose fields a model learns of an object
besides its own fields, read in a query as if the object declared them.
"""

from __future__ import annotations

import pytest

from krrood.entity_query_language.core.mapped_variable import DerivedAssociationValue
from krrood.entity_query_language.factories import entity, variable
from krrood.parametrization.feature_extraction.exceptions import (
    InvalidExcludedFeatureError,
)
from krrood.parametrization.feature_extraction.feature_definition import (
    FeatureDefinition,
)

from ..dataset.feature_defined_grippers import (
    LabelledTool,
    LabelledToolFeatures,
    SerialNumberedGraspStep,
    SerialNumberedGripper,
    SerialNumberedGripperFeatures,
)

# %% fixtures


@pytest.fixture
def low_gripper() -> SerialNumberedGripper:
    """
    :return: A gripper mounted below a meter.
    """
    return SerialNumberedGripper(mount_height=0.5, serial_number=1)


@pytest.fixture
def high_gripper() -> SerialNumberedGripper:
    """
    :return: A gripper mounted above a meter.
    """
    return SerialNumberedGripper(mount_height=1.5, serial_number=2)


# %% the definition of a class


def test_the_definition_of_a_class_is_found_by_the_class():
    assert (
        FeatureDefinition.nearest_bound_class(domain_class=SerialNumberedGripper)
        is SerialNumberedGripperFeatures
    )


def test_a_definition_holds_the_object_and_reads_the_rest_from_it(low_gripper):
    features = SerialNumberedGripperFeatures.from_instance(instance=low_gripper)
    assert features.associated_object is low_gripper
    assert features.is_mounted_high is False
    assert features.mount_height == low_gripper.mount_height


# %% excluded and additional features


def test_the_excluded_features_are_named_by_their_fields():
    assert SerialNumberedGripperFeatures.excluded_field_names() == frozenset(
        {"serial_number"}
    )


def test_excluding_what_is_not_a_field_is_refused():
    with pytest.raises(InvalidExcludedFeatureError):
        LabelledToolFeatures.excluded_field_names()


def test_the_additional_features_are_the_fields_but_the_associated_object():
    assert [
        field_.name
        for field_ in SerialNumberedGripperFeatures.additional_feature_fields()
    ] == ["is_mounted_high"]


def test_an_additional_feature_is_named_as_if_the_object_declared_it():
    step = variable(SerialNumberedGraspStep, domain=[])
    (is_mounted_high,) = SerialNumberedGripperFeatures.symbolic_additional_features(
        symbolic_object=step.gripper
    )
    assert isinstance(is_mounted_high._child_, DerivedAssociationValue)
    assert is_mounted_high._name_ == step.gripper.is_mounted_high._name_


# %% queries


def test_a_query_selects_by_an_additional_feature(low_gripper, high_gripper):
    steps = [
        SerialNumberedGraspStep(gripper=low_gripper),
        SerialNumberedGraspStep(gripper=high_gripper),
    ]
    step = variable(SerialNumberedGraspStep, domain=steps)
    assert entity(step).where(step.gripper.is_mounted_high).tolist() == [steps[1]]


def test_a_plain_definition_has_no_additional_features():
    assert LabelledToolFeatures.additional_feature_fields() == ()
    tool = LabelledTool(label="hammer")
    assert LabelledToolFeatures.from_instance(instance=tool).associated_object is tool
