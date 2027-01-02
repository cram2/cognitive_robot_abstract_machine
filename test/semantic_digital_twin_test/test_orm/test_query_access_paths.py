"""
A query names an attribute by its access path on the domain object.

The same path has to reach that attribute in the database and name the variable a
probabilistic model learned for it, so one query can be answered by any of them.
"""

from __future__ import annotations

import random

import numpy as np
import pytest
from krrood.random_events.interval import open
from krrood.random_events.product_algebra import SimpleEvent

from krrood.parametrization.probabilistic_backend import ProbabilisticBackend
from krrood.entity_query_language.factories import (
    a,
    an,
    entity,
    variable,
)
from krrood.entity_query_language.factories import probability_of
from krrood.ormatic.data_access_objects.helper import to_data_access_object
from krrood.ormatic.eql_interface import eql_to_sql
from krrood.parametrization.feature_extraction.feature_extractor import FeatureExtractor
from krrood.parametrization.model_registries import DictRegistry
from krrood.parametrization.model_query_parameters import ConditionParameters
from krrood.probabilistic_models.learning.structure.jpt.jpt import JointProbabilityTree
from krrood_spatial_math.spatial_types import (
    AxisAngle,
    HomogeneousTransformationMatrix3Dimensional,
    Pose3Dimensional,
    RotationMatrix,
    Vector3Dimensional,
)
from krrood_spatial_math.spatial_types_2_dimensional import (
    Point2Dimensional,
    Pose2Dimensional,
)

# %% rotated instances of every spatial type that stores its rotation as an axis angle

axes = [
    Vector3Dimensional(0.0, 0.0, 1.0),
    Vector3Dimensional(0.0, 1.0, 0.0),
    Vector3Dimensional(1.0, 0.0, 0.0),
    Vector3Dimensional.unit_vector(x=1.0, y=1.0, z=1.0),
]
angles = np.linspace(0.2, 2.8, 12)


def rotations_about_varied_axes(rotation_from_axis_angle) -> list:
    return [
        rotation_from_axis_angle(axis=axes[index % len(axes)], angle=float(angle))
        for index, angle in enumerate(angles)
    ]


spatial_types = pytest.mark.parametrize(
    "spatial_type, rotation_from_axis_angle",
    [
        (
            RotationMatrix,
            lambda axis, angle: RotationMatrix.from_axis_angle(
                axis_angle=AxisAngle(axis, angle)
            ),
        ),
        (
            HomogeneousTransformationMatrix3Dimensional,
            HomogeneousTransformationMatrix3Dimensional.from_xyz_axis_angle,
        ),
        (Pose3Dimensional, Pose3Dimensional.from_xyz_axis_angle),
    ],
    ids=[
        "RotationMatrix",
        "HomogeneousTransformationMatrix3Dimensional",
        "Pose3Dimensional",
    ],
)

access_paths = pytest.mark.parametrize(
    "access_path, threshold",
    [
        (lambda rotation: rotation.axis_angle.angle, 1.5),
        (lambda rotation: rotation.axis_angle.axis.z, 0.5),
    ],
    ids=["axis_angle.angle", "axis_angle.axis.z"],
)


# %% the model learned from domain objects


@spatial_types
@access_paths
def test_a_query_on_a_domain_attribute_reads_the_variable_learned_for_it(
    spatial_type, rotation_from_axis_angle, access_path, threshold
):
    instances = rotations_about_varied_axes(rotation_from_axis_angle)
    columns = (
        FeatureExtractor.from_instances(instances=instances)
        .create_dataframe(instances=instances)
        .columns
    )

    rotation = variable(spatial_type, domain=instances)
    parameters = ConditionParameters(condition=access_path(rotation) < threshold)

    [queried_name] = parameters.variables
    assert queried_name in columns


@spatial_types
@access_paths
def test_probability_of_a_domain_attribute_is_answered_by_the_learned_model(
    spatial_type, rotation_from_axis_angle, access_path, threshold
):
    instances = rotations_about_varied_axes(rotation_from_axis_angle)
    model = JointProbabilityTree().fit(
        data=FeatureExtractor.from_instances(instances=instances).create_dataframe(
            instances=instances
        )
    )
    rotation = variable(spatial_type, domain=instances)
    condition = access_path(rotation) < threshold
    [queried_name] = ConditionParameters(condition=condition).variables
    [learned_variable] = [
        learned for learned in model.variables if learned.name == queried_name
    ]

    result = probability_of(condition).first(
        backend=ProbabilisticBackend(
            model_registry=DictRegistry(models={spatial_type: model})
        )
    )

    expected = model.probability(
        event=SimpleEvent.from_data(
            {learned_variable: open(-np.inf, threshold)}
        ).as_composite_set()
    )
    assert result == pytest.approx(expected)


# %% the database built from domain objects


@spatial_types
@access_paths
def test_the_database_selects_the_same_objects_as_the_domain_model(
    spatial_type,
    rotation_from_axis_angle,
    access_path,
    threshold,
    in_memory_session_maker,
):
    instances = rotations_about_varied_axes(rotation_from_axis_angle)
    session = in_memory_session_maker()
    session.add_all(
        [to_data_access_object(source_object=instance) for instance in instances]
    )
    session.commit()

    in_memory = variable(spatial_type, domain=instances)
    selected_in_memory = an(
        entity(in_memory).where(access_path(in_memory) < threshold)
    ).evaluate()
    stored = variable(spatial_type, domain=[])
    selected_in_database = eql_to_sql(
        an(entity(stored).where(access_path(stored) < threshold)), session
    ).evaluate()

    expected = sorted(float(access_path(selected)) for selected in selected_in_memory)
    actual = sorted(
        float(access_path(selected.from_data_access_object()))
        for selected in selected_in_database
    )
    assert expected
    assert actual == pytest.approx(expected)


# %% a query building an object through its constructor


@pytest.fixture
def scattered_poses_2d() -> list[Pose2Dimensional]:
    generator = random.Random(0)
    return [
        Pose2Dimensional(
            position=Point2Dimensional(
                x=generator.uniform(0.0, 1.0), y=generator.uniform(10.0, 11.0)
            ),
            yaw=generator.uniform(-1.0, 1.0),
        )
        for _ in range(30)
    ]


def test_a_pose_2d_built_by_a_query_takes_the_values_sampled_from_the_learned_model(
    scattered_poses_2d,
):
    """
    The constructor arguments of an underspecified query name the variables the model
    learned through the domain object's mapping.
    """
    model = JointProbabilityTree().fit(
        data=FeatureExtractor.from_instances(
            instances=scattered_poses_2d
        ).create_dataframe(instances=scattered_poses_2d)
    )
    np.random.seed(0)
    [expected_row] = model.sample(number_of_samples=1)
    expected = {
        learned.name: value for learned, value in zip(model.variables, expected_row)
    }

    np.random.seed(0)
    [sampled] = ProbabilisticBackend(
        model_registry=DictRegistry(models={Pose2Dimensional: model}),
        number_of_samples=1,
    ).evaluate(expression=a(Pose2Dimensional)(position=a(Point2Dimensional)))

    [actual] = (
        FeatureExtractor.from_instances(instances=[sampled])
        .create_dataframe(instances=[sampled])
        .to_dict(orient="records")
    )
    assert actual == pytest.approx(expected)
