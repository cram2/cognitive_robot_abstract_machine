"""
The feature definitions of the objects a conversion reaches are stored alongside them
when the conversion is asked to, and not otherwise.
"""

from __future__ import annotations

from sqlalchemy import select

from krrood.ormatic.data_access_objects.helper import to_data_access_object
from krrood.parametrization.feature_extraction.feature_definition import (
    FeatureDefinition,
)

from ..dataset.plan_steps import GraspStep, Gripper, GripperFeatures

# %% helpers


def grasp_with_gripper() -> GraspStep:
    """
    :return: A grasp with a gripper, whose class has a feature definition.
    """
    return GraspStep(gripper=Gripper(mount_height=1.5, serial_number=7))


# %% storing alongside


def test_the_features_of_a_reached_object_are_stored_when_asked_for(session, database):
    from ..dataset.ormatic_interface import GripperFeaturesDAO

    grasp = grasp_with_gripper()
    session.add(
        to_data_access_object(
            source_object=grasp, stored_alongside=(FeatureDefinition,)
        )
    )
    session.commit()
    session.expunge_all()

    stored = session.scalars(select(GripperFeaturesDAO)).one().from_data_access_object()

    assert isinstance(stored, GripperFeatures)
    assert (
        stored.is_mounted_high
        == GripperFeatures.from_instance(instance=grasp.gripper).is_mounted_high
    )
    assert stored.associated_object.serial_number == grasp.gripper.serial_number


def test_no_features_are_stored_unless_asked_for(session, database):
    from ..dataset.ormatic_interface import GripperFeaturesDAO

    session.add(to_data_access_object(source_object=grasp_with_gripper()))
    session.commit()

    assert session.scalars(select(GripperFeaturesDAO)).all() == []
