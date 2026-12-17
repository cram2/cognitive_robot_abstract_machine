"""
Derived associations of the objects a conversion reaches are stored alongside them when
the conversion is asked to, and not otherwise.
"""

from __future__ import annotations

from sqlalchemy import select

from krrood.ormatic.data_access_objects.helper import to_dao
from krrood.parametrization.feature_extraction.entity_features import EntityFeatures

from ..dataset.plan_steps import GraspStep, Gripper, GripperFeatures

# %% helpers


def grasp_with_gripper() -> GraspStep:
    """
    :return: A grasp with a gripper, an entity with entity features.
    """
    return GraspStep(gripper=Gripper(mount_height=1.5, serial_number=7))


# %% storing alongside


def test_the_entity_features_of_a_reached_entity_are_stored_when_asked_for(
    session, database
):
    from ..dataset.ormatic_interface import GripperFeaturesDAO

    grasp = grasp_with_gripper()
    session.add(to_dao(source_object=grasp, stored_alongside=(EntityFeatures,)))
    session.commit()
    session.expunge_all()

    stored = session.scalars(select(GripperFeaturesDAO)).one().from_dao()

    assert isinstance(stored, GripperFeatures)
    assert stored.mount_height == grasp.gripper.mount_height
    assert stored.entity.serial_number == grasp.gripper.serial_number


def test_no_entity_features_are_stored_unless_asked_for(session, database):
    from ..dataset.ormatic_interface import GripperFeaturesDAO

    session.add(to_dao(source_object=grasp_with_gripper()))
    session.commit()

    assert session.scalars(select(GripperFeaturesDAO)).all() == []
