"""
Poses are equal by the place and frame they stand for, as they are hashed.
"""

from __future__ import annotations

import krrood.symbolic_math.symbolic_math as sm
from krrood_spatial_math.spatial_types import Pose3Dimensional

from .dataset.frames import NamedFrame

# %% constant poses


def test_poses_at_the_same_place_in_the_same_frame_are_equal() -> None:
    frame = NamedFrame(name="frame")
    pose = Pose3Dimensional.from_xyz_rpy(x=1.0, yaw=0.5, reference_frame=frame)
    same_pose = Pose3Dimensional.from_xyz_rpy(x=1.0, yaw=0.5, reference_frame=frame)

    assert pose == same_pose
    assert hash(pose) == hash(same_pose)


def test_poses_at_different_places_are_not_equal() -> None:
    pose = Pose3Dimensional.from_xyz_rpy(x=1.0, yaw=0.5)

    assert pose != Pose3Dimensional.from_xyz_rpy(x=2.0, yaw=0.5)
    assert pose != Pose3Dimensional.from_xyz_rpy(x=1.0, yaw=0.6)


def test_poses_in_different_frames_are_not_equal() -> None:
    assert Pose3Dimensional.from_xyz_rpy(
        x=1.0, reference_frame=NamedFrame(name="frame")
    ) != Pose3Dimensional.from_xyz_rpy(
        x=1.0, reference_frame=NamedFrame(name="other_frame")
    )


def test_a_pose_is_not_equal_to_the_transformation_with_the_same_entries() -> None:
    pose = Pose3Dimensional.from_xyz_rpy(x=1.0)

    assert pose != pose.to_coordinate_change()


# %% symbolic poses


def test_a_symbolic_pose_is_equal_only_to_itself() -> None:
    """
    Whether it equals another pose depends on the values its variables take.
    """
    variable = sm.FloatVariable(name="x")
    pose = Pose3Dimensional.from_xyz_rpy(x=variable)

    assert pose == pose
    assert pose != Pose3Dimensional.from_xyz_rpy(x=variable)
    assert pose != Pose3Dimensional.from_xyz_rpy(x=1.0)
