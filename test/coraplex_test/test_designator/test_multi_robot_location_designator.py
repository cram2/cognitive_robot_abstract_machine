from copy import deepcopy

import numpy as np
import pytest
import rclpy
from typing_extensions import Generator, List, Tuple


from coraplex.locations.locations import ReachabilityLocation, VisibilityLocation
from krrood_spatial_math.spatial_types import Pose3Dimensional
from cramph.composites import Parallel, Sequence, TryAll, TryInOrder
from cramph.threaded_nodes import FunctionCall
from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction, MoveTorsoAction
from semantic_digital_twin.datastructures.definitions import TorsoState
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from ..conftest import right_or_only_arm
from ..world_snapshot import WorldSnapshot

try:
    from semantic_digital_twin.robots.garmi import Garmi
except ImportError:
    Garmi = None
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.robots.stretch import Stretch
from semantic_digital_twin.robots.tiago import Tiago
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.world import World

from ...conftest import SAMPLING_SEED
from ...plan_running import context_of, robot_extensions, run_plan
from cramph.context import ContextExtension


@pytest.fixture(
    scope="module",
    params=["hsrb", "stretch", "tiago", "pr2", "garmi"],
)
def setup_multi_robot_simple_apartment(
    request,
    _hsr_world_setup,
    _stretch_world_setup,
    _tiago_world_setup,
    _pr2_world_setup,
    _simple_apartment_setup,
):
    apartment_copy = deepcopy(_simple_apartment_setup)

    if request.param == "hsrb":
        hsr_copy = deepcopy(_hsr_world_setup)
        apartment_copy.merge_world(other=hsr_copy)
        view = apartment_copy.get_semantic_annotations_by_type(
            semantic_annotation_type=HSRB
        )
        view = view[0] if view else HSRB.from_world(world=apartment_copy)
        view.root.parent_connection.origin = (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=1.5, y=2, z=0)
        )
        return apartment_copy, view
    elif request.param == "stretch":
        stretch_copy = deepcopy(_stretch_world_setup)
        apartment_copy.merge_world(
            other=stretch_copy,
        )
        view = apartment_copy.get_semantic_annotations_by_type(
            semantic_annotation_type=Stretch
        )
        view = view[0] if view else Stretch.from_world(world=apartment_copy)
        view.root.parent_connection.origin = (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=1.5, y=2, z=0)
        )
        return apartment_copy, view

    elif request.param == "tiago":
        tiago_copy = deepcopy(_tiago_world_setup)
        apartment_copy.merge_world(
            other=tiago_copy,
        )
        view = apartment_copy.get_semantic_annotations_by_type(
            semantic_annotation_type=Tiago
        )
        view = view[0] if view else Tiago.from_world(world=apartment_copy)
        view.root.parent_connection.origin = (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=1.5, y=2, z=0)
        )
        return apartment_copy, view

    elif request.param == "pr2":
        pr2_copy = deepcopy(_pr2_world_setup)
        apartment_copy.merge_world(
            other=pr2_copy,
        )
        view = apartment_copy.get_semantic_annotations_by_type(
            semantic_annotation_type=PR2
        )
        view = view[0] if view else PR2.from_world(world=apartment_copy)
        view.root.parent_connection.origin = (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=1.5, y=2, z=0)
        )
        return apartment_copy, view

    elif request.param == "garmi":
        garmi_copy = deepcopy(request.getfixturevalue("_garmi_world_setup"))
        apartment_copy.merge_world(
            other=garmi_copy,
        )
        view = apartment_copy.get_semantic_annotations_by_type(
            semantic_annotation_type=Garmi
        )[0]
        view.root.parent_connection.origin = (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=1.5, y=2, z=0)
        )
        return apartment_copy, view


@pytest.fixture
def multiple_robot_simple_apartment_context(
    setup_multi_robot_simple_apartment,
) -> Generator[tuple[World, AbstractRobot, list[ContextExtension]]]:
    """
    The shared simple apartment world with one robot, the robot and the context
    extensions of its plans, returned to its initial model and state after the test.
    """
    world, view = setup_multi_robot_simple_apartment
    snapshot = WorldSnapshot.capture(world=world)
    yield world, view, robot_extensions(view)
    snapshot.restore()


def _floor_distance(pose: Pose3Dimensional, body) -> float:
    """
    :return: How far `pose` stands from `body` along the floor.
    """
    offset = body.global_pose.position.to_np()[:2] - pose.position.to_np()[:2]
    return float(np.linalg.norm(offset))


def _assert_faces(pose: Pose3Dimensional, body) -> None:
    """
    Assert that a robot standing at `pose` has `body` straight ahead.
    """
    offset = body.global_pose.position.to_np()[:2] - pose.position.to_np()[:2]
    heading = pose.rotation_matrix.to_np()[:2, 0]
    np.testing.assert_allclose(heading, offset / np.linalg.norm(offset), atol=0.05)


def test_new_reachability_location_body(
    multiple_robot_simple_apartment_context, rclpy_node
):
    world, robot, extensions = multiple_robot_simple_apartment_context

    plan = Sequence(
        nodes=[
            ParkArmsAction(arms=robot.all_arms),
            MoveTorsoAction(torso_state=TorsoState.HIGH),
        ]
    )
    run_plan(plan, extensions)
    world.notify_state_change()

    arm = right_or_only_arm(robot)
    milk = world.get_body_by_name(name="milk.stl")
    location = ReachabilityLocation(
        target_pose=Pose3Dimensional(reference_frame=milk),
        arm=arm,
        context=context_of(extensions),
    )

    pose = next(iter(location))

    assert pose.reference_frame is world.root
    assert _floor_distance(pose, milk) <= float(arm.approximate_length())
    _assert_faces(pose, milk)


def test_visibility_location_pose(multiple_robot_simple_apartment_context):
    world, robot, extensions = multiple_robot_simple_apartment_context

    plan = Sequence(
        nodes=[
            ParkArmsAction(arms=robot.all_arms),
            MoveTorsoAction(torso_state=TorsoState.HIGH),
        ]
    )
    run_plan(plan, extensions)
    world.notify_state_change()

    location = VisibilityLocation(
        target_pose=world.get_body_by_name(name="milk.stl").global_pose,
        context=context_of(extensions),
    )

    pose = next(iter(location))

    assert pose.reference_frame is world.root
    _assert_faces(pose, world.get_body_by_name(name="milk.stl"))


def test_visibility_location_body(multiple_robot_simple_apartment_context):
    world, robot, extensions = multiple_robot_simple_apartment_context

    plan = Sequence(
        nodes=[
            ParkArmsAction(arms=robot.all_arms),
            MoveTorsoAction(torso_state=TorsoState.HIGH),
        ]
    )
    run_plan(plan, extensions)
    world.notify_state_change()

    location = VisibilityLocation(
        target_pose=Pose3Dimensional(
            reference_frame=world.get_body_by_name(name="milk.stl")
        ),
        context=context_of(extensions),
    )

    pose = next(iter(location))

    assert pose.reference_frame is world.root
    _assert_faces(pose, world.get_body_by_name(name="milk.stl"))
