"""
The robots and free objects of a world.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pytest

from cramera_bridge import cameras as cameras_module
from cramera_bridge.cameras import CameraDevices, CameraMount, SeenDistances
from cramera_bridge.exceptions import UnknownArm, UnknownRobot
from cramera_bridge.geometry import POSE_PRECISION, NumericPose
from cramera_bridge.live.world_model import WorldModelView
from cramera_bridge.live.world_state import WorldStatePublisher
from cramera_bridge.robots import RobotParts, RobotRoster
from cramera_bridge.world_objects import WorldObjects
from cramera_protocol.bundle.scene import PartRole, PartSide
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.exceptions import ParsingError
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.robots.stretch import Stretch
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Handle,
    Milk,
)
from semantic_digital_twin.world_description.connections import (
    Connection6DoF,
    FixedConnection,
)
from semantic_digital_twin.world_description.geometry import Box, Mesh, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body

from .dataset.worlds import PACKAGED_CUP, RobotWorld

# %% robots


def test_a_robot_is_identified_by_its_annotation(robot_world):
    roster = RobotRoster(robot_world.world)
    identifier = RobotRoster.identifier(robot_world.robot)
    assert identifier == str(robot_world.robot.id)
    assert roster.named(identifier) is robot_world.robot


def test_an_unknown_robot_is_refused(robot_world):
    with pytest.raises(UnknownRobot):
        RobotRoster(robot_world.world).named("nobody")


def test_a_single_robot_model_is_named_after_its_class(robot_world):
    assert RobotRoster(robot_world.world).model_name(robot_world.robot) == "pr2"


def test_the_instance_lists_the_movable_joints(robot_world):
    instance = RobotRoster(robot_world.world).instance(robot_world.robot)
    assert instance.model == type(robot_world.robot).__name__
    assert "pr2/torso_lift_joint" in instance.joint_positions


def test_arms_and_end_effectors_come_from_the_annotations(robot_world):
    parts = RobotParts(robot_world.world, robot_world.robot)
    descriptions = parts.descriptions()
    arms = [part for part in descriptions if part.role is PartRole.ARM]
    grippers = [part for part in descriptions if part.role is PartRole.END_EFFECTOR]
    assert {arm.side for arm in arms} == {PartSide.LEFT, PartSide.RIGHT}
    assert {gripper.attached_to for gripper in grippers} == {arm.name for arm in arms}
    assert not set(arms[0].links) & set(grippers[0].links)


def test_an_arm_is_found_by_name(robot_world):
    parts = RobotParts(robot_world.world, robot_world.robot)
    left = robot_world.robot.get_left_arm_if_specified()
    assert parts.arm_named(str(left.name)) is left
    with pytest.raises(UnknownArm):
        parts.arm_named("tail")


# %% cameras


def test_a_robot_s_camera_names_the_lens_of_its_annotation(robot_world):
    [lens] = RobotParts(robot_world.world, robot_world.robot).camera_descriptions()
    camera = robot_world.robot.get_default_camera()
    # named after the robot, so that a second PR2 names its kinect apart
    assert lens.name == "pr2/PR2KinectV1"
    assert lens.default
    assert lens.horizontal_field_of_view == pytest.approx(
        float(camera.field_of_view.horizontal_angle)
    )
    assert lens.vertical_field_of_view == pytest.approx(
        float(camera.field_of_view.vertical_angle)
    )


def test_a_camera_shows_what_lies_just_ahead_of_its_housing_as_far_as_it_is_traced(
    robot_world,
):
    # the PR2's head mount reaches 1.1 cm ahead of its kinect
    [lens] = RobotParts(robot_world.world, robot_world.robot).camera_descriptions()
    assert (lens.near, lens.far) == (
        SeenDistances.least_nearest_drawn,
        SeenDistances.farthest_traced,
    )
    assert lens.near < SeenDistances.default_nearest_surface


def plate_ahead_of_the_camera(fixed: bool) -> RobotWorld:
    """
    :param fixed: Whether the plate is fixed to the camera, as its housing is, or moved
        by a joint, as a gripper is.
    :return: A PR2 with a plate 4 to 6 cm ahead of its kinect's lens.
    """
    robot_world = RobotWorld.build()
    world = robot_world.world
    camera = robot_world.robot.get_default_camera()
    plate = Body(
        name=PrefixedName(name="plate"),
        visual=ShapeCollection(shapes=[Box(scale=Scale(x=0.05, y=0.05, z=0.02))]),
    )
    ahead = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(z=0.05)
    with world.modify_world():
        if fixed:
            connection = FixedConnection(
                parent=camera.root, child=plate, parent_T_connection_expression=ahead
            )
        else:
            connection = Connection6DoF.create_with_dofs(
                parent=camera.root, child=plate, world=world
            )
        world.add_connection(connection=connection)
    if not fixed:
        connection.origin = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            z=0.05, reference_frame=camera.root
        )
    return robot_world


def test_a_housing_that_reaches_into_the_view_is_not_drawn():
    robot_world = plate_ahead_of_the_camera(fixed=True)
    camera = robot_world.robot.get_default_camera()
    near = SeenDistances(world=robot_world.world, camera=camera).nearest_drawn()
    assert near == pytest.approx(0.06 + SeenDistances.housing_margin, abs=1e-3)


def test_what_a_joint_holds_ahead_of_the_camera_stays_drawn():
    robot_world = plate_ahead_of_the_camera(fixed=False)
    camera = robot_world.robot.get_default_camera()
    near = SeenDistances(world=robot_world.world, camera=camera).nearest_drawn()
    assert near == SeenDistances.least_nearest_drawn


def test_the_lens_names_its_nearest_distance_as_precisely_as_a_pose():
    robot_world = RobotWorld.build()
    world = robot_world.world
    camera = robot_world.robot.get_default_camera()
    # a tilted plate, whose sampled surface ends at no round distance
    plate = Body(
        name=PrefixedName(name="tilted_plate"),
        visual=ShapeCollection(shapes=[Box(scale=Scale(x=0.05, y=0.05, z=0.02))]),
    )
    with world.modify_world():
        world.add_connection(
            connection=FixedConnection(
                parent=camera.root,
                child=plate,
                parent_T_connection_expression=(
                    HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        z=0.05, roll=0.5
                    )
                ),
            )
        )
    [lens] = RobotParts(world, robot_world.robot).camera_descriptions()
    assert lens.near > SeenDistances.least_nearest_drawn
    assert lens.near == round(lens.near, POSE_PRECISION)


def test_a_housing_that_reaches_past_the_nearest_surface_stops_the_view_there():
    robot_world = RobotWorld.build()
    world = robot_world.world
    camera = robot_world.robot.get_default_camera()
    # a rod from 5 to 25 cm ahead of the lens, past the nearest surface seen
    rod = Body(
        name=PrefixedName(name="rod"),
        visual=ShapeCollection(shapes=[Box(scale=Scale(x=0.02, y=0.02, z=0.2))]),
    )
    with world.modify_world():
        world.add_connection(
            connection=FixedConnection(
                parent=camera.root,
                child=rod,
                parent_T_connection_expression=(
                    HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(z=0.15)
                ),
            )
        )
    near = SeenDistances(world=world, camera=camera).nearest_drawn()
    assert near == SeenDistances.default_nearest_surface


def test_a_mesh_this_machine_cannot_find_is_left_out_of_the_housing_with_a_warning(
    caplog, monkeypatch
):
    # a body fixed ahead of the kinect whose ROS package is not installed here, as in a
    # model from another machine
    robot_world = RobotWorld.build()
    world = robot_world.world
    camera = robot_world.robot.get_default_camera()
    cup = Body(
        name=PrefixedName(name="packaged_cup"),
        visual=ShapeCollection(shapes=[Mesh(filename=PACKAGED_CUP)]),
    )
    with world.modify_world():
        world.add_connection(
            connection=FixedConnection(
                parent=camera.root,
                child=cup,
                parent_T_connection_expression=(
                    HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(z=0.05)
                ),
            )
        )
    # ROS sourced, launch's logging keeps the bridge's records from the root logger,
    # where caplog listens
    logger = logging.getLogger(cameras_module.__name__)
    monkeypatch.setattr(logger, "propagate", True)
    with caplog.at_level(logging.WARNING, logger=logger.name):
        [lens] = RobotParts(world, robot_world.robot).camera_descriptions()
    assert lens.near == SeenDistances.least_nearest_drawn
    assert f"{PACKAGED_CUP} is not found on this machine" in caplog.text


def test_a_camera_stands_where_its_optical_frame_is_in_the_world(robot_world):
    parts = RobotParts(robot_world.world, robot_world.robot)
    camera = robot_world.robot.get_default_camera()
    expected = NumericPose.of_entity(robot_world.world, camera.root).published()
    assert parts.camera_poses() == {"pr2/PR2KinectV1": expected}


@pytest.mark.parametrize("selected", [True, False])
def test_the_state_places_the_cameras_of_every_robot_selected_or_not(
    robot_world, selected
):
    state = WorldStatePublisher().refresh(
        WorldModelView.of_world(robot_world.world),
        robot_world.robot if selected else None,
        markers_version=0,
    )
    assert (
        state.camera_poses
        == RobotParts(robot_world.world, robot_world.robot).camera_poses()
    )


TWO_PR2_PREFIXES = ("pr2_a", "pr2_b")
"""
The name prefixes of the two PR2s of :func:`two_pr2s`.
"""


@pytest.fixture(scope="module")
def two_pr2s() -> World:
    """
    :return: A world holding two PR2s of one model, 3 m apart, named apart only by
        :data:`TWO_PR2_PREFIXES`.
    """
    worlds = [
        URDFParser.from_file(
            file_path=PR2.get_ros_file_path(), prefix=prefix
        ).create_world()
        for prefix in TWO_PR2_PREFIXES
    ]
    for world in worlds:
        PR2.from_world(world=world)
    world, other = worlds
    with world.modify_world():
        connection = Connection6DoF.create_with_dofs(
            parent=world.root, child=other.root, world=world
        )
        world.merge_world(other=other, root_connection=connection)
    connection.origin = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=3.0, reference_frame=world.root
    )
    return world


def test_the_cameras_of_two_robots_of_one_model_have_names_of_their_own(two_pr2s):
    names = [
        [lens.name for lens in RobotParts(two_pr2s, robot).camera_descriptions()]
        for robot in RobotRoster(two_pr2s).robots()
    ]
    assert names == [[f"{prefix}/PR2KinectV1"] for prefix in TWO_PR2_PREFIXES]


def test_the_state_places_the_camera_of_each_of_two_robots_of_one_model(two_pr2s):
    state = WorldStatePublisher().refresh(
        WorldModelView.of_world(two_pr2s), None, markers_version=0
    )
    expected = {}
    for robot in RobotRoster(two_pr2s).robots():
        camera = robot.get_default_camera()
        expected[f"{robot.root.name.prefix}/PR2KinectV1"] = NumericPose.of_entity(
            two_pr2s, camera.root
        ).published()
    assert state.camera_poses == expected


def test_the_images_of_one_realsense_are_one_device():
    # the Stretch's head: color, depth and both infrared images within 7 cm on one part
    head = Body(name=PrefixedName(name="head"))
    mounts = [
        CameraMount(rigid_part=head, world_P_optical_frame=position)
        for position in [
            (0.045, 0.0, 1.322),
            (0.045, 0.0, 1.307),
            (0.045, 0.0, 1.307),
            (0.045, 0.0, 1.257),
        ]
    ]
    devices = CameraDevices(world=World())
    assert devices.devices_of(mounts=mounts) == [[0, 1, 2, 3]]


def test_a_stereo_pair_is_one_device_and_a_camera_farther_or_on_a_joint_another():
    head, wrist = (
        Body(name=PrefixedName(name="head")),
        Body(name=PrefixedName(name="wrist")),
    )
    mounts = [
        CameraMount(rigid_part=rigid_part, world_P_optical_frame=position)
        for rigid_part, position in [
            (head, (0.04, 0.0, 0.815)),  # between the stereo cameras
            (head, (0.04, 0.07, 0.815)),  # left
            (head, (0.04, -0.07, 0.815)),  # right, 14 cm from the left
            (head, (-0.06, 0.022, 0.97)),  # the Xtion, 18 cm above
            (wrist, (0.04, 0.02, 0.815)),  # a hand camera held beside the head
        ]
    ]
    world = World()
    assert CameraDevices(world=world).devices_of(mounts=mounts) == [[0, 1, 2], [3], [4]]
    closer = CameraDevices(world=world, reach=CameraDevices.reach / 2)
    assert closer.devices_of(mounts=mounts) == [[index] for index in range(len(mounts))]


def test_a_camera_is_fixed_to_the_part_a_joint_moves(robot_world):
    camera = robot_world.robot.get_default_camera()
    devices = CameraDevices(world=robot_world.world)
    rigid_part = devices.rigid_part_of(entity=camera.root)
    assert not isinstance(rigid_part.parent_connection, FixedConnection)
    assert rigid_part is devices.rigid_part_of(entity=rigid_part)


@dataclass(kw_only=True, eq=False)
class StandInCamera:
    """
    A camera's optical frame and whether it is its robot's default camera, all
    :meth:`CameraDevices.one_per_device` reads of a camera.
    """

    root: Body
    """
    The camera's optical frame.
    """

    default_camera: bool = False
    """
    Whether it is the robot's default camera.
    """


def test_each_device_keeps_its_default_camera_and_the_cameras_keep_their_order(
    robot_world,
):
    world = robot_world.world

    def frame(name: str) -> Body:
        [body] = [
            entity
            for entity in world.kinematic_structure_entities
            if entity.name.name == name
        ]
        return body

    # the kinect's infrared and color images, 4 cm apart on the head, are one device;
    # the wide stereo camera 27 cm below them and the forearm camera are others
    infrared = StandInCamera(root=frame("head_mount_kinect_ir_optical_frame"))
    stereo = StandInCamera(root=frame("wide_stereo_optical_frame"))
    color = StandInCamera(
        root=frame("head_mount_kinect_rgb_optical_frame"), default_camera=True
    )
    forearm = StandInCamera(root=frame("l_forearm_cam_optical_frame"))
    kept = CameraDevices(world=world).one_per_device(
        cameras=[infrared, stereo, color, forearm]
    )
    assert kept == [stereo, color, forearm]


@pytest.mark.parametrize(
    "robot_class, kept",
    [
        # the stereo pair with the camera between them, the Xtion above, the hand camera
        (HSRB, ["HSRBHeadCenterCamera", "HSRBHeadRGBDCamera", "HSRBHandCamera"]),
        # the color, depth and infrared images of the RealSense in the head
        (Stretch, ["StretchCameraColor"]),
    ],
)
def test_a_robot_keeps_one_camera_of_each_device_its_description_mounts(
    robot_class, kept
):
    try:
        world = URDFParser.from_file(
            file_path=robot_class.get_ros_file_path()
        ).create_world()
    except ParsingError:
        pytest.skip(f"the description of {robot_class.__name__} is not installed")
    robot = robot_class.from_world(world=world)
    cameras = RobotParts(world, robot).cameras()
    assert [type(camera).__name__ for camera in cameras] == kept


def test_a_robot_with_one_camera_keeps_it(robot_world):
    camera = robot_world.robot.get_default_camera()
    assert RobotParts(robot_world.world, robot_world.robot).cameras() == [camera]


# %% objects


def test_free_bodies_are_objects_whatever_their_shapes(kitchen):
    objects = WorldObjects(kitchen.world).objects()
    assert objects == [kitchen.milk, kitchen.cup, kitchen.frame]


def test_a_tracked_object_stays_an_object_when_fixed(kitchen):
    world = kitchen.world
    with world.modify_world():
        world.remove_connection(connection=kitchen.milk_connection)
        world.add_connection(
            connection=type(kitchen.table.parent_connection)(
                parent=kitchen.table, child=kitchen.milk
            )
        )
    assert kitchen.milk not in WorldObjects(world).objects()
    assert kitchen.milk in WorldObjects(world).objects(tracked=[kitchen.milk.id])


def fix_to_table(kitchen) -> None:
    """
    Attach the milk to the table with a fixed connection, as a demo that places its
    objects on the furniture does.
    """
    world = kitchen.world
    with world.modify_world():
        world.remove_connection(connection=kitchen.milk_connection)
        world.add_connection(
            connection=type(kitchen.table.parent_connection)(
                parent=kitchen.table, child=kitchen.milk
            )
        )


def test_a_fixed_body_annotated_as_something_to_take_hold_of_is_an_object(kitchen):
    fix_to_table(kitchen)
    with kitchen.world.modify_world():
        kitchen.world.add_semantic_annotation(
            semantic_annotation=Milk(root=kitchen.milk)
        )
    assert kitchen.milk in WorldObjects(kitchen.world).objects()


def test_a_part_of_something_else_is_no_object_though_it_offers_grasps(kitchen):
    fix_to_table(kitchen)
    with kitchen.world.modify_world():
        kitchen.world.add_semantic_annotation(
            semantic_annotation=Handle(root=kitchen.milk)
        )
    assert kitchen.milk not in WorldObjects(kitchen.world).objects()


def test_the_robot_and_its_odometry_are_no_objects(robot_world):
    objects = WorldObjects(robot_world.world).objects()
    assert not {body.id for body in objects} & {
        body.id for body in robot_world.robot.bodies
    }
