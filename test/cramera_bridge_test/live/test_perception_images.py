"""
The images of what a perception step saw: the camera view rendered from the world model,
and how a step's images reach the live plan, its route and a recording.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field

import numpy as np
import pytest
from typing_extensions import Dict, List, Optional, Sequence

from cramera_bridge.exceptions import UnknownPerceptionImage
from cramera_bridge.live.bundles import LiveBundleWriter, PlanTrees
from cramera_bridge.live.perception_images import (
    CAMERA_RESOLUTION,
    FARTHEST_SURFACE,
    PERCEIVED_OUTLINE,
    PerceptionCamera,
    PerceptionImages,
    RawImage,
    SeenImage,
    WorldModelCamera,
    bundle_file,
)
from cramera_bridge.performing import TaskContext
from cramera_protocol.bundle.scene import PerceptionImageSource
from cramph.data_types import LifeCycleValue
from semantic_digital_twin.datastructures.camera_model import (
    CameraRange,
    FieldOfViewCameraModel,
)
from semantic_digital_twin.datastructures.field_of_view import FieldOfView
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.exceptions import MissingDefaultCameraError
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.robots.robot_parts import Camera
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.geometry import Box, Color, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

from ..dataset.live_worlds import SmallPlan
from ..dataset.worlds import RobotWorld
from .test_perception import SeenQuery, detecting

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
"""
The first bytes of every PNG file.
"""


@dataclass
class CameraRobot:
    """
    Stands in for a robot with a default camera, or without one.
    """

    camera: Optional[Camera]
    """
    The robot's default camera, None for a robot without one.
    """

    name = "CameraRobot"
    """
    The robot's name, as the error of a missing camera names the robot.
    """

    def get_default_camera(self) -> Camera:
        """
        :return: The default camera.
        :raises MissingDefaultCameraError: When the robot has none.
        """
        if self.camera is None:
            raise MissingDefaultCameraError(robot=type(self))
        return self.camera


@dataclass
class BoxWorld:
    """
    A world of one red box ahead of the root, above and to the left of its x axis, seen
    by a camera at the root.
    """

    world: World
    """
    The world.
    """

    box: Body
    """
    The box.
    """

    camera: Camera
    """
    The camera, rooted at its optical frame as a robot's camera is.
    """

    @classmethod
    def build(cls, heading: float = 0.0) -> BoxWorld:
        """
        :param heading: The angle about the world's z axis the camera looks along, 0
            for along the world's x axis.
        :return: A new world.
        """
        world = World()
        root = Body(name=PrefixedName(name="map"))
        shapes = ShapeCollection(
            shapes=[
                Box(
                    scale=Scale(x=0.2, y=0.4, z=0.4),
                    color=Color.from_red_green_blue(red=0.8, green=0.1, blue=0.1),
                )
            ]
        )
        box = Body(name=PrefixedName(name="box"), visual=shapes, collision=shapes)
        optical = Body(name=PrefixedName(name="camera_optical_frame"))
        with world.modify_world():
            world.add_kinematic_structure_entity(kinematic_structure_entity=root)
            world.add_connection(
                connection=FixedConnection(
                    parent=root,
                    child=box,
                    parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        x=2.0, y=0.8, z=0.8
                    ),
                )
            )
            # The optical frame's x axis points to the right, its y axis down and its z
            # axis along the heading, the world's z axis up.
            world.add_connection(
                connection=FixedConnection(
                    parent=root,
                    child=optical,
                    parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        roll=-np.pi / 2, yaw=heading - np.pi / 2
                    ),
                )
            )
        camera = Camera(
            name=PrefixedName(name="camera"),
            root=optical,
            camera_model=FieldOfViewCameraModel(angular_extent=FieldOfView()),
        )
        return cls(world=world, box=box, camera=camera)

    def robot(self) -> CameraRobot:
        """
        :return: A robot whose default camera is the world's camera.
        """
        return CameraRobot(self.camera)


@dataclass
class RobotBeforeABox:
    """
    A PR2 with a box 2 m ahead of it, a little below its head, within its kinect's field
    of view.
    """

    robot: RobotWorld
    """
    The PR2 and its world.
    """

    box: Body
    """
    The box.
    """

    @classmethod
    def build(cls) -> RobotBeforeABox:
        """
        :return: A new PR2 and box.
        """
        robot = RobotWorld.build()
        shapes = ShapeCollection(
            shapes=[
                Box(
                    scale=Scale(x=0.4, y=0.4, z=0.4),
                    color=Color.from_red_green_blue(red=0.1, green=0.4, blue=0.8),
                )
            ]
        )
        box = Body(name=PrefixedName(name="box"), visual=shapes, collision=shapes)
        with robot.world.modify_world():
            robot.world.add_connection(
                connection=FixedConnection(
                    parent=robot.world.root,
                    child=box,
                    parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        x=2.0, z=1.2
                    ),
                )
            )
        return cls(robot=robot, box=box)

    @property
    def kinect(self) -> Camera:
        """
        The PR2's default camera.
        """
        return self.robot.robot.get_default_camera()

    @property
    def head_mount(self) -> Body:
        """
        The body whose collision mesh wraps the kinect.
        """
        return self.robot.world.get_body_by_name(name="head_mount_link")

    def kinect_seeing(self, camera_range: CameraRange) -> Camera:
        """
        :param camera_range: The distances the camera names as usable.
        :return: A camera at the kinect's optical frame, with the kinect's field of view
            and the given range.
        """
        return Camera(
            name=PrefixedName(name="kinect_with_a_range"),
            root=self.kinect.root,
            camera_model=self.kinect.camera_model,
            camera_range=camera_range,
        )

    @property
    def front_face_ahead(self) -> float:
        """
        How far ahead of the kinect, along the world's x axis, the face of the box
        turned towards it lies.
        """
        (shape,) = self.box.collision.shapes
        box_x = self.box.global_transform.to_np()[0, 3]
        kinect_x = self.kinect.root.global_transform.to_np()[0, 3]
        return box_x - shape.scale.x / 2 - kinect_x


@dataclass
class FixedCamera(PerceptionCamera):
    """
    Takes the same image of every step, and counts the steps it saw start.
    """

    starts: int = 0
    """
    How many perception steps started.
    """

    def observe_started(self) -> None:
        self.starts += 1

    def images(
        self, world: World, robot: object, perceived: Sequence[Body]
    ) -> List[SeenImage]:
        return [SeenImage("Annotator", PerceptionImageSource.ROBOKUDO, PNG_SIGNATURE)]


@dataclass(kw_only=True)
class LateCamera(PerceptionCamera):
    """
    Takes no image when a step ends, and hands one over later, as a camera does whose
    images of a step arrive after it ended.
    """

    ended: Dict[str, PerceptionImages] = field(default_factory=dict)
    """
    Keeps the images of every step that ended, by the step's identity.
    """

    def images(
        self, world: World, robot: object, perceived: Sequence[Body]
    ) -> List[SeenImage]:
        return []

    def observe_ended(
        self, *, identifier: str, perception_images: PerceptionImages
    ) -> None:
        self.ended[identifier] = perception_images

    def hand_over(self, *, identifier: str) -> None:
        """
        Hand over an image of a step that ended.

        :param identifier: The step's identity.
        """
        self.ended[identifier].observe_arrived(
            identifier=identifier,
            camera=self,
            images=[
                SeenImage("Annotator", PerceptionImageSource.ROBOKUDO, PNG_SIGNATURE)
            ],
        )


@pytest.fixture
def boxes() -> BoxWorld:
    """
    :return: A new world of one box.
    """
    return BoxWorld.build()


@pytest.fixture(scope="module")
def robot_before_a_box() -> RobotBeforeABox:
    """
    :return: A PR2 before a box, shared by the tests that only read it.
    """
    return RobotBeforeABox.build()


def png_size(png: bytes) -> tuple:
    """
    :param png: A PNG file.
    :return: Its width and height.
    """
    assert png.startswith(PNG_SIGNATURE)
    return struct.unpack(">II", png[16:24])


# %% camera view


def test_a_body_above_and_left_of_the_camera_is_seen_in_the_top_left(boxes):
    bodies, depth, _, _ = WorldModelCamera().trace(
        boxes.world, boxes.robot().get_default_camera()
    )
    rows, columns = np.nonzero(bodies == boxes.box.index)
    height, width = bodies.shape
    assert (height, width) == (CAMERA_RESOLUTION.height, CAMERA_RESOLUTION.width)
    assert rows.max() < height / 2 and columns.max() < width / 2
    nearest_corner = np.linalg.norm([1.9, 0.6, 0.6])
    assert depth[rows, columns].min() == pytest.approx(nearest_corner, abs=0.05)


def test_the_camera_view_outlines_what_the_step_reported(boxes):
    camera = WorldModelCamera()
    reported = camera.images(boxes.world, boxes.robot(), [boxes.box])
    unreported = camera.images(boxes.world, boxes.robot(), [])
    assert [image.title for image in reported] == ["Camera", "Depth"]
    hits = camera.trace(boxes.world, boxes.robot().get_default_camera())
    view = camera.shaded(boxes.world, hits[0], hits[2], hits[3], {boxes.box})
    plain = camera.shaded(boxes.world, hits[0], hits[2], hits[3], set())
    outline = np.all(np.isclose(view, PERCEIVED_OUTLINE), axis=2)
    assert outline.any()
    assert not np.all(np.isclose(plain, PERCEIVED_OUTLINE), axis=2).any()
    assert reported[0].png != unreported[0].png


def test_the_images_are_png_files_the_camera_s_size(boxes):
    images = WorldModelCamera().images(boxes.world, boxes.robot(), [boxes.box])
    assert {png_size(image.png) for image in images} == {
        (CAMERA_RESOLUTION.width, CAMERA_RESOLUTION.height)
    }
    assert {image.source for image in images} == {PerceptionImageSource.CAMERA}


def test_a_robot_sees_past_its_own_camera_housing(robot_before_a_box):
    kinect = robot_before_a_box.kinect
    bodies, depth, _, _ = WorldModelCamera().trace(
        robot_before_a_box.robot.world, kinect
    )
    assert robot_before_a_box.head_mount.index not in bodies
    rows, columns = np.nonzero(bodies == robot_before_a_box.box.index)
    assert columns.min() < CAMERA_RESOLUTION.width / 2 < columns.max()
    assert depth[rows, columns].min() == pytest.approx(
        robot_before_a_box.front_face_ahead, abs=0.05
    )


def test_a_camera_that_names_its_usable_range_is_traced_from_its_nearest_distance(
    robot_before_a_box,
):
    from_its_lens = robot_before_a_box.kinect_seeing(CameraRange(minimum_distance=0.05))
    bodies, _, _, _ = WorldModelCamera().trace(
        robot_before_a_box.robot.world, from_its_lens
    )
    assert np.all(bodies == robot_before_a_box.head_mount.index)


def test_a_camera_that_names_its_usable_range_is_traced_up_to_its_farthest_distance(
    robot_before_a_box,
):
    world = robot_before_a_box.robot.world
    front_face = robot_before_a_box.front_face_ahead
    short = robot_before_a_box.kinect_seeing(
        CameraRange(maximum_distance=front_face - 0.1)
    )
    assert WorldModelCamera().trace(world, short) is None
    farther = robot_before_a_box.kinect_seeing(
        CameraRange(maximum_distance=front_face + 0.1)
    )
    bodies, depth, _, _ = WorldModelCamera().trace(world, farther)
    assert robot_before_a_box.box.index in bodies
    assert depth.max() <= front_face + 0.1


def test_a_camera_that_names_no_farthest_distance_is_traced_as_far_as_ever(boxes):
    camera = boxes.camera
    assert camera.camera_range.maximum_distance == math.inf
    assert WorldModelCamera.farthest_surface(camera) == FARTHEST_SURFACE


def test_a_robot_without_a_default_camera_takes_no_images(boxes):
    assert WorldModelCamera().images(boxes.world, CameraRobot(None), []) == []


def test_a_camera_that_sees_nothing_takes_no_images():
    away = BoxWorld.build(heading=np.pi)
    assert WorldModelCamera().images(away.world, away.robot(), []) == []


# %% the plan, its route and the recording


@pytest.fixture
def camera(publisher) -> FixedCamera:
    """
    :return: The camera the publisher takes every perception step's images with.
    """
    fixed = FixedCamera()
    publisher.plan.images.cameras = [fixed]
    return fixed


@pytest.fixture
def detection(kitchen, robot_world) -> SmallPlan:
    """
    :return: A plan that detects, whose perception step is answered by a robot.
    """
    query = SeenQuery([kitchen.milk], world=kitchen.world, robot=CameraRobot(None))
    return detecting(TaskContext(robot_world.world, robot_world.robot), query)


def ended(publisher, detection: SmallPlan, life_cycle: LifeCycleValue):
    """
    Run a perception step to its end, and publish the plan again as the tick it ended in
    does.

    :return: The step as the plan publishes it.
    """
    publisher.begin_plan(detection.executor)
    publisher.observe_node_started(detection.motion)
    detection.set(detection.motion, life_cycle)
    publisher.observe_node_ended(detection.motion)
    return publisher.refresh_plan().nodes[-1]


def test_a_perception_step_lists_its_images_once_it_ended(publisher, camera, detection):
    publisher.begin_plan(detection.executor)
    assert publisher.current_plan().nodes[-1].images == []
    step = ended(publisher, detection, LifeCycleValue.SUCCEEDED)
    (image,) = step.images
    assert (image.title, image.source) == ("Annotator", PerceptionImageSource.ROBOKUDO)
    assert camera.starts == 1
    assert publisher.perception_image(image.file).image.png == PNG_SIGNATURE
    assert publisher.current_plan().nodes[0].images is None


def test_a_failed_perception_step_still_shows_what_it_saw(publisher, camera, detection):
    step = ended(publisher, detection, LifeCycleValue.FAILED)
    assert step.perceived == []
    assert len(step.images) == 1


def test_an_image_no_step_took_is_not_found(publisher, camera):
    with pytest.raises(UnknownPerceptionImage):
        publisher.perception_image("plan_node_9_0")


def test_the_recording_keeps_the_images_as_files(
    publisher, camera, detection, tmp_path
):
    ended(publisher, detection, LifeCycleValue.SUCCEEDED)
    (plan,) = publisher.plan.performed_plans()
    LiveBundleWriter.perception_images([plan], tmp_path)
    (root,) = PlanTrees(plan=publisher.current_plan(), robot=None).roots()
    (action,) = root.children
    (step,) = action.children
    (image,) = step.images
    assert image.file.startswith("perception/") and image.file.endswith(".png")
    assert (tmp_path / image.file).read_bytes() == PNG_SIGNATURE
    assert (root.images, action.images) == (None, None)


@pytest.fixture
def late_camera(publisher) -> LateCamera:
    """
    :return: The camera the publisher takes every perception step's images with, which
        hands them over after the step ended.
    """
    late = LateCamera()
    publisher.plan.images.cameras = [late]
    return late


def test_an_image_handed_over_after_the_plan_ended_shows_in_the_plan(
    publisher, late_camera, detection
):
    step = ended(publisher, detection, LifeCycleValue.SUCCEEDED)
    for node in (detection.action, detection.root):
        detection.set(node, LifeCycleValue.SUCCEEDED)
    publisher.refresh_plan()
    publisher.end_plan(detection.executor)
    late_camera.hand_over(identifier=step.identifier)
    (image,) = publisher.current_plan().nodes[-1].images
    assert (image.title, image.source) == ("Annotator", PerceptionImageSource.ROBOKUDO)
    assert publisher.perception_image(image.file).image.png == PNG_SIGNATURE


def test_the_recording_keeps_an_image_handed_over_after_its_step_ended(
    publisher, late_camera, detection, tmp_path
):
    step = ended(publisher, detection, LifeCycleValue.SUCCEEDED)
    late_camera.hand_over(identifier=step.identifier)
    (plan,) = publisher.plan.performed_plans()
    LiveBundleWriter.perception_images([plan], tmp_path)
    (image,) = publisher.current_plan().nodes[-1].images
    assert (tmp_path / bundle_file(image.file)).read_bytes() == PNG_SIGNATURE


# %% images from ROS


def test_a_ros_image_is_read_in_red_green_blue_order():
    blue_first = RawImage("bgr8", width=1, height=1, step=3, data=bytes([10, 20, 30]))
    grey = RawImage("mono8", width=2, height=1, step=2, data=bytes([0, 255]))
    assert blue_first.rgb()[0, 0].tolist() == pytest.approx(
        [30 / 255, 20 / 255, 10 / 255]
    )
    assert grey.rgb()[0].tolist() == [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]


def test_an_opencv_image_labelled_by_its_type_is_read_in_opencv_s_blue_first_order():
    """
    A RoboKudo whose visualizers convert with cv_bridge without naming an encoding
    labels each image by its OpenCV type, such as ``8UC3``.
    """
    three = RawImage("8UC3", width=1, height=1, step=3, data=bytes([10, 20, 30]))
    four = RawImage("8UC4", width=1, height=1, step=4, data=bytes([10, 20, 30, 255]))
    one = RawImage("8UC1", width=2, height=1, step=2, data=bytes([0, 255]))
    red_green_blue = pytest.approx([30 / 255, 20 / 255, 10 / 255])
    assert three.rgb()[0, 0].tolist() == red_green_blue
    assert four.rgb()[0, 0].tolist() == red_green_blue
    assert one.rgb()[0].tolist() == [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]


def test_a_padded_row_is_cut_to_the_image_s_width():
    padded = RawImage("rgba8", width=1, height=2, step=8, data=bytes(range(16)))
    assert padded.rgb().shape == (2, 1, 3)
    assert padded.rgb()[1, 0].tolist() == pytest.approx([8 / 255, 9 / 255, 10 / 255])


def test_an_image_in_another_encoding_or_short_of_data_is_not_read():
    assert RawImage("32FC1", width=1, height=1, step=4, data=bytes(4)).rgb() is None
    assert RawImage("rgb8", width=2, height=2, step=6, data=bytes(6)).rgb() is None
