"""
Tests of showing shapes in RViz that are not part of the world.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest
from visualization_msgs.msg import Marker, MarkerArray

from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.adapters.ros.visualization.shape_overlay import (
    ShapeOverlayPublisher,
)
from semantic_digital_twin.world import World
from krrood_image.color import Color
from semantic_digital_twin.world_description.geometry import Shape, Sphere
from semantic_digital_twin.world_description.world_entity import Body


@dataclass(kw_only=True)
class PublishedMessages:
    """
    Keeps what is published instead of sending it.
    """

    messages: list[MarkerArray] = field(default_factory=list)
    """
    The published messages, oldest first.
    """

    def publish(self, message: MarkerArray) -> None:
        """
        Keep a message.

        :param message: The published message.
        """
        self.messages.append(message)


def spheres_on(body: Body, *, count: int) -> list[Shape]:
    """
    :return: Transparent spheres in the frame of a body.
    """
    return [
        Sphere(
            origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=index, reference_frame=body
            ),
            radius=0.1,
            color=Color(opacity=0.5),
        )
        for index in range(count)
    ]


@pytest.fixture()
def overlay(rclpy_node, cylinder_bot_world: World) -> ShapeOverlayPublisher:
    """
    :return: A publisher that keeps its messages instead of sending them.
    """
    publisher = ShapeOverlayPublisher(_world=cylinder_bot_world, node=rclpy_node)
    publisher.publisher = PublishedMessages()
    yield publisher
    publisher.stop()


def test_only_the_given_shapes_are_shown(
    overlay: ShapeOverlayPublisher, cylinder_bot_world: World
):
    robot = cylinder_bot_world.get_body_by_name(name="bot")

    overlay.show_shapes(shapes_of_bodies={robot: spheres_on(robot, count=2)})

    assert [
        (marker.type, marker.action, marker.color.a)
        for marker in overlay.publisher.messages[-1].markers
    ] == [(Marker.SPHERE, Marker.ADD, 0.5)] * 2


def test_shapes_that_are_no_longer_shown_are_deleted(
    overlay: ShapeOverlayPublisher, cylinder_bot_world: World
):
    robot = cylinder_bot_world.get_body_by_name(name="bot")
    overlay.show_shapes(shapes_of_bodies={robot: spheres_on(robot, count=3)})

    overlay.show_shapes(shapes_of_bodies={robot: spheres_on(robot, count=1)})

    assert sorted(
        (marker.id, marker.action) for marker in overlay.publisher.messages[-1].markers
    ) == [(0, Marker.ADD), (1, Marker.DELETE), (2, Marker.DELETE)]


def test_markers_do_not_replace_those_of_the_bodies(
    overlay: ShapeOverlayPublisher, cylinder_bot_world: World
):
    robot = cylinder_bot_world.get_body_by_name(name="bot")

    overlay.show_shapes(shapes_of_bodies={robot: spheres_on(robot, count=1)})

    (marker,) = overlay.publisher.messages[-1].markers
    assert (marker.ns, marker.header.frame_id) == (
        overlay.namespace_prefix + marker.header.frame_id,
        "bot",
    )
