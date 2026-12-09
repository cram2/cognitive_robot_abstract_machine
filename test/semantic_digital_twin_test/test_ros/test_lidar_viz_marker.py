"""
Tests of drawing the hit points of a lidar in RViz.
"""

# %% Imports
from __future__ import annotations

from dataclasses import dataclass, field
from time import sleep

import numpy as np
from visualization_msgs.msg import Marker, MarkerArray

from semantic_digital_twin.adapters.ros.semdt_to_ros2_converters import (
    ColorToRos2Converter,
)
from semantic_digital_twin.adapters.ros.visualization.lidar_viz_marker import (
    LidarVisualizationMarkerPublisher,
)
from semantic_digital_twin.world_description.geometry import Color
from ..test_sensors.test_lidar import (
    FAR_WALL_DISTANCE,
    simulated_lidar,
    three_beam_pattern,
    world_with_walls,
)

# %% recording what is published


@dataclass(kw_only=True)
class LidarMarkerRecorder:
    """
    Keeps the last marker array published in the lidar marker's namespace.
    """

    namespace: str
    """
    The namespace the lidar marker is published in.
    """

    last_message: MarkerArray | None = field(init=False, default=None)
    """
    The most recently received marker array of that namespace.
    """

    def __call__(self, message: MarkerArray) -> None:
        if message.markers[0].ns == self.namespace:
            self.last_message = message

    def wait_for_message(
        self, *, timeout: float = 3.0, poll_period: float = 0.1
    ) -> None:
        """
        Return once a marker array of the namespace arrived, or after ``timeout``
        seconds.
        """
        for _ in range(int(timeout / poll_period)):
            if self.last_message is not None:
                return
            sleep(poll_period)


# %% publishing the hit points


def test_publishes_the_hit_points_of_the_lidar_in_the_world_root(rclpy_node):
    world, mount = world_with_walls(FAR_WALL_DISTANCE)
    lidar = simulated_lidar(mount, three_beam_pattern())
    publisher = LidarVisualizationMarkerPublisher(node=rclpy_node, lidar=lidar)
    recorder = LidarMarkerRecorder(namespace=publisher.namespace)
    rclpy_node.create_subscription(
        MarkerArray,
        publisher.topic_name,
        recorder,
        publisher.quality_of_service_profile,
    )

    recorder.wait_for_message()
    publisher.stop()

    [marker] = recorder.last_message.markers
    assert marker.type == Marker.POINTS
    assert marker.header.frame_id == str(world.root.name)
    published_points = [[point.x, point.y, point.z] for point in marker.points]
    assert np.allclose(published_points, lidar.get_lidar_reading().root_P_hit_points)


def test_draws_the_points_in_the_given_color(rclpy_node):
    _, mount = world_with_walls(FAR_WALL_DISTANCE)
    color = Color.from_rgba(red=0.0, green=0.0, blue=1.0, opacity=0.5)
    publisher = LidarVisualizationMarkerPublisher(
        node=rclpy_node,
        lidar=simulated_lidar(mount, three_beam_pattern()),
        color=color,
    )
    recorder = LidarMarkerRecorder(namespace=publisher.namespace)
    rclpy_node.create_subscription(
        MarkerArray,
        publisher.topic_name,
        recorder,
        publisher.quality_of_service_profile,
    )

    recorder.wait_for_message()
    publisher.stop()

    [marker] = recorder.last_message.markers
    assert marker.color == ColorToRos2Converter.convert(data=color)


def test_publishes_nothing_while_the_world_is_being_modified(rclpy_node):
    world, mount = world_with_walls(FAR_WALL_DISTANCE)
    publisher = LidarVisualizationMarkerPublisher(
        node=rclpy_node, lidar=simulated_lidar(mount, three_beam_pattern())
    )
    recorder = LidarMarkerRecorder(namespace=publisher.namespace)
    rclpy_node.create_subscription(
        MarkerArray,
        publisher.topic_name,
        recorder,
        publisher.quality_of_service_profile,
    )

    with world._world_lock:
        sleep(publisher.publish_period.total_seconds() * 5)
        message_while_locked = recorder.last_message
    recorder.wait_for_message()
    publisher.stop()

    assert message_while_locked is None
    assert recorder.last_message is not None
