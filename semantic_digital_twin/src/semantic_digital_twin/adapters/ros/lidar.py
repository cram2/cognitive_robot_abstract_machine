"""
Reading a lidar from the scans a real scanner publishes on a ROS 2 topic.
"""

from __future__ import annotations

from dataclasses import dataclass

from sensor_msgs.msg import LaserScan

from semantic_digital_twin.adapters.ros.latest_message_subscriber import (
    LatestMessageSubscriber,
)
from semantic_digital_twin.adapters.ros.ros2_to_semdt_converters import (
    LaserScanToSemDTConverter,
)
from semantic_digital_twin.adapters.sensors.lidar import Lidar, LidarSource
from semantic_digital_twin.datastructures.lidar_reading import LidarReading
from semantic_digital_twin.exceptions import NoLaserScanReceived


@dataclass(kw_only=True)
class SubscribedLidarSource(LatestMessageSubscriber[LaserScan], LidarSource):
    """
    A source that reports what a real scanner publishes on a ROS 2 topic.

    The scanner itself decides what it sweeps, so a reading carries the pattern the
    received scan was taken with.
    """

    @property
    def received_scan(self) -> LaserScan:
        """
        :return: The most recently received scan.
        :raises NoLaserScanReceived: If no scan has arrived yet.
        """
        if self.latest_message is None:
            raise NoLaserScanReceived(topic_name=self.topic_name)
        return self.latest_message

    @property
    def has_reading(self) -> bool:
        return self.latest_message is not None

    def get_lidar_reading(self, *, lidar: Lidar) -> LidarReading:
        return LaserScanToSemDTConverter.convert(
            data=self.received_scan, world=lidar.root._world
        )
