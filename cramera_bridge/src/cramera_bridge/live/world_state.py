"""
Snapshots of a world's joint values and poses in the trajectory frame format.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

from typing_extensions import Dict, Optional

from cramera_bridge.geometry import POSE_PRECISION, NumericPose
from cramera_bridge.live.physics_positions import PhysicsPositions
from cramera_bridge.live.world_model import ObjectKey, WorldModelView
from cramera_bridge.robots import RobotParts, RobotRoster
from cramera_protocol.geometry import Pose
from cramera_protocol.live_messages import LiveState
from semantic_digital_twin.robots.robot_parts import AbstractRobot

# %% snapshots


@dataclass
class WorldStatePublisher:
    """
    Takes state snapshots on the simulation thread and hands them to HTTP threads.
    """

    latest: LiveState = field(default_factory=LiveState)
    """
    The newest snapshot.
    """

    lock: threading.Lock = field(default_factory=threading.Lock)
    """
    Guards :attr:`latest`.
    """

    def refresh(
        self,
        model: WorldModelView,
        selected_robot: Optional[AbstractRobot],
        markers_version: int,
        marker_poses: Optional[Dict[str, Pose]] = None,
        collision_checks_version: int = 0,
    ) -> LiveState:
        """
        Read the world's current state into a new snapshot, with the joints left to the
        physics where the physics has them.

        :param model: The world's current model.
        :param selected_robot: The robot whose root is the snapshot's base.
        :param markers_version: The version of the marker overlay.
        :param marker_poses: The poses of that overlay's markers that follow a body, by
            their positions among its markers.
        :param collision_checks_version: The version of the collision checks.
        :return: The new snapshot.
        """
        world = model.world
        physics = PhysicsPositions.of(world)
        frames = {
            str(joint.name): round(float(physics.position_of(joint)), POSE_PRECISION)
            for joint in model.joints
        }
        objects = {
            ObjectKey.of(body): NumericPose.of_entity(world, body).published()
            for body in model.objects
        }
        model_bases = {
            identifier: pose.published()
            for identifier, pose in RobotRoster(world).root_poses().items()
        }
        base = (
            None
            if selected_robot is None
            else NumericPose.of_entity(world, selected_robot.root).published()
        )
        camera_poses = {
            name: pose
            for robot in model.robots
            for name, pose in RobotParts(world, robot).camera_poses().items()
        }
        with self.lock:
            self.latest = LiveState(
                sequence_number=self.latest.sequence_number + 1,
                frames=frames,
                base=base,
                objects=objects,
                model_bases=model_bases,
                markers_version=markers_version,
                marker_poses=marker_poses or {},
                collision_checks_version=collision_checks_version,
                camera_poses=camera_poses,
            )
            return self.latest

    def state(self) -> LiveState:
        """
        :return: The newest snapshot.
        """
        with self.lock:
            return self.latest
