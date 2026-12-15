"""
Where a step puts an object down when that place is only found once the plan is
grounded: into a named zone of the robot profile, on top of another object, at a marker
dragged across the scene, or into a container object. Each is resolved against the world as the steps before
left it, so a stack follows the objects placed before it.

Also what the robot's arms reach at most, the quick check of a marker and of a zone's
spots; the plan's validation stays the full check.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from typing_extensions import Dict, Iterator, List, Optional, Tuple

from cramera_bridge.exceptions import (
    NoFreeSpotInZone,
    NoRoomInContainer,
    NotAContainer,
    PlacementNotFound,
    UnknownSupportingObject,
    UnknownZone,
)
from cramera_bridge.geometry import NumericPose, xyz_quaternion
from cramera_bridge.names import ENUM_NAMES
from cramera_bridge.plans.arms import Arms, RobotArms
from cramera_bridge.plans.containers import (
    ContainedObject,
    ContainerInterior,
    distance_on_floor,
    turn_about_z,
)
from cramera_bridge.plans.object_bodies import ObjectBodies
from cramera_bridge.plans.regions import RegionBoxes
from cramera_bridge.plans.site import RobotSite
from cramera_bridge.plans.world import PlannedObjects
from cramera_protocol.geometry import FloorRectangle
from cramera_protocol.geometry import Pose as PlannedPose
from cramera_protocol.geometry import Vector3
from cramera_protocol.plan_builder import Destination, PlacementMode
from cramera_protocol.reach import ArmReach
from krrood_spatial_math.spatial_types import Pose3Dimensional
from semantic_digital_twin.collision_checking.collision_rules import (
    AvoidCollisionRule,
)
from semantic_digital_twin.datastructures.definitions import GripperState
from semantic_digital_twin.robots.robot_part_mixins import HasFingers
from semantic_digital_twin.robots.robot_parts import AbstractRobot, Arm, EndEffector
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import ActiveConnection
from semantic_digital_twin.world_description.geometry import AxisAlignedBox
from semantic_digital_twin.world_description.world_entity import Body

# %% reach


@dataclass(frozen=True)
class ArmReaches:
    """
    The sphere around each arm's shoulder that its tool stays within: the arm's links
    from its first moving joint to its tool, stretched out.

    Revolute joints turn about the origin of the link they move, so no pose of the arm
    puts the tool farther.
    """

    robot: AbstractRobot
    """
    The robot.
    """

    def arms(self) -> List[ArmReach]:
        """
        :return: The sphere of each arm, in the world's root frame.
        """
        return [self.arm_reach(arm) for arm in self.robot.all_arms]

    def arm_reach(self, arm: Arm) -> ArmReach:
        """
        :param arm: An arm of the robot.
        :return: The sphere its tool stays within.
        """
        world = self.robot._world
        connections = world.compute_chain_of_connections(
            root=arm.root, tip=arm.end_effector.tool_frame
        )
        first_moving = next(
            index
            for index, connection in enumerate(connections)
            if isinstance(connection, ActiveConnection)
        )
        points = [connections[first_moving].child.global_pose.to_np()[:3, 3]] + [
            connection.child.global_pose.to_np()[:3, 3]
            for connection in connections[first_moving + 1 :]
        ]
        radius = sum(
            float(np.linalg.norm(after - before))
            for before, after in zip(points, points[1:])
        )
        shoulder = points[0]
        return ArmReach(
            arm=ENUM_NAMES.member_identifier(
                Arms, RobotArms(self.robot).find_side(arm)
            ),
            shoulder=Vector3(*(float(coordinate) for coordinate in shoulder)),
            radius=radius,
        )

    def reaches(self, x: float, y: float, z: float) -> bool:
        """
        :return: Whether any arm's tool may get to the point in world coordinates.
        """
        point = Vector3(x, y, z)
        return any(arm.reaches(point) for arm in self.arms())


# %% objects


@dataclass(frozen=True)
class ObjectExtent:
    """
    How far an object reaches: its collision shapes' box in its own frame and in the
    world.
    """

    body: Body
    """
    The object.
    """

    def own_box(self) -> AxisAlignedBox:
        """
        :return: The box around the object's collision shapes in its own frame, those of
            every body of the object, see :class:`ObjectBodies`.
        """
        return ObjectBodies(self.body).boxes_in_frame(self.body).bounding_box()

    def world_box(self) -> AxisAlignedBox:
        """
        :return: The box around the object's collision shapes in the world's root
            frame, those of every body of the object.
        """
        return (
            ObjectBodies(self.body).boxes_in_frame(self.body._world.root).bounding_box()
        )

    def bottom_offset(self) -> float:
        """
        :return: How far the object's origin lies above its lowest point, so it rests on
            a surface rather than sinking into it.
        """
        return -float(self.own_box().min_z)

    def half_width(self) -> float:
        """
        :return: How far the object reaches from its origin along its own horizontal
            axes, at most, so it fits a square of twice that side kept in its
            orientation.
        """
        box = self.own_box()
        return float(
            max(abs(box.min_x), abs(box.max_x), abs(box.min_y), abs(box.max_y))
        )


@dataclass(frozen=True)
class GripperPart:
    """
    A body of a gripper and the box around its collision shapes, in the world's root
    frame.
    """

    body: Body
    """
    The body.
    """

    low: np.ndarray
    """
    The box's lowest corner.
    """

    high: np.ndarray
    """
    The box's highest corner.
    """

    @classmethod
    def of_body(cls, body: Body) -> GripperPart:
        """
        :param body: A body of a gripper with collision shapes.
        :return: The part as the body stands now.
        """
        low, high = cls.corners(
            body.collision.bounding_box_collection_in_frame(
                reference_frame=body._world.root
            ).bounding_box()
        )
        return cls(body=body, low=low, high=high)

    @staticmethod
    def corners(box: AxisAlignedBox) -> Tuple[np.ndarray, np.ndarray]:
        """
        :param box: A box.
        :return: Its lowest and its highest corner.
        """
        return (
            np.array([box.min_x, box.min_y, box.min_z], dtype=float),
            np.array([box.max_x, box.max_y, box.max_z], dtype=float),
        )

    def turned(self, angle: float, about: np.ndarray) -> GripperPart:
        """
        :param angle: How far, in radians, the gripper turns about the vertical.
        :param about: The point it turns about.
        :return: The part with the gripper turned so: the box around its box turned.
        """
        if angle == 0.0:
            return self
        corners = np.array(
            [
                [x, y, z]
                for x in (self.low[0], self.high[0])
                for y in (self.low[1], self.high[1])
                for z in (self.low[2], self.high[2])
            ]
        )
        turned = (corners - about) @ turn_about_z(angle).T + about
        return GripperPart(
            body=self.body, low=turned.min(axis=0), high=turned.max(axis=0)
        )

    def shifted(self, shift: np.ndarray) -> GripperPart:
        """
        :param shift: How far the gripper moves.
        :return: The part with the gripper moved that far.
        """
        return GripperPart(body=self.body, low=self.low + shift, high=self.high + shift)

    def lifts_into(
        self, box: AxisAlignedBox, distance: float
    ) -> Optional[Tuple[float, float]]:
        """
        :param box: The box around another object, in the world's root frame.
        :param distance: How far the part has to keep from the object.
        :return: The heights, from the lowest to the highest, the part may be lifted by
            from where it stands and come closer to the box than that distance, both
            excluded, see :meth:`reaches_into`; None where no lift brings it that close,
            as the box lies beside it seen from above.
        """
        other_low, other_high = self.corners(box)
        if not (
            np.all(self.low[:2] - distance < other_high[:2])
            and np.all(self.high[:2] + distance > other_low[:2])
        ):
            return None
        return (
            float(other_low[2] - distance - self.high[2]),
            float(other_high[2] + distance - self.low[2]),
        )

    def reaches_into(self, box: AxisAlignedBox, distance: float) -> bool:
        """
        :param box: The box around another object, in the world's root frame.
        :param distance: How far the part has to keep from the object.
        :return: Whether the part comes closer to the box than that distance.
        """
        other_low, other_high = self.corners(box)
        return bool(
            np.all(self.low - distance < other_high)
            and np.all(self.high + distance > other_low)
        )


@dataclass(frozen=True)
class OpenedGripper:
    """
    The room a gripper takes once it opens where it stands, as it does to let go of
    what it holds.
    """

    world: World
    """
    The world the gripper stands in.
    """

    end_effector: EndEffector
    """
    The gripper.
    """

    def parts(self) -> List[GripperPart]:
        """
        :return: Each body of the gripper with collision shapes, the gripper opened,
            read inside a reset state context that stands the world back up afterwards.
        """
        with self.world.reset_state_context():
            if self.end_effector.has_joint_state_of_type(state_type=GripperState.OPEN):
                self.end_effector.get_joint_state_by_type(state_type=GripperState.OPEN).apply_to(
                    world=self.world
                )
            return [
                GripperPart.of_body(body)
                for body in self.end_effector.bodies_with_collision
            ]


# %% targets


@dataclass(frozen=True)
class PlacingTargets:
    """
    Resolves where a step puts its object down, in the world as it is now.
    """

    world: World
    """
    The world as the steps before left it.
    """

    robot: AbstractRobot
    """
    The robot that puts the object down.
    """

    site: RobotSite
    """
    Where the plan stands the robot, and the profile's zones.
    """

    bodies: Dict[str, Body]
    """
    The plan's objects by their identity, and the objects detections find by their
    references.
    """

    object_identifier: str
    """
    The identity of the object put down.
    """

    clearance: float = 0.01
    """
    How far, in metres, an object put into a zone keeps at least from the objects
    already there; the spots of a zone's grid lie twice as far apart.
    """

    release_height: float = 0.005
    """
    How far, in metres, above the surface below an object is let go, so a held object
    pressed against the surface or the object below cannot keep the gripper from its
    goal; it drops that far.
    """

    support_release_height: float = 0.004
    """
    How far, in metres, above the floor of a container an object set down onto it is
    let go where the fingertips may touch the floor: within the 5 mm the robot's
    description counts an object that far above a surface as resting on it, so the
    fingertips keep their allowance while they let go of it.
    """

    maximum_drop: float = 0.3
    """
    How far, in metres, an object put into a container may fall at most onto the
    container's floor, from where the opened gripper keeps clear of the container's
    walls and of what lies in it.
    """

    container_grid: float = 0.005
    """
    How far apart, in metres, the spots of a container's floor an object is tried at
    lie, and the heights above them it is tried to be let go at.
    """

    container_turns: Tuple[float, ...] = (0.0, math.pi / 2, -math.pi / 2)
    """
    How far, in radians, an object put into a container is tried turned about the
    container's z-axis from how it is held, in this order: as it is held first, so an
    object that fits keeps its heading, then a quarter turn either way, so a long
    object held across the container fits along it.
    """

    def pose(self, destination: Destination) -> Pose3Dimensional:
        """
        :param destination: A destination resolved once the plan is grounded.
        :return: The pose the object is put down at.
        :raises PlacementNotFound: When the destination resolves to no pose, see
            :meth:`not_found`.
        """
        pose = self.find_pose(destination)
        if pose is None:
            raise self.not_found(destination)
        return pose

    def find_pose(self, destination: Destination) -> Optional[Pose3Dimensional]:
        """
        :param destination: A destination resolved once the plan is grounded.
        :return: The pose the object is put down at, or None when the destination
            resolves to none.
        """
        if destination.placement is PlacementMode.ZONE:
            return self.in_zone(destination.zone)
        if destination.placement is PlacementMode.ON_TOP_OF:
            return self.on_top_of(destination.object)
        if destination.placement is PlacementMode.INTO:
            return self.into(destination.object)
        return self.at_marker(destination.pose)

    def not_found(self, destination: Destination) -> PlacementNotFound:
        """
        :param destination: A destination that resolves to no pose, see
            :meth:`find_pose`.
        :return: Why it resolves to none.
        """
        if destination.placement is PlacementMode.INTO:
            if destination.object not in self.bodies:
                return UnknownSupportingObject(destination.object)
            if not ContainerInterior(self.bodies[destination.object]).holds_things():
                return NotAContainer(destination.object)
            return NoRoomInContainer(destination.object, self.object_identifier)
        if destination.placement is not PlacementMode.ZONE:
            return UnknownSupportingObject(destination.object)
        if self.site.find_zone(destination.zone) is None:
            return UnknownZone(destination.zone)
        return NoFreeSpotInZone(destination.zone, self.object_identifier)

    @property
    def body(self) -> Body:
        """
        The object put down.
        """
        return self.bodies[self.object_identifier]

    def on_top_of(self, identifier: str) -> Optional[Pose3Dimensional]:
        """
        :param identifier: The identity of the object below, or the reference to the
            object a detection finds.
        :return: The object put down resting centred on the top of the object below,
            keeping its current orientation, or None when the plan holds no such
            object.
        """
        if identifier not in self.bodies:
            return None
        below = self.bodies[identifier]
        top = float(ObjectExtent(below).world_box().max_z)
        position = below.global_pose.to_np()[:3, 3]
        return self.resting(float(position[0]), float(position[1]), top)

    def at_marker(self, marker: PlannedPose) -> Pose3Dimensional:
        """
        :param marker: The marker's pose, on the surface it rests on.
        :return: The object put down resting on that surface at the marker, turned to
            its heading.
        """
        return Pose3Dimensional.from_xyz_quaternion(
            pos_x=marker.x,
            pos_y=marker.y,
            pos_z=marker.z + ObjectExtent(self.body).bottom_offset() + self.release_height,
            quat_x=marker.qx,
            quat_y=marker.qy,
            quat_z=marker.qz,
            quat_w=marker.qw,
            reference_frame=self.world.root,
        )

    def into(self, identifier: str) -> Optional[Pose3Dimensional]:
        """
        :param identifier: The identity of a container object of the plan.
        :return: Where the object is let go above the container, over a free spot of
            its floor whose height to let go at, see :meth:`released_into`, is within
            reach: in the first of :attr:`container_turns` it fits in any such spot, the
            spot nearest the robot; where the fingertips of the hand holding the object
            may touch the container's floor, the spot it is let go of lowest at, the
            nearest of those. None when the plan holds no such object, it holds
            nothing, or no spot is free and within reach.
        """
        if identifier not in self.bodies:
            return None
        container = self.bodies[identifier]
        if not ContainerInterior(container).holds_things():
            return None
        return next(
            (
                released
                for turn in self.container_turns
                for released in [self.released_into_turned(container, turn)]
                if released is not None
            ),
            None,
        )

    def released_into_turned(self, container: Body, turn: float) -> Optional[Pose3Dimensional]:
        """
        :param container: A container object.
        :param turn: How far, in radians, the object is turned about the container's
            z-axis from how it is held now.
        :return: Where the object turned so is let go, see :meth:`into`; None where it
            fits no free spot within reach.
        """
        reach = ArmReaches(self.robot)
        released = (
            self.released_into(spot, container)
            for spot in self.container_spots(container, turn)
        )
        reachable = (
            pose
            for pose in released
            if pose is not None and reach.reaches(*pose.to_np()[:3, 3])
        )
        if not self.fingertips_may_touch_the_floor:
            return next(reachable, None)
        # sorted is stable: among spots let go of at the same height, the nearest first
        return next(
            iter(sorted(reachable, key=lambda pose: round(float(pose.to_np()[2, 3]), 3))),
            None,
        )

    def container_spots(self, container: Body, turn: float = 0.0) -> List[np.ndarray]:
        """
        :param container: A container object.
        :param turn: How far, in radians, the object is turned about the container's
            z-axis from its current orientation.
        :return: Where the object rests on the container's floor, turned so, at each
            point of a grid over the container whose footprint the floor carries, which
            keeps :attr:`clearance` from the container's walls and from every other
            object; nearest the robot first.
        """
        interior = ContainerInterior(container)
        held = ContainedObject(body=self.body, container=container, turn=turn)
        world_T_container = container.global_pose.to_np()
        container_R_body = held.container_T_body()[:3, :3]
        spots = []
        low, high = held.footprint(0.0, 0.0)
        for x, y in interior.candidate_points(
            self.container_grid, low, high, self.clearance
        ):
            footprint = held.footprint(x, y)
            if not interior.is_clear(*footprint, self.clearance):
                continue
            height = held.resting_height(x, y)
            if height is None:
                continue
            container_T_spot = np.eye(4)
            container_T_spot[:3, :3] = container_R_body
            container_T_spot[:3, 3] = [x, y, height]
            world_T_spot = world_T_container @ container_T_spot
            if self.covers_another_object(footprint, world_T_container, container):
                continue
            spots.append(world_T_spot)
        robot = self.robot.root.global_pose.to_np()[:3, 3]
        return sorted(
            spots,
            key=lambda spot: (
                round(distance_on_floor(spot[:3, 3], robot), 3),
                tuple(np.round(spot[:2, 3], 3)),
            ),
        )

    def covers_another_object(
        self,
        footprint: Tuple[np.ndarray, np.ndarray],
        world_T_container: np.ndarray,
        container: Body,
    ) -> bool:
        """
        :param footprint: The lowest and highest corner of the object's footprint, x and
            y in the container's frame.
        :param world_T_container: Where the container stands.
        :param container: The container it is put into.
        :return: Whether the object there comes closer than :attr:`clearance` to an
            object of the plan other than the container, seen from above.
        """
        low, high = footprint
        corners = np.array(
            [[x, y, 0.0, 1.0] for x in (low[0], high[0]) for y in (low[1], high[1])]
        )
        in_world = (corners @ world_T_container.T)[:, :2]
        low, high = (
            in_world.min(axis=0) - self.clearance,
            in_world.max(axis=0) + self.clearance,
        )
        return any(
            low[0] < box.max_x
            and high[0] > box.min_x
            and low[1] < box.max_y
            and high[1] > box.min_y
            for other, box in self.other_boxes
            if other is not container
        )

    def released_into(self, spot: np.ndarray, container: Body) -> Optional[Pose3Dimensional]:
        """
        :param spot: Where the object rests on the container's floor, see
            :meth:`container_spots`.
        :param container: The container.
        :return: The object's pose straight above the spot, :attr:`release_height`
            above the lowest height, on a grid of :attr:`container_grid`, at which the
            gripper holding it, opened there to let go, keeps from the container and from
            every other object the distance the robot's collision avoidance keeps it at;
            None when that height lies more than :attr:`maximum_drop` above the spot.
            Where the gripper's fingertips may touch what the object rests on, see
            :attr:`fingertips_may_touch_the_floor`, they may reach the bodies the
            object, let go there, rests on flat, such as the container's floor, and the
            object held may be set down onto them, while the walls stay obstacles of
            the gripper and its fingertips.
        """
        position = spot[:3, 3]
        world_T_body = self.body.global_pose.to_np()
        shift = position - world_T_body[:3, 3]
        turn = turn_between(world_T_body[:3, :3], spot[:3, :3])
        orientation = np.array(NumericPose.of_matrix(spot).quaternion)
        obstacles = [
            (box, body)
            for body in ObjectBodies(container).with_collision()
            for box in body.collision.bounding_box_collection_in_frame(
                reference_frame=self.world.root
            )
        ] + [(box, other) for other, box in self.other_boxes if other is not container]
        touchable = self.touchable_supports(
            container,
            Pose3Dimensional.from_xyz_quaternion(
                **xyz_quaternion(*(position + [0.0, 0.0, self.support_release_height]),
                *orientation[:4]),
                reference_frame=self.world.root,
            ),
        )
        # set down onto the floor, the object itself may touch it; the spot keeps it
        # clear of the walls
        setting_down = (
            set(ObjectBodies(self.body).own()) if touchable else set()
        )
        forbidden = [
            interval
            for part in self.opened_gripper
            if part.body not in setting_down
            for box, owner in obstacles
            if not (part.body in self.fingertips and owner in touchable)
            for interval in [
                part.turned(turn, world_T_body[:3, 3])
                .shifted(shift)
                .lifts_into(box, self.gripper_clearance(part.body, owner))
            ]
            if interval is not None
        ]
        lift = lowest_lift_outside(forbidden, self.container_grid)
        if lift > self.maximum_drop + self.container_grid / 2:
            return None
        release_height = (
            self.support_release_height
            if lift == 0.0 and touchable
            else self.release_height
        )
        return Pose3Dimensional.from_xyz_quaternion(
            **xyz_quaternion(*(position + [0.0, 0.0, lift + release_height]),
            *orientation[:4]),
            reference_frame=self.world.root,
        )

    def touchable_supports(self, container: Body, released: Pose3Dimensional) -> List[Body]:
        """
        :param container: The container the object is let go into.
        :param released: Where the object is let go, resting on the container's floor.
        :return: The bodies of the container the object rests on flat there, such as its
            floor, which the fingertips of the gripper holding it may touch while they
            let go of it; none where they may not, see
            :attr:`fingertips_may_touch_the_floor`. Read at the first spot of the
            container and kept, as its floor is the same at every spot.
        """
        if not self.fingertips_may_touch_the_floor:
            return []
        if container not in self.flat_floors:
            graspable = PlannedObjects.object_annotation(body=self.body)
            own = ObjectBodies(container).own()
            self.flat_floors[container] = (
                [
                    body
                    for body in graspable.find_flat_supporting_bodies(root_pose=released)
                    if body in own
                ]
                if isinstance(graspable, IsGraspable)
                else []
            )
        return self.flat_floors[container]

    @cached_property
    def flat_floors(self) -> Dict[Body, List[Body]]:
        """
        The bodies of each container read by :meth:`touchable_supports`, by container.
        """
        return {}

    @cached_property
    def fingertips(self) -> List[Body]:
        """
        The fingertips of the gripper holding the object; none when no gripper holds
        it or it has no fingers.
        """
        end_effector = self.holding_end_effector
        if not isinstance(end_effector, HasFingers):
            return []
        return end_effector.fingertips_with_collision

    @cached_property
    def fingertips_may_touch_the_floor(self) -> bool:
        """
        Whether the fingertips of the gripper holding the object may touch what the
        object rests on while they set it down and let go of it, as the robot's
        description allows, see
        :attr:`~semantic_digital_twin.robots.robot_part_mixins.HasFingers.fingertips_may_touch_the_support`.
        """
        end_effector = self.holding_end_effector
        return (
            isinstance(end_effector, HasFingers)
            and end_effector.fingertips_may_touch_the_support
            and bool(self.fingertips)
        )

    def in_zone(self, identifier: str) -> Optional[Pose3Dimensional]:
        """
        :param identifier: A zone of the robot profile.
        :return: The object put down resting on the table at the zone's free spot
            within reach that lies nearest its centre, or None when the profile names
            no such zone or every spot is taken or out of reach.
        """
        zone = self.site.find_zone(identifier)
        if zone is None:
            return None
        height = float(RegionBoxes(self.robot).table().min_z)
        lift = ObjectExtent(self.body).bottom_offset()
        reach = ArmReaches(self.robot)
        return next(
            (
                spot
                for spot in (
                    self.resting(x, y, height) for x, y in self.spots(zone.area)
                )
                if self.is_free(spot)
                and reach.reaches(*spot.to_np()[:2, 3], height + lift)
            ),
            None,
        )

    def spots(self, area: FloorRectangle) -> Iterator[Tuple[float, float]]:
        """
        :param area: A zone's rectangle in the robot's frame.
        :return: The world coordinates of the centres of a grid of spots the object
            fits in the zone, one object and twice its clearance apart, nearest the
            zone's centre first.
        """
        margin = ObjectExtent(self.body).half_width()
        spacing = 2 * (margin + self.clearance)
        centre_x = (area.min_x + area.max_x) / 2
        centre_y = (area.min_y + area.max_y) / 2
        steps_x = max(0, math.floor(((area.max_x - area.min_x) / 2 - margin) / spacing))
        steps_y = max(0, math.floor(((area.max_y - area.min_y) / 2 - margin) / spacing))
        offsets = sorted(
            (
                (i * spacing, j * spacing)
                for i in range(-steps_x, steps_x + 1)
                for j in range(-steps_y, steps_y + 1)
            ),
            key=lambda offset: (math.hypot(*offset), offset),
        )
        for offset_x, offset_y in offsets:
            yield self.site.to_world(centre_x + offset_x, centre_y + offset_y)

    def is_free(self, spot: Pose3Dimensional) -> bool:
        """
        :param spot: Where the object is put down, as :meth:`resting` gives it.
        :return: Whether the object, put down there, keeps its clearance from every
            other object of the plan, and the gripper holding it, opened there to let
            go, keeps from each the distance the robot's collision avoidance keeps it
            at.
        """
        return self.find_obstacle(spot) is None

    def find_taker(self, spot: Pose3Dimensional) -> Optional[str]:
        """
        :param spot: Where the object is put down.
        :return: The identity of the first other object of the plan that keeps the
            object from being put down there, see :meth:`is_free`; None when none does.
        """
        obstacle = self.find_obstacle(spot)
        if obstacle is None:
            return None
        return next(
            identifier for identifier, body in self.bodies.items() if body is obstacle
        )

    def find_obstacle(self, spot: Pose3Dimensional) -> Optional[Body]:
        """
        :param spot: Where the object is put down.
        :return: The first other object of the plan that keeps the object from being put
            down there, see :meth:`is_free`; None when none does.
        """
        position = spot.to_np()[:3, 3]
        reach = ObjectExtent(self.body).half_width() + self.clearance
        shift = position - self.body.global_pose.to_np()[:3, 3]
        for other in self.others():
            box = ObjectExtent(other).world_box()
            if (
                position[0] + reach > box.min_x
                and position[0] - reach < box.max_x
                and position[1] + reach > box.min_y
                and position[1] - reach < box.max_y
            ):
                return other
            if any(
                part.shifted(shift).reaches_into(
                    box, self.gripper_clearance(part.body, other)
                )
                for part in self.opened_gripper
            ):
                return other
        return None

    @cached_property
    def other_boxes(self) -> List[Tuple[Body, AxisAlignedBox]]:
        """
        Each other object of the plan with the box around it in the world's root frame,
        as it stands now.
        """
        return [(other, ObjectExtent(other).world_box()) for other in self.others()]

    @cached_property
    def holding_end_effector(self) -> Optional[EndEffector]:
        """
        The gripper holding the object; None when none holds it.
        """
        return next(
            (
                arm.end_effector
                for arm in self.robot.all_arms
                if self.body in arm.end_effector.held_bodies
            ),
            None,
        )

    @cached_property
    def opened_gripper(self) -> List[GripperPart]:
        """
        The gripper holding the object, opened to let go of it where it is now; none
        when no gripper holds it.
        """
        if self.holding_end_effector is None:
            return []
        return OpenedGripper(self.world, self.holding_end_effector).parts()

    def gripper_clearance(self, part: Body, other: Body) -> float:
        """
        :param part: A body of the gripper.
        :param other: Another object of the plan.
        :return: How far the robot's collision avoidance keeps the part from the
            object, else :attr:`clearance`.
        """
        rules = reversed(self.world.collision_manager.rules)
        distances = (
            rule.buffer_zone_distance_for(body_a=part, body_b=other)
            for rule in rules
            if isinstance(rule, AvoidCollisionRule)
        )
        return next(
            (distance for distance in distances if distance is not None),
            self.clearance,
        )

    def others(self) -> List[Body]:
        """
        :return: The plan's objects other than the one put down, each once.
        """
        others: List[Body] = []
        for body in self.bodies.values():
            if body is not self.body and all(body is not seen for seen in others):
                others.append(body)
        return others

    def resting(self, x: float, y: float, surface: float) -> Pose3Dimensional:
        """
        :param x: The x coordinate in world coordinates.
        :param y: The y coordinate in world coordinates.
        :param surface: The height of the surface the object rests on.
        :return: The object's pose resting on the surface at the point, in its current
            orientation, :attr:`release_height` above it.
        """
        orientation = self.body.global_pose.orientation.to_np()
        return Pose3Dimensional.from_xyz_quaternion(
            **xyz_quaternion(x,
            y,
            surface + ObjectExtent(self.body).bottom_offset() + self.release_height,
            *orientation[:4]),
            reference_frame=self.world.root,
        )


def lowest_lift_outside(
    forbidden: List[Tuple[float, float]], grid: float
) -> float:
    """
    :param forbidden: Ranges of heights, each excluding its ends.
    :param grid: How far apart the heights tried lie.
    :return: The lowest height of a grid of that spacing from zero up that lies in
        none of the ranges.
    """
    candidates = sorted(
        {0.0, *(math.ceil(high / grid - 1e-9) * grid for _, high in forbidden if high > 0)}
    )
    return next(
        lift
        for lift in candidates
        if not any(low < lift < high for low, high in forbidden)
    )


def turn_between(before: np.ndarray, after: np.ndarray) -> float:
    """
    :param before: A rotation.
    :param after: The rotation turned about the z-axis from it.
    :return: How far, in radians, `after` is turned about the z-axis from `before`.
    """
    relative = after @ before.T
    return float(math.atan2(relative[1, 0], relative[0, 0]))
