"""
What a robot's grippers hold, and holding it again in a new world.

A run without physics hangs a picked object from the gripper's tool frame; a run in
physics leaves it free, held between the closed fingers by friction alone. Either way
the live world names it as held, so a plan continued from where the run ended starts
with it in the gripper: hanging from the tool frame, which a place reads its grasp off,
and, once a physics run starts, free again for friction to hold.
"""

from __future__ import annotations

from dataclasses import dataclass

from cramera_bridge.plans.object_bodies import ObjectBodies

import numpy as np

from typing_extensions import Dict, List, Mapping

from semantic_digital_twin.collision_checking.collision_matrix import CollisionCheck
from semantic_digital_twin.collision_checking.collision_rules import AllowCollisionRule
from semantic_digital_twin.datastructures.definitions import GripperState
from semantic_digital_twin.datastructures.joint_state import JointState
from semantic_digital_twin.robots.robot_part_mixins import HasFingers
from semantic_digital_twin.robots.robot_parts import AbstractRobot, EndEffector
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import Connection6DoF
from semantic_digital_twin.world_description.world_entity import Body
from krrood_spatial_math.spatial_types import Point3Dimensional

CLOSED_SHARE = 0.1
"""
How far, as a share of the way from its open to its closed state, a gripper's fingers
must have closed for an object between them to count as held: a gripper standing open
around an object let go of it.
"""


GRASP_MARGIN = 0.02
"""
How far, in metres, a closed gripper's grasp point may lie outside an object's bounding
box for the object to count as held between its fingers: an object grasped from above
is held at its top, and friction lets it slip a little in the fingers while carried.
"""


GRASP_LINE_POINTS = 10
"""
How many points of the line from a gripper's grasp point down to its fingertips'
lowest point are tried for lying inside an object held.
"""


@dataclass(frozen=True)
class HeldObjects:
    """
    The objects the grippers of a world's robots hold.
    """

    world: World
    """
    The world.
    """

    def of_robot(self, robot: AbstractRobot) -> Dict[str, str]:
        """
        :param robot: A robot of the world.
        :return: The name of each object its grippers hold, by the name of the tool
            frame holding it: an object hanging below a tool frame, and a free graspable
            object the point a closed gripper holds objects at lies inside of or next to.
        """
        held: Dict[str, str] = {}
        for end_effector in robot.all_end_effectors:
            tool_frame = str(end_effector.tool_frame.name)
            for body in [
                *end_effector.held_bodies,
                *self.between_the_fingers(end_effector),
            ]:
                held[str(body.name)] = tool_frame
        return held

    def by_friction(self, robot: AbstractRobot) -> Dict[str, str]:
        """
        :param robot: A robot of the world.
        :return: The name of each free object its grippers hold by friction, see
            :meth:`between_the_fingers`, by the name of the tool frame holding it; an
            object hanging from a gripper, and what hangs from that object, is left
            out.
        """
        return {
            str(body.name): str(end_effector.tool_frame.name)
            for end_effector in robot.all_end_effectors
            for body in self.between_the_fingers(end_effector)
        }

    def between_the_fingers(self, end_effector: EndEffector) -> List[Body]:
        """
        :param end_effector: A gripper of a robot of the world.
        :return: The free graspable objects it holds by friction: none while it stands
            open, else those with a collision shape, of any body of the object, see
            :class:`ObjectBodies`, whose box its grasp point lies inside of, or within
            :data:`GRASP_MARGIN` of, or another point of its :meth:`grasp_line` lies
            inside of: a tote by its rail, never a station whose worktop a carried tote
            is set down on.
        """
        if self.stands_open(end_effector):
            return []
        grasp_line = self.grasp_line(end_effector)
        held = []
        for body in self.free_graspable_bodies():
            body_T_root = np.linalg.inv(
                self.world.compute_forward_kinematics_np(root=self.world.root, tip=body)
            )
            boxes = ObjectBodies(body).boxes_in_frame(body).bounding_boxes
            grasp, *below = [
                Point3Dimensional(
                    *(body_T_root @ np.append(root_P_point, 1.0))[:3],
                    reference_frame=body,
                )
                for root_P_point in grasp_line
            ]
            if any(
                box.bloat(
                    x_amount=GRASP_MARGIN, y_amount=GRASP_MARGIN, z_amount=GRASP_MARGIN
                ).contains(point=grasp)
                or any(box.contains(point=point) for point in below)
                for box in boxes
            ):
                held.append(body)
        return held

    def grasp_line(self, end_effector: EndEffector) -> List[np.ndarray]:
        """
        :param end_effector: A gripper of a robot of the world.
        :return: Points, relative to the world's root, from its :meth:`grasp_point`
            straight down to the lowest point of its fingertips' collision, where a
            low object such as a nut is held at the very tips of long fingers.
        """
        root_P_grasp = self.grasp_point(end_effector)
        if not isinstance(end_effector, HasFingers):
            return [root_P_grasp]
        lowest = min(
            float(
                tip.collision.bounding_box_collection_in_frame(reference_frame=self.world.root)
                .bounding_box()
                .min_z
            )
            for tip in end_effector.fingertips_with_collision
        )
        return [
            np.array([root_P_grasp[0], root_P_grasp[1], z])
            for z in np.linspace(
                root_P_grasp[2], min(lowest, root_P_grasp[2]), GRASP_LINE_POINTS
            )
        ]

    def grasp_point(self, end_effector: EndEffector) -> np.ndarray:
        """
        :param end_effector: A gripper of a robot of the world.
        :return: Where, relative to the world's root, it holds an object as its fingers
            stand now: midway between its thumb's tip and the centre of its other
            fingers' tips, as :attr:`HasFingers.tool_P_grasp_when_closed` reads it
            closed; its tool frame's origin for a gripper without fingers. Read without
            changing the world's state, which a run may be moving meanwhile.
        """
        if not isinstance(end_effector, HasFingers):
            return self.position_of(end_effector.tool_frame)
        thumb = self.position_of(end_effector.thumb.tip)
        others = np.mean(
            [
                self.position_of(finger.tip)
                for finger in end_effector.fingers
                if finger is not end_effector.thumb
            ],
            axis=0,
        )
        return (thumb + others) / 2

    def position_of(self, body: Body) -> np.ndarray:
        """
        :param body: A body of the world.
        :return: Where its collision's bounding box is centred, relative to the world's
            root; its origin without collision.
        """
        root_T_body = self.world.compute_forward_kinematics_np(root=self.world.root, tip=body)
        if not body.has_collision():
            return root_T_body[:3, 3]
        center = (
            body.collision.bounding_box_collection_in_frame(reference_frame=body)
            .bounding_box()
            .center
        )
        body_P_center = np.array(
            [float(center.x), float(center.y), float(center.z), 1.0]
        )
        return (root_T_body @ body_P_center)[:3]

    def free_graspable_bodies(self) -> List[Body]:
        """
        :return: The bodies of the world's graspable objects that stand free under the
            world's root.
        """
        return [
            graspable.root
            for graspable in self.world.get_semantic_annotations_by_type(semantic_annotation_type=IsGraspable)
            if isinstance(graspable.root.parent_connection, Connection6DoF)
            and graspable.root.parent_connection.parent is self.world.root
            and graspable.root.has_collision()
        ]

    @staticmethod
    def stands_open(end_effector: EndEffector) -> bool:
        """
        :param end_effector: A gripper.
        :return: Whether its fingers closed less than :data:`CLOSED_SHARE` of the way
            from its open to its closed state; False for a gripper declaring neither.
        """
        if not (
            end_effector.has_joint_state_of_type(state_type=GripperState.OPEN)
            and end_effector.has_joint_state_of_type(state_type=GripperState.CLOSE)
        ):
            return False
        opened = end_effector.get_joint_state_by_type(state_type=GripperState.OPEN)
        closed = dict(
            zip(
                end_effector.get_joint_state_by_type(state_type=GripperState.CLOSE).connections,
                end_effector.get_joint_state_by_type(state_type=GripperState.CLOSE).target_values,
            )
        )
        for connection, open_position in zip(opened.connections, opened.target_values):
            span = closed.get(connection, open_position) - open_position
            if span == 0:
                continue
            if (float(connection.position) - open_position) / span >= CLOSED_SHARE:
                return False
        return True

    def hold(self, held: Mapping[str, str]) -> None:
        """
        Hang each object from the tool frame holding it, where it stands, as a pick
        leaves it in a run without physics.

        :param held: The name of each held object by the full name of its tool frame.
        """
        for object_name, tool_frame in held.items():
            self.world.move_branch(
                branch_root=self.world.get_body_by_name(name=object_name),
                new_parent=self.world.get_body_by_name(name=tool_frame),
            )

    def let_friction_hold(self) -> None:
        """
        Put every graspable object hanging from a gripper back under the world's root
        where it stands, as a physics run leaves an object it picked up: free, so the
        fingers hold it by friction and let go of it when they open.
        """
        graspable_bodies = {
            graspable.root
            for graspable in self.world.get_semantic_annotations_by_type(semantic_annotation_type=IsGraspable)
        }
        for end_effector in self.world.get_semantic_annotations_by_type(semantic_annotation_type=EndEffector):
            for body in end_effector.held_bodies:
                if body in graspable_bodies:
                    self.world.move_branch(branch_root=body, new_parent=self.world.root)

    def gripping_joint_states(self) -> List[JointState]:
        """
        :return: The closed state of every gripper holding an object between its
            fingers. Commanded when the physics starts, the fingers press on the object
            until they meet it; a finger's servo started where the finger stands would
            hold the object without pressing and let it slip out.
        """
        return [
            end_effector.get_joint_state_by_type(state_type=GripperState.CLOSE)
            for end_effector in self.world.get_semantic_annotations_by_type(semantic_annotation_type=EndEffector)
            if end_effector.has_joint_state_of_type(state_type=GripperState.CLOSE)
            and self.between_the_fingers(end_effector)
        ]


@dataclass
class AllowCollisionBetweenGrippersAndWhatTheyHoldByFriction(AllowCollisionRule):
    """
    Allows collisions between every gripper and the objects it holds by friction, see
    :meth:`HeldObjects.between_the_fingers`, since holding an object means touching
    it: the counterpart, in a physics run, of
    :class:`~semantic_digital_twin.collision_checking.collision_rules.AllowCollisionBetweenEndEffectorsAndHeldBodies`,
    which covers an object hanging from a gripper, as a run without physics leaves it.
    An object held stays checked against the rest of the robot and the world.

    Read anew every time the collision matrix is updated, since what a gripper holds
    changes with the world's state rather than its model: as an action putting its
    collision rules in force or taking them out of force starts or ends, such as the
    pick that closed the gripper on the object, or the place that opened it.
    """

    def update(self, world: World) -> None:
        self.allowed_collision_pairs = set()
        self.allowed_collision_bodies = set()
        self._update(world)
        self._last_world_model_version = world._model_manager.version

    def _update(self, world: World) -> None:
        held = HeldObjects(world)
        self.allowed_collision_pairs = {
            CollisionCheck.create_for_bodies_with_collision(body_a=held_body, body_b=gripper_body)
            for end_effector in world.get_semantic_annotations_by_type(semantic_annotation_type=EndEffector)
            for body in held.between_the_fingers(end_effector)
            for held_body in ObjectBodies(body).with_collision()
            for gripper_body in end_effector.bodies_with_collision
            if gripper_body is not held_body
        }

    @classmethod
    def put_in_force(cls, world: World) -> None:
        """
        Let the grippers of the world touch what they hold by friction from now on,
        unless they already may.

        :param world: The world a physics run performs its plans in.
        """
        manager = world.collision_manager
        if any(isinstance(rule, cls) for rule in manager.ignore_collision_rules):
            return
        manager.ignore_collision_rules.append(cls())
        manager.update_collision_matrix()
