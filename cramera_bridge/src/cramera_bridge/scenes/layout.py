"""
The bodies of an environment a person may stand elsewhere: each fixed to its parent, so
moving one means fixing it at another pose, and what it touches there.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy

from cramera_bridge.exceptions import UnknownLayoutBody, UnmovableLayoutBody
from cramera_bridge.geometry import NumericPose
from cramera_protocol.environment_layout import EnvironmentLayout, Support
from cramera_protocol.geometry import FloorRectangle, Pose
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix3Dimensional
from semantic_digital_twin.collision_checking.collision_matrix import (
    CollisionCheck,
    CollisionMatrix,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.world_entity import Body

# %% bodies


@dataclass(frozen=True, kw_only=True)
class EnvironmentBody:
    """
    A body of an environment fixed to its parent, which a layout may fix elsewhere.
    """

    world: World
    """
    The world holding the body.
    """

    body: Body
    """
    The body.
    """

    @classmethod
    def from_name(
        cls, *, world: World, bodies: dict[str, Body], name: str
    ) -> EnvironmentBody:
        """
        :param world: The world holding the environment.
        :param bodies: The environment's bodies by link name.
        :param name: A body's link name.
        :return: The body.
        :raises UnknownLayoutBody: When the environment has no body of that name.
        :raises UnmovableLayoutBody: When the body is not fixed to its parent.
        """
        body = bodies.get(name)
        if body is None:
            raise UnknownLayoutBody(name)
        if not isinstance(body.parent_connection, FixedConnection):
            raise UnmovableLayoutBody(name)
        return cls(world=world, body=body)

    def world_pose(self) -> Pose:
        """
        :return: Where the body's frame stands, in world coordinates.
        """
        return NumericPose.of_entity(self.world, self.body).published()

    def place(self, pose: Pose) -> None:
        """
        Fix the body to its parent so that its frame stands at the pose.

        :param pose: The pose of the body's frame in world coordinates.
        """
        connection = self.body.parent_connection
        parent = connection.parent
        world_T_parent = self.world.compute_forward_kinematics_np(
            root=self.world.root, tip=parent
        )
        world_T_body = HomogeneousTransformationMatrix3Dimensional.from_xyz_quaternion(
            pos_x=pose.x, pos_y=pose.y, pos_z=pose.z, quat_x=pose.qx, quat_y=pose.qy, quat_z=pose.qz, quat_w=pose.qw
        ).to_np()
        connection_T_body = connection.connection_T_child_expression.to_np()
        parent_T_connection = (
            numpy.linalg.inv(world_T_parent)
            @ world_T_body
            @ numpy.linalg.inv(connection_T_body)
        )
        with self.world.modify_world():
            self.world.remove_connection(connection=connection)
            self.world.add_connection(
                connection=FixedConnection(
                    parent=parent,
                    child=self.body,
                    name=connection.name,
                    parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional(
                        parent_T_connection, reference_frame=parent
                    ),
                    connection_T_child_expression=connection.connection_T_child_expression,
                )
            )

    def support(self) -> Support | None:
        """
        :return: The rectangle the body's collision geometry covers where it stands now
            and the height of its top, or None for a body without collision geometry.
        """
        if not self.body.has_collision():
            return None
        box = self.body.collision.bounding_box_collection_in_frame(
            reference_frame=self.world.root
        ).bounding_box()
        return Support(
            area=FloorRectangle(
                min_x=float(box.min_x),
                max_x=float(box.max_x),
                min_y=float(box.min_y),
                max_y=float(box.max_y),
            ),
            top=float(box.max_z),
        )

    def touched_bodies(self) -> set[Body]:
        """
        :return: The bodies of the world, its own branch left out, whose collision
            geometry touches or overlaps the body's where it stands now.
        """
        if not self.body.has_collision():
            return set()
        own = set(self.world.get_kinematic_structure_entities_of_branch(root=self.body))
        checks = {
            CollisionCheck.create_and_validate(body_a=self.body, body_b=other, distance=0.0)
            for other in self.world.bodies
            if other not in own and other.has_collision()
        }
        detector = self.world.collision_manager.collision_detector
        result = detector.check_collisions(collision_matrix=CollisionMatrix(collision_checks=checks))
        return {
            contact.body_b if contact.body_a is self.body else contact.body_a
            for contact in result.contacts
            if contact.distance <= 0.0
        }


# %% layouts


@dataclass(frozen=True, kw_only=True)
class LayoutPlacement:
    """
    Stands the bodies of an environment where a layout moved them.
    """

    layout: EnvironmentLayout
    """
    Where the bodies were moved.
    """

    def apply(self, *, world: World, bodies: dict[str, Body]) -> None:
        """
        :param world: The world holding the environment.
        :param bodies: The environment's bodies by link name.
        :raises UnknownLayoutBody: When the layout names a body the environment lacks.
        :raises UnmovableLayoutBody: When it names a body not fixed to its parent.
        """
        for placed in self.layout.bodies:
            EnvironmentBody.from_name(
                world=world, bodies=bodies, name=placed.body
            ).place(placed.pose)
