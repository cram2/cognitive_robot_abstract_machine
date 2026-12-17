"""
Tasks keeping a robot that stands on its legs balanced while its upper body moves.

.. note:: Only a run whose physics walks a base on legs all the time, see
    :attr:`~semantic_digital_twin.robots.walking.PhysicalBaseMode.WALKING`, adds them:
    kinematic validation, a base held once it walked and a robot on wheels never do.
    They keep a standing robot upright but do not make it stack objects reliably.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import reduce

import krrood.symbolic_math.symbolic_math as sm
from cramph.data_types import ObservationStateValue
from giskardpy.motion_statechart.forward_kinematics_binding import (
    ForwardKinematicsBinding,
)
from giskardpy.motion_statechart.graph_node import MotionNodeArtifacts, Task
from giskardpy.motion_statechart.weights import DefaultWeights, VelocityScale
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.walking import StandingBalance
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain
from semantic_digital_twin.world_description.world_entity import (
    Body,
    KinematicStructureEntity,
)

# %% the floor plan the balance is kept in


@dataclass(kw_only=True)
class FloorPlanBetweenTheFeet:
    """
    Coordinates across the floor, seen from above: along and across the way a robot
    faces, measured from the point midway between its feet.
    """

    origin: Point3Dimensional
    """
    The point midway between the feet, in the world's root frame.
    """

    forward: tuple[sm.Scalar, sm.Scalar]
    """
    The horizontal unit vector the robot faces along, in the world's root frame.
    """

    def coordinates(self, *, point: Point3Dimensional) -> tuple[sm.Scalar, sm.Scalar]:
        """
        :param point: A point in the world's root frame.
        :return: How far the point lies ahead of and to the left of :attr:`origin`.
        """
        x, y = point.x - self.origin.x, point.y - self.origin.y
        cos, sin = self.forward
        return cos * x + sin * y, cos * y - sin * x


# %% the task


@dataclass(eq=False, repr=False, kw_only=True)
class CenterOfMassOverTheFeet(Task):
    """
    Keeps the center of mass of a robot standing on its feet above the box around both
    of them, seen from above, bounding how fast it moves as :attr:`balance` says; an
    invariant that observes nothing and is always true.

    .. note:: Added only where the physics walks a base on legs all the time, see
        :attr:`~semantic_digital_twin.robots.walking.PhysicalBaseMode.WALKING`.
    """

    robot_root: KinematicStructureEntity
    """
    The root of the robot, whose branch is weighed, a held object included.
    """

    feet: list[Body]
    """
    The bodies the robot stands on.
    """

    balance: StandingBalance
    """
    How far inside the box the center of mass stays, and how gently it moves.
    """

    weight: float = DefaultWeights.WEIGHT_ABOVE_COLLISION_AVOIDANCE
    """
    Task priority relative to other tasks.

    Above collision avoidance by default, because a robot that falls over avoids
    nothing.
    """

    _root_pose: ForwardKinematicsBinding = field(init=False, repr=False)
    """
    The pose of :attr:`robot_root` in the world, measured anew at every tick, so that
    only the joints of the robot move its center of mass over its feet, not its base.
    """

    def set_up(self) -> None:
        """
        Bind the pose of the robot's root.
        """
        super().set_up()
        self._root_pose = ForwardKinematicsBinding(
            name=PrefixedName(name="root_pose", prefix=str(self.name)),
            kinematic_chain=KinematicChain(
                root=self.context.world.root, tip=self.robot_root
            ),
            float_variable_data=self.context.float_variable_data,
        )
        self._root_pose.bind(world=self.context.world)

    def on_start(self) -> None:
        """
        Measures the pose of :attr:`robot_root` anew, see :meth:`Task.on_start`.
        """
        self._root_pose.bind(world=self.context.world)

    def on_tick(self) -> ObservationStateValue | None:
        """
        Measures the pose of :attr:`robot_root` anew and observes nothing, see
        :meth:`Task.on_tick`.
        """
        self._root_pose.bind(world=self.context.world)
        return None

    def build_artifacts(self) -> MotionNodeArtifacts:
        """
        Constrain the center of mass, along and across the way the robot faces, to the
        box around the feet shrunk by the margin, and its velocity and acceleration to
        the limits.
        """
        artifacts = MotionNodeArtifacts()
        floor_plan = self._floor_plan()
        world = self.context.world
        center_of_mass = floor_plan.coordinates(
            point=self._root_pose.root_T_tip.dot(
                other=world.compose_center_of_mass_expression(
                    branch_root=self.robot_root, reference_frame=self.robot_root
                )
            )
        )
        corners = [
            floor_plan.coordinates(point=corner)
            for corner in self._corners_of_the_feet()
        ]
        for axis, direction in enumerate(("forward", "sideways")):
            lowest = reduce(sm.min, [corner[axis] for corner in corners])
            highest = reduce(sm.max, [corner[axis] for corner in corners])
            self._keep_within(
                artifacts=artifacts,
                coordinate=center_of_mass[axis],
                lowest=lowest + self.balance.support_margin,
                highest=highest - self.balance.support_margin,
                name=direction,
            )
        artifacts.observation = sm.Scalar.const_true()
        return artifacts

    def _floor_plan(self) -> FloorPlanBetweenTheFeet:
        """
        :return: The floor plan measured from midway between the feet, facing the way
            :attr:`robot_root` faces.
        """
        world = self.context.world
        feet = [self._world_T_body(body=foot).position for foot in self.feet]
        origin = Point3Dimensional(
            *(sum(foot[axis] for foot in feet) / len(feet) for axis in range(3)),
            reference_frame=world.root,
        )
        facing = self._root_pose.root_T_tip.rotation_matrix.x_vector()
        length = sm.sqrt(facing.x**2 + facing.y**2)
        return FloorPlanBetweenTheFeet(
            origin=origin, forward=(facing.x / length, facing.y / length)
        )

    def _world_T_body(
        self, *, body: Body
    ) -> HomogeneousTransformationMatrix3Dimensional:
        """
        :return: The pose of `body` in the world, moved by the robot's joints only.
        """
        return self._root_pose.root_T_tip.dot(
            other=self.context.world.compose_forward_kinematics_expression(
                root=self.robot_root, tip=body
            )
        )

    def _corners_of_the_feet(self) -> list[Point3Dimensional]:
        """
        :return: The corners of the box around each foot's collision shapes, in the
            world's root frame.
        """
        return [
            self._world_T_body(body=foot).dot(other=corner)
            for foot in self.feet
            for corner in foot.collision.bounding_box_collection_in_frame(
                reference_frame=foot
            )
            .bounding_box()
            .get_points()
        ]

    def _keep_within(
        self,
        *,
        artifacts: MotionNodeArtifacts,
        coordinate: sm.Scalar,
        lowest: sm.Scalar,
        highest: sm.Scalar,
        name: str,
    ) -> None:
        """
        Keep `coordinate` between `lowest` and `highest`, and its velocity and
        acceleration within :attr:`balance`'s limits.
        """
        speed = self.balance.maximal_center_of_mass_speed
        acceleration = self.balance.maximal_center_of_mass_acceleration
        artifacts.constraints.add_inequality_constraint(
            task_expression=coordinate,
            lower_error=lowest - coordinate,
            upper_error=highest - coordinate,
            cruise_velocity=speed,
            velocity_scale=VelocityScale.TRANSLATION,
            quadratic_weight=self.weight,
            name=f"{name}/position",
        )
        artifacts.constraints.add_velocity_constraint(
            lower_velocity_limit=-speed,
            upper_velocity_limit=speed,
            task_expression=coordinate,
            velocity_scale=VelocityScale.TRANSLATION,
            quadratic_weight=self.weight,
            name=f"{name}/velocity",
        )
        artifacts.constraints.add_acceleration_constraint(
            lower_acceleration_limit=-acceleration,
            upper_acceleration_limit=acceleration,
            task_expression=coordinate,
            velocity_scale=VelocityScale.TRANSLATION,
            quadratic_weight=self.weight,
            name=f"{name}/acceleration",
        )
