"""
The containers, scene and controller settings the pouring tests share.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from cramph.context import StatechartContext
from cramph.executor import StatechartExecutor
from cramph.statechart import Statechart
from giskardpy.motion_control import MotionControl
from giskardpy.motion_statechart.graph_node import EndMotion
from giskardpy.motion_statechart.tasks.cartesian_tasks import CartesianPose
from giskardpy.qp.qp_controller_config import QPControllerConfig
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Pose3Dimensional,
)
from semantic_digital_twin.datastructures.joint_state import JointState
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.semantic_annotations.mixins import HasFillLevel
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    Connection6DoF,
    FixedConnection,
)
from semantic_digital_twin.world_description.geometry import Mesh
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

# %% shared scene and controller settings


@dataclass(eq=False, kw_only=True)
class PourableContainer(HasFillLevel):
    """
    A container that can be poured from and into.
    """


@dataclass(kw_only=True)
class PouringSetup:
    """
    The scene and controller settings the pouring tests share.
    """

    cup_mesh_path: str = "package://iai_objects/objects/jeroen_cup.stl"
    """
    The mesh of the Jeroen cup the robot pours with.
    """

    table_surface_height: float = 0.9
    """
    Height of the table surface in the world, in metres.
    """

    target_frequency: int = 80
    """
    Control frequency the QP runs at, in Hz.
    """

    timeout: int = 4000
    """
    Most control cycles a pour may take in simulation.
    """

    carry_height: float = 0.3
    """
    Height of the left tool above the table when a pour starts, in metres.
    """

    carry_side: float = 0.2
    """
    Sideways position of the left tool in the world when a pour starts, in metres.
    """

    pre_tilt: float = 0.1
    """
    Tilt the held cup starts a pour at, in radians.
    """

    def controller_config(self) -> QPControllerConfig:
        """
        :return: A controller configuration running the QP at
            :attr:`target_frequency`, its horizon derived from the braking time.
        """
        return QPControllerConfig(target_frequency=self.target_frequency)

    def executor(self, *, world: World) -> StatechartExecutor:
        """
        :param world: The world the motion runs in.
        :return: An executor ticking a motion statechart with
            :meth:`controller_config`.
        """
        return StatechartExecutor(
            context=StatechartContext(world=world),
            extensions=[MotionControl(qp_controller_config=self.controller_config())],
        )

    def cup_body(self, *, name: str) -> Body:
        """
        :param name: The name of the body.
        :return: A body with the Jeroen cup mesh as geometry.
        """
        mesh = Mesh(
            origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(),
            filename=self.cup_mesh_path,
        )
        return Body.from_shape_collection(
            shape_collection=ShapeCollection(shapes=[mesh]),
            name=PrefixedName(name=name),
        )

    def move_left_tool_upright(self, *, world: World, left_tool_frame: Body) -> None:
        """
        Move Tracy's left tool to the upright carry pose above the table.

        :param world: The world holding Tracy.
        :param left_tool_frame: Tracy's left tool frame.
        """
        upright_pose = Pose3Dimensional.from_xyz_quaternion(
            pos_x=1,
            pos_y=self.carry_side,
            pos_z=self.table_surface_height + self.carry_height,
            quat_z=0.5,
            quat_x=0.5,
            quat_y=0.5,
            quat_w=0.5,
            reference_frame=world.root,
        )
        executor = StatechartExecutor(
            context=StatechartContext(world=world), extensions=[MotionControl()]
        )
        statechart = Statechart(context=executor.context)
        cartesian_task = CartesianPose(
            kinematic_chain=KinematicChain(root=world.root, tip=left_tool_frame),
            goal_pose=upright_pose,
        )
        statechart.add_node(node=cartesian_task)
        statechart.add_node(node=EndMotion.when_true(node=cartesian_task))
        executor.compile(statechart=statechart)
        executor.tick_until_end(timeout=self.timeout)

    def annotate_cup(
        self, *, world: World, body: Body, initial_fill: float
    ) -> PourableContainer:
        """
        :param world: The world holding `body`.
        :param body: The cup's body.
        :param initial_fill: The cup's normalized fill level.
        :return: A container annotation on `body` with a fill level.
        """
        cup = PourableContainer(name=body.name, root=body)
        with world.modify_world():
            world.add_semantic_annotation(semantic_annotation=cup)
        cup.initialize_fill_level(initial_fill=initial_fill, outflow_rate_constant=1.0)
        return cup

    def grasp_cup(
        self, *, world: World, left_tool_frame: Body, name: str
    ) -> PourableContainer:
        """
        :param world: The world holding Tracy.
        :param left_tool_frame: Tracy's left tool frame, which holds the cup.
        :param name: The name of the cup.
        :return: A full Jeroen cup fixed to the left tool, held at its bottom.
        """
        cup_body = self.cup_body(name=name)
        with world.modify_world():
            world.add_body(body=cup_body)
            world.add_connection(
                connection=FixedConnection.create_with_dofs(
                    world=world,
                    parent=left_tool_frame,
                    child=cup_body,
                    name=PrefixedName(name=f"l_gripper_T_{name}"),
                    parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        roll=-math.pi / 2.0
                    ),
                )
            )
        return self.annotate_cup(world=world, body=cup_body, initial_fill=1.0)

    def place_receiving_cup(self, *, world: World) -> PourableContainer:
        """
        :param world: The world holding the table.
        :return: An empty Jeroen cup on the table in front of Tracy.
        """
        cup_body = self.cup_body(name="receiving_cup")
        with world.modify_world():
            world.add_body(body=cup_body)
            world.add_connection(
                connection=Connection6DoF.create_with_dofs(
                    world=world,
                    parent=world.root,
                    child=cup_body,
                    name=PrefixedName(name="table_T_receiving_cup"),
                    parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        x=1.0, y=0.1, z=self.table_surface_height
                    ),
                )
            )
        return self.annotate_cup(world=world, body=cup_body, initial_fill=0.0)

    def pre_tilt_left_wrist(self, *, world: World) -> None:
        """
        Turn Tracy's left wrist by :attr:`pre_tilt`.

        :param world: The world holding Tracy.
        """
        left_wrist_joint = world.get_connection_by_name(name="left_wrist_3_joint")
        JointState.from_mapping(
            mapping={left_wrist_joint: left_wrist_joint.position + self.pre_tilt}
        ).apply_to(world=world)
