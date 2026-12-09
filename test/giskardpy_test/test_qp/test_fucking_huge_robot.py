"""
Tests of reaching a goal with robots whose links are very short or very long.
"""

from __future__ import annotations

from copy import deepcopy

from cramph.composites import Sequence
from giskardpy.motion_statechart.graph_node import EndMotion
from giskardpy.motion_statechart.monitors.overwrite_state_monitors import (
    SetSeedConfiguration,
)
from cramph.statechart import Statechart
from giskardpy.motion_statechart.tasks.cartesian_tasks import (
    CartesianPosition,
)
from giskardpy.qp.qp_controller_config import QPControllerConfig
from semantic_digital_twin.datastructures.joint_state import JointState
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from krrood_spatial_math.spatial_types import Point3Dimensional
from krrood_spatial_math.spatial_types import (
    Vector3Dimensional,
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import ScrewAxisConnection
from semantic_digital_twin.world_description.degree_of_freedom import (
    DegreeOfFreedomLimits,
)
from semantic_digital_twin.world_description.geometry import Cylinder, Sphere
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import (
    Body,
)
from giskardpy.motion_control import MotionControl
from cramph.context import StatechartContext
from cramph.executor import StatechartExecutor
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain


def robot_factory(fucking_huge_link_length: float, vel_limit: float) -> World:
    fucking_huge_cylinder = ShapeCollection(
        shapes=[
            Cylinder(
                width=fucking_huge_link_length / 10,
                height=fucking_huge_link_length,
                origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    z=-(fucking_huge_link_length / 2)
                ),
            )
        ]
    )
    fucking_huge_sphere = ShapeCollection(
        shapes=[
            Sphere(
                radius=fucking_huge_link_length / 18,
            )
        ]
    )
    dof_limits = DegreeOfFreedomLimits.from_position_range_and_speed(
        maximum_speed=vel_limit
    )
    world = World()
    with world.modify_world():
        # %% joint1
        root = Body(name=PrefixedName(name="map"))
        link1 = Body(
            name=PrefixedName(name="link1"),
            collision=deepcopy(fucking_huge_sphere),
            visual=deepcopy(fucking_huge_sphere),
        )
        world.add_connection(
            connection=ScrewAxisConnection.create_with_dofs(
                screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                    axis=Vector3Dimensional.Z()
                ),
                world=world,
                parent=root,
                child=link1,
                dof_limits=dof_limits,
            )
        )

        # %% joint2
        link2 = Body(
            name=PrefixedName(name="link2"),
            collision=deepcopy(fucking_huge_cylinder),
            visual=deepcopy(fucking_huge_cylinder),
        )
        world.add_connection(
            connection=ScrewAxisConnection.create_with_dofs(
                screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                    axis=Vector3Dimensional.X()
                ),
                world=world,
                parent=link1,
                child=link2,
                dof_limits=dof_limits,
                connection_T_child_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    z=fucking_huge_link_length,
                ),
            )
        )

        # %% joint3
        link3 = Body(
            name=PrefixedName(name="link3"),
            collision=deepcopy(fucking_huge_cylinder),
            visual=deepcopy(fucking_huge_cylinder),
        )
        world.add_connection(
            connection=ScrewAxisConnection.create_with_dofs(
                screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                    axis=Vector3Dimensional.X()
                ),
                world=world,
                parent=link2,
                child=link3,
                dof_limits=dof_limits,
                connection_T_child_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    z=fucking_huge_link_length,
                ),
            )
        )

        # %% joint4
        link4 = Body(
            name=PrefixedName(name="link4"),
            collision=deepcopy(fucking_huge_sphere),
            visual=deepcopy(fucking_huge_sphere),
        )
        world.add_connection(
            connection=ScrewAxisConnection.create_with_dofs(
                screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                    axis=Vector3Dimensional.Z()
                ),
                world=world,
                parent=link3,
                child=link4,
                dof_limits=dof_limits,
            )
        )

        # %% joint5
        link5 = Body(
            name=PrefixedName(name="link5"),
            collision=deepcopy(fucking_huge_sphere),
            visual=deepcopy(fucking_huge_sphere),
        )
        world.add_connection(
            connection=ScrewAxisConnection.create_with_dofs(
                screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                    axis=Vector3Dimensional.X()
                ),
                world=world,
                parent=link4,
                child=link5,
                dof_limits=dof_limits,
            )
        )

        # %% joint6
        eef = Body(
            name=PrefixedName(name="eef"),
            collision=deepcopy(fucking_huge_sphere),
            visual=deepcopy(fucking_huge_sphere),
        )
        world.add_connection(
            connection=ScrewAxisConnection.create_with_dofs(
                screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                    axis=Vector3Dimensional.Y()
                ),
                world=world,
                parent=link5,
                child=eef,
                dof_limits=dof_limits,
            )
        )
    return world


def execute(link_length: float, vel_limit: float):
    """
    Move the tip of a robot built with links of link_length to a goal and run the motion
    to its end.

    :param link_length: How long each link of the robot is, in meters.
    :param vel_limit: The velocity limit of each joint.
    """
    fucking_huge_robot = robot_factory(
        fucking_huge_link_length=link_length, vel_limit=vel_limit
    )
    executor = StatechartExecutor(
        context=StatechartContext(world=fucking_huge_robot),
        extensions=[
            MotionControl(
                qp_controller_config=QPControllerConfig(
                    target_frequency=100,
                    prediction_horizon=50,
                )
            )
        ],
    )
    statechart = Statechart(context=executor.context)
    goal = 1
    eef = fucking_huge_robot.get_kinematic_structure_entity_by_name(name="eef")

    statechart.add_node(
        node=(
            node1 := Sequence(
                nodes=[
                    SetSeedConfiguration(
                        seed_configuration=JointState.from_str_dict(
                            mapping={
                                "map_T_link1": goal,
                                "link1_T_link2": goal,
                                "link2_T_link3": goal,
                                "link3_T_link4": goal,
                                "link4_T_link5": goal,
                                "link5_T_eef": goal,
                            },
                            world=fucking_huge_robot,
                        )
                    ),
                    CartesianPosition(
                        kinematic_chain=KinematicChain(
                            root=fucking_huge_robot.root, tip=eef
                        ),
                        goal_point=Point3Dimensional(
                            y=-link_length, reference_frame=eef
                        ),
                        cruise_velocity=0.2 * link_length,
                    ),
                ]
            )
        )
    )
    statechart.add_node(node=EndMotion.when_true(node=node1))

    executor.compile(statechart=statechart)

    executor.tick_until_end(timeout=10_000)


def test_cart_goal01():
    execute(0.1, 0.1)


def test_cart_goal1():
    execute(1.0, 0.1)


def test_cart_goal1000(rclpy_node):
    execute(1000.0, 0.1)
