"""
Tests of inserting a held cylinder into a hole.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np

from cramph.composites import Sequence
from cramph.context import StatechartContext
from cramph.executor import StatechartExecutor
from cramph.statechart import Statechart
from giskardpy.motion_control import MotionControl
from giskardpy.motion_statechart.tasks.cylinder_insertion import InsertCylinder
from giskardpy.motion_statechart.graph_node import EndMotion
from giskardpy.motion_statechart.tasks.joint_tasks import JointPositionList
from semantic_digital_twin.datastructures.definitions import GripperState
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.tracy import Tracy
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
    Vector3Dimensional,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    FixedConnection,
)
from semantic_digital_twin.world_description.geometry import Cylinder
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

# %% inserting a cylinder


def test_insert_cylinder_with_tracy(tracy_world: World) -> None:
    """
    Tracy inserts the cylinder it holds into a hole: the cylinder's bottom ends at the
    hole, its axis pointing straight down.
    """
    world = deepcopy(tracy_world)
    robot = world.get_semantic_annotations_by_type(semantic_annotation_type=Tracy)[0]
    tool_frame = world.get_body_by_name(name="r_gripper_tool_frame")
    hole_point = Point3Dimensional(0.8, -0.3, 0.88, reference_frame=world.root)
    cylinder_height = 0.1

    with world.modify_world():
        cylinder = Body(
            name=PrefixedName(name="cylinder"),
            visual=ShapeCollection(
                shapes=[Cylinder(width=0.04, height=cylinder_height)]
            ),
        )
        world.add_connection(
            connection=FixedConnection.create_with_dofs(
                world=world,
                parent=tool_frame,
                child=cylinder,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=0.0, y=0.0, z=0.02, reference_frame=tool_frame
                ),
            )
        )
        hole = Body(
            name=PrefixedName(name="hole"),
            visual=ShapeCollection(shapes=[Cylinder(width=0.06, height=0.01)]),
        )
        world.add_connection(
            connection=FixedConnection.create_with_dofs(
                world=world,
                parent=world.root,
                child=hole,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_point_rotation_matrix(
                    point=hole_point, reference_frame=world.root
                ),
            )
        )

    executor = StatechartExecutor(
        context=StatechartContext(world=world), extensions=[MotionControl()]
    )
    statechart = Statechart(context=executor.context)
    goal = InsertCylinder(
        tip_link=cylinder,
        tip_P_tool=Point3Dimensional(
            0.0, 0.0, cylinder_height / 2, reference_frame=cylinder
        ),
        tip_V_axis=Vector3Dimensional(0.0, 0.0, -1.0, reference_frame=cylinder),
        hole_normal=Vector3Dimensional(0.0, 0.0, 1.0, reference_frame=world.root),
        hole_point=hole_point,
        pre_grasp_height=0.1,
    )
    close_gripper = JointPositionList(
        goal_state=robot.right_arm.end_effector.get_joint_state_by_type(
            state_type=GripperState.CLOSE
        )
    )
    statechart.add_node(node=(sequence := Sequence(nodes=[close_gripper, goal])))
    statechart.add_node(node=EndMotion.when_true(node=sequence))

    executor.compile(statechart=statechart)
    executor.tick_until_end(timeout=3000)

    root_T_cylinder = world.compute_forward_kinematics(root=world.root, tip=cylinder)
    root_V_axis = root_T_cylinder.rotation_matrix.z_vector()
    root_P_bottom = root_T_cylinder.position + root_V_axis * (cylinder_height / 2)
    assert np.allclose(root_P_bottom, hole_point, atol=0.02)
    assert np.allclose(root_V_axis, Vector3Dimensional(0.0, 0.0, -1.0), atol=0.02)
