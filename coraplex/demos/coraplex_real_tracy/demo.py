"""
Tracy picks up gelatin boxes and places them, on the real robot through Giskard or in a
simulated world.
"""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time

import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor

from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from coraplex.robot_plans.actions.core.placing import PlaceAction
from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from semantic_digital_twin.adapters.ros.visualization.viz_marker import (
    VizMarkerPublisher,
)
from semantic_digital_twin.adapters.ros.world_fetcher import join_shared_world
from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.robots.tracy import Tracy
from semantic_digital_twin.semantic_annotations.semantic_annotations import GelatinBox
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Pose3Dimensional,
)
from semantic_digital_twin.world_description.connections import (
    FixedConnection,
)
from semantic_digital_twin.world_description.geometry import (
    Box,
    Scale,
)
from krrood_image.color import Color
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body
from coraplex.plans.context_extensions import RobotAccess
from cramph.context import StatechartContext
from coraplex.plans.executors import (
    PlanExecutor,
    RealRobotPlanExecutor,
    KinematicallySimulatedPlanExecutor,
)
from coraplex.robot_plans.plan_transformations import (
    CloseFingersToObjectWidth,
    DetectWithRoboKudo,
)
from coraplex.robotiq_grippers import DriveRobotiqGrippersThroughTheirActionServers
from cramph.statechart import Statechart
from cramph.composites import Sequence
from giskardpy.middleware.ros2.scripts.iai_robots.tracy.launch_files import (
    TracyGiskardLaunchFile,
)

giskard_launch_file = TracyGiskardLaunchFile.STANDALONE

giskard_process = subprocess.Popen(
    ["ros2", "launch", "giskardpy_ros", giskard_launch_file],
    start_new_session=True,
)

time.sleep(8)  # Wait for the launch file to start

controls_real_robot = True

print("Init ROS")
rclpy.init()
node = rclpy.create_node("tracy_demo_node")

executor = MultiThreadedExecutor()
executor.add_node(node)

thread = threading.Thread(target=executor.spin, daemon=True, name="rclpy-executor")
thread.start()

if controls_real_robot:
    # 300s matches giskardpy's own client (giskardpy/middleware/ros2/giskard_client_executor.py), which waits
    # this long for the same race: this demo's giskard/world-fetcher server is still parsing the URDF
    # and starting up when the client's default 10s budget would otherwise expire.
    world = join_shared_world(node=node, timeout_seconds=300)
else:
    world = URDFParser.from_file(file_path=Tracy.get_ros_file_path()).create_world()
    Tracy.from_world(world=world)
    VizMarkerPublisher(_world=world, node=node)

print("Setup World")
tracy = world.get_semantic_annotations_by_type(semantic_annotation_type=Tracy)[0]
# Narrower than the 85 mm Tracy's grippers open, so the fingers can close on a box.
box_edge = 0.06
box_scale = Scale(x=box_edge, y=box_edge, z=box_edge)
table_top_z = tracy.table.top_z
# Setup cubes
with world.modify_world():
    box1 = Body(
        name=PrefixedName(name="Box1"),
        collision=ShapeCollection(shapes=[Box(scale=box_scale)]),
        visual=ShapeCollection(
            shapes=[
                Box(
                    scale=box_scale,
                    color=Color.from_red_green_blue(red=1, green=0, blue=0),
                )
            ]
        ),
    )

    box2 = Body(
        name=PrefixedName(name="Box2"),
        collision=ShapeCollection(shapes=[Box(scale=box_scale)]),
        visual=ShapeCollection(
            shapes=[
                Box(
                    scale=box_scale,
                    color=Color.from_red_green_blue(red=0, green=1, blue=0),
                )
            ]
        ),
    )

    box3 = Body(
        name=PrefixedName(name="Box3"),
        collision=ShapeCollection(shapes=[Box(scale=box_scale)]),
        visual=ShapeCollection(
            shapes=[
                Box(
                    scale=box_scale,
                    color=Color.from_red_green_blue(red=0, green=0, blue=1),
                )
            ]
        ),
    )

    world.add_kinematic_structure_entity(kinematic_structure_entity=box1)
    world.add_kinematic_structure_entity(kinematic_structure_entity=box2)
    world.add_kinematic_structure_entity(kinematic_structure_entity=box3)

    # The boxes are annotated as gelatin boxes only so that the plan has an annotation
    # offering grasps to name them by; any graspable kind of object would do.
    box2_annotation = GelatinBox(root=box2)
    box3_annotation = GelatinBox(root=box3)
    world.add_semantic_annotations(
        semantic_annotations=[box2_annotation, box3_annotation]
    )

    world.add_connection(
        connection=FixedConnection.create_with_dofs(
            parent=world.root,
            child=box1,
            world=world,
            parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=0.8, y=0.0, z=table_top_z + box_edge / 2
            ),
        )
    )

    world.add_connection(
        connection=FixedConnection.create_with_dofs(
            parent=world.root,
            child=box2,
            world=world,
            parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=0.8, y=0.25, z=table_top_z + box_edge / 2
            ),
        )
    )

    world.add_connection(
        connection=FixedConnection.create_with_dofs(
            parent=world.root,
            child=box3,
            world=world,
            parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=0.8, y=-0.25, z=table_top_z + box_edge / 2
            ),
        )
    )

# The executor needs the ROS node to reach the real robot
context = StatechartContext.with_extensions(
    world=world, extensions=[RobotAccess(robot=tracy)]
)
executor: PlanExecutor
if controls_real_robot:
    real_robot_plan_adaptations = [CloseFingersToObjectWidth(), DetectWithRoboKudo()]
    # Nothing serves the gripper actions while giskard simulates Tracy.
    if giskard_launch_file is not TracyGiskardLaunchFile.STANDALONE:
        real_robot_plan_adaptations.insert(
            0, DriveRobotiqGrippersThroughTheirActionServers()
        )
    executor = RealRobotPlanExecutor(
        context=context,
        ros_node=node,
        plan_adaptations=real_robot_plan_adaptations,
    )
else:
    executor = KinematicallySimulatedPlanExecutor(context=context, ros_node=node)

plan = Sequence(
    nodes=[
        # Stack Box 2
        ParkArmsAction(arms=tracy.all_arms),
        PickUpAction(
            grasp_candidate=GraspCandidate(
                graspable=box2_annotation,
                grasp_pose=Pose3Dimensional.from_xyz_rpy(
                    pitch=np.pi / 2, reference_frame=box2_annotation.root
                ),
            ),
            arm=tracy.left_arm,
        ),
        PlaceAction(
            arm=tracy.left_arm,
            graspable=box2_annotation,
            goal_pose=Pose3Dimensional.from_xyz_rpy(
                x=0.8, y=0.0, z=table_top_z + 1.5 * box_edge, reference_frame=world.root
            ),
        ),
        # Stack Box 3
        ParkArmsAction(arms=tracy.all_arms),
        PickUpAction(
            grasp_candidate=GraspCandidate(
                graspable=box3_annotation,
                grasp_pose=Pose3Dimensional.from_xyz_rpy(
                    pitch=np.pi / 2, reference_frame=box3_annotation.root
                ),
            ),
            arm=tracy.right_arm,
        ),
        PlaceAction(
            arm=tracy.right_arm,
            graspable=box3_annotation,
            goal_pose=Pose3Dimensional.from_xyz_rpy(
                x=0.8, y=0.0, z=table_top_z + 2.5 * box_edge, reference_frame=world.root
            ),
        ),
    ]
)
try:
    print("Perform Plan")
    statechart = Statechart(context=executor.context)
    statechart.add_node(node=plan)
    executor.compile(statechart=statechart)
    executor.execute()
finally:
    executor.close()
    rclpy.shutdown()
    os.killpg(os.getpgid(giskard_process.pid), signal.SIGTERM)
    giskard_process.wait()
