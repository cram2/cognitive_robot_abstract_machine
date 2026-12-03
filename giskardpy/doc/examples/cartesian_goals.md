---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.16.4
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Cartesian Goals Example

This example demonstrates how to use `CartesianPose` goals to move a robot to a specific pose. We will use the PR2 robot for this demonstration.

```{code-cell} ipython3
:tags: [skip-execution]

import os
from cramph.context import StatechartContext
from cramph.executor import SimulationPacer, StatechartExecutor
from giskardpy.motion_control import MotionControl
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain
from giskardpy.motion_statechart.graph_node import EndMotion
from cramph.statechart import Statechart
from giskardpy.motion_statechart.tasks.cartesian_tasks import CartesianPose
from giskardpy.qp.qp_controller_config import QPControllerConfig
from semantic_digital_twin.world import World
from krrood_spatial_math.spatial_types import Pose3Dimensional, Vector3Dimensional, Quaternion
from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.world_description.world_entity import Body
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.world_description.connections import Connection6DoF, OmniDrive

# 1. Load the PR2 robot into the world
# We use the same configuration as in pr2_world_setup
urdf_path = "package://iai_pr2_description/robots/pr2_with_ft2_cableguide.xacro"
urdf_parser = URDFParser.from_file(file_path=urdf_path)
world = urdf_parser.create_world()

# Initialize PR2 semantic annotation
try:
    pr2 = PR2.from_world(world=world)
except Exception as e:
    print(f"Warning: Could not fully initialize PR2 semantic annotation: {e}")

# Replicate the world structure from world_with_urdf_factory:
# map -> odom_combined -> base_footprint (robot root)
with world.modify_world():
    map_body = Body(name=PrefixedName(name="map"))
    localization_body = Body(name=PrefixedName(name="odom_combined"))

    map_C_localization = Connection6DoF.create_with_dofs(
        world=world, parent=map_body, child=localization_body
    )
    world.add_connection(connection=map_C_localization)

    c_root_bf = OmniDrive.create_with_dofs(
        parent=localization_body,
        child=world.root,
        world=world,
    )
    world.add_connection(connection=c_root_bf)
    c_root_bf.has_hardware_interface = True

# 2. Set up the executor with motion control, and create a Motion Statechart in its context
executor = StatechartExecutor(
    context=StatechartContext(world=world),
    pacer=SimulationPacer(real_time_factor=None), # None for fastest execution in docs
    extensions=[
        MotionControl(
            qp_controller_config=QPControllerConfig.create_with_simulation_defaults()
        )
    ],
)
statechart = Statechart(context=executor.context)

# 3. Define a Cartesian Pose3Dimensional Goal
# We want to move the left gripper to a specific pose relative to the world root
root_link = world.root
tip_link = world.get_body_by_name(name="l_gripper_tool_frame")

goal_pose = Pose3Dimensional(
    position=Vector3Dimensional(0.5, 0.5, 1.2), 
    orientation=Quaternion(0, 0, 0, 1), 
    reference_frame=root_link
)
goal = CartesianPose(
    name="move_to_goal", 
    kinematic_chain=KinematicChain(root=root_link, tip=tip_link),
    goal_pose=goal_pose
)

statechart.add_node(node=goal)
statechart.add_node(node=EndMotion.when_true(node=goal))

# 4. Compile and run the statechart
executor.compile(statechart=statechart)
executor.tick_until_end(timeout=100)
print(f"Motion finished after {executor.tick_count} cycles.")
```
