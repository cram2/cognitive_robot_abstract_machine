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

(physics-simulators)=
# Physics Simulators

This tutorial explains how to run physics simulations for a given world description.
We use **[MuJoCo](https://mujoco.readthedocs.io/en/stable/overview.html)** as an example backend, but the same workflow applies to other physics engines supported by MultiSim.

# 1. Simulating a Predefined World

A world can be loaded from a predefined scene description, tutored in the [Loading Worlds](loading-worlds) tutorial,
in this tutorial, we show how to run a physics simulation for such a predefined world description.

## 1.1 Required Imports

We begin by importing the necessary components:

* `MJCFParser` — parses a world description from an MJCF file.
* `MujocoSim` — runs the simulation.
* `SimulatorConstraints` — defines termination conditions.

```{code-cell} ipython3
from semantic_digital_twin.adapters.mjcf import MJCFParser
from semantic_digital_twin.adapters.multi_sim import MujocoSim
from physics_simulators.base_simulator import SimulatorConstraints
from semantic_digital_twin.spatial_computations.raytracer import RayTracer

import os # For path handling
import time # For measuring simulation time
import threading
import math
```

## 1.2 Parsing a World Description

The world can either:

* Be loaded from a predefined MJCF (recommended), or
* Be constructed manually (shown later in this tutorial).

Using predefined scenes is preferred because they are typically validated against the physics engine.

```{note}
Always validate your MJCF scene directly in MuJoCo before running it in MultiSim:
```

Only a physically stable and functional scene can be expected to behave correctly inside MultiSim.

Below is a minimal example scene defined directly as an XML string.

```{code-cell} ipython3
scene_xml_str = """
<mujoco>
<worldbody>
    <body name="robot">
        <geom type="box" pos="0 0 0.5" size="0.2 0.2 0.5" rgba="0.9 0.9 0.9 1"/>
        <body name="left_shoulder" pos="0 0.3 0.9" quat="0.707 0.707 0 0">
            <joint name="left_shoulder_joint" type="hinge" axis="0 0 1"/>
            <geom type="cylinder" size="0.1 0.1 0.3" rgba="0.9 0.1 0.1 1"/>
            <body name="left_arm" pos="0 -0.4 -0.1" quat="0.707 0.707 0 0">
                <joint name="left_arm_joint" type="hinge" axis="0 0 1"/>
                <geom type="box" size="0.1 0.1 0.3" rgba="0.1 0.9 0.1 1"/>
            </body>
        </body>
        <body name="right_shoulder" pos="0 -0.3 0.9" quat="0.707 0.707 0 0">
            <joint name="right_shoulder_joint" type="hinge" axis="0 0 1"/>
            <geom type="cylinder" size="0.1 0.1 0.3" rgba="0.9 0.1 0.1 1"/>
            <body name="right_arm" pos="0 -0.4 0.1" quat="0.707 0.707 0 0">
                <joint type="hinge" axis="0 0 1"/>
                <geom type="box" size="0.1 0.1 0.3" rgba="0.1 0.9 0.1 1"/>
            </body>
        </body>
    </body>

    <body name="table" pos="0.5 0 0.25">
        <geom type="box" size="0.2 0.2 0.5" rgba="0.5 0.5 0.5 1"/>
    </body>

    <body name="object" pos="0.5 0.0 1">
        <freejoint/>
        <geom type="box" size="0.05 0.05 0.05" rgba="0.1 0.1 0.9 1"/>
    </body>

    <body name="object2" pos="0. 0.0 1.5">
        <freejoint/>
        <geom type="box" size="0.05 0.05 0.05" rgba="0.1 0.9 0.9 1"/>
    </body>
    
</worldbody>
</mujoco>
"""
world = MJCFParser.from_xml_string(xml_string=scene_xml_str).create_world()


rt = RayTracer(world=world)
rt.update_scene()
rt.scene.show("jupyter")
```

This scene contains:

* A simple robot with two revolute arms
* A static table
* Two dynamic object with free joint

## 1.3 Running the Simulation

```python
headless = (
    os.environ.get("CI", "false").lower() == "true"
)

multi_sim = MujocoSim(
    world=world,
    headless=headless,
    step_size=0.001,
)
time_start = time.time()

constraints = SimulatorConstraints(max_number_of_steps=10000)
multi_sim.start_simulation(constraints=constraints)

if multi_sim.is_running():
    world.connections[3].position = math.pi / 3

# if multi_sim.is_running():
#     multi_sim.stop_simulation()

print(f"Time elapsed: {time.time() - time_start:.2f}s")

rt.update_scene()
rt.scene.show("jupyter")
```

### Common Mistakes to Avoid

**1. Always define termination conditions**

Never run a simulation without explicit termination conditions.
Failing to do so can result in infinite loops and unresponsive processes.
Always specify appropriate stopping criteria using `SimulatorConstraints` or call `multi_sim.stop_simulation()` manually.

**2. Avoid busy waiting**

Do not implement [busy waiting](https://en.wikipedia.org/wiki/Busy_waiting) inside the simulation loop.
Busy waiting can cause excessive CPU usage and degrade overall system responsiveness.
If CPU usage becomes high, the simulation may run significantly slower than expected.

### Performance Considerations

In this example, the scene completes **10,000 simulation steps in under 1.0 second**.

Simulation performance depends primarily on:

* The number of contact points
* The number of collision geometries
* Mesh complexity (vertex count)

### For optimal performance:

* Prefer primitive geometries (boxes, cylinders, spheres)
* Avoid high-resolution meshes unless strictly necessary

# 2. Persistent World Structure Manipulation

During execution, the world structure can be modified dynamically.
Bodies, connections, and degrees of freedom may be added or removed at runtime.
These changes are immediately reflected in the physics simulation.

In the following example, we illustrate how new bodies and connections can be introduced while the simulation is already running.
We start by importing the necessary components for constructing a world programmatically, along with the optional ROS adapters `TFPublisher` and `VizMarkerPublisher`, which stream transforms and visualization markers to RViz in real time.
We then define three helper functions: `spawn_robot_body` creates a static robot base fixed to the world root, `spawn_arm` attaches a single-link arm via a revolute joint, and `spawn_free_box` spawns a free-floating box through a 6-DoF connection.
Detailed implementation of this body-construction style is provided in the [Creating Custom Bodies](creating-custom-bodies) tutorial.


```python tags=["hide-input"]
import os
import threading
import time
import math
import rclpy

from physics_simulators.base_simulator import SimulatorConstraints
from semantic_digital_twin.adapters.multi_sim import MujocoSim
from semantic_digital_twin.adapters.ros.tf_publisher import TFPublisher
from semantic_digital_twin.adapters.ros.visualization.viz_marker import VizMarkerPublisher
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix3Dimensional, ScrewAxis, Vector3Dimensional
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    Connection6DoF,
    FixedConnection,
    ScrewAxisConnection,
)
from semantic_digital_twin.world_description.degree_of_freedom import DegreeOfFreedom
from semantic_digital_twin.world_description.geometry import (
    Box,
    Scale,
)
from krrood_image.color import Color
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body


def spawn_free_box(
    spawn_world: World,
    name: str = "box",
    position: tuple = (0.0, 0.0, 1.5),
    scale: Scale = Scale(x=0.1, y=0.1, z=0.1),
    color: Color = Color.from_red_green_blue(red=1.0, green=1.0, blue=0.0, opacity=1.0),
) -> Body:
    """
    Spawn a free-floating box attached to the world root via a 6-DoF connection.
    """
    spawn_body = Body(name=PrefixedName(name=name))

    box = Box(
        origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            reference_frame=spawn_body,
        ),
        scale=scale,
        color=color,
    )
    spawn_body.collision = ShapeCollection(shapes=[box], reference_frame=spawn_body)

    with spawn_world.modify_world():
        connection = Connection6DoF.create_with_dofs(
            parent=spawn_world.root,
            child=spawn_body,
            world=spawn_world,
        )
        spawn_world.add_connection(connection=connection)

        # Set the initial world pose of the box via the 6-DoF DoF state.
        connection.origin = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=position[0],
            y=position[1],
            z=position[2],
            reference_frame=spawn_body,
        )

    return spawn_body


def spawn_robot_body(spawn_world: World) -> Body:
    """
    Spawn the static robot base as a tall box rigidly fixed to the world root.
    """
    spawn_body = Body(name=PrefixedName(name="robot"))

    # Shape origin is expressed relative to the body frame.
    box_origin = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        z=0.5,
        reference_frame=spawn_body,
    )
    box = Box(
        origin=box_origin,
        scale=Scale(x=0.4, y=0.4, z=1.0),
        color=Color.from_red_green_blue(red=0.9, green=0.9, blue=0.9, opacity=1.0),
    )
    spawn_body.collision = ShapeCollection(shapes=[box], reference_frame=spawn_body)

    with spawn_world.modify_world():
        spawn_world.add_connection(
            connection=FixedConnection(parent=spawn_world.root, child=spawn_body)
        )

    return spawn_body


def spawn_arm(spawn_world: World, root_body: Body) -> ScrewAxisConnection:
    """
    Spawn a single-link arm attached to ``root_body`` via a revolute joint about Z.
    """
    spawn_arm_body = Body(name=PrefixedName(name="arm"))

    # Offset the box shape so the link extends along +Y from the joint origin.
    box_origin = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        y=0.25,
        reference_frame=spawn_arm_body,
    )
    box = Box(
        origin=box_origin,
        scale=Scale(x=0.1, y=0.5, z=0.1),
        color=Color.from_red_green_blue(red=0.9, green=0.1, blue=0.1, opacity=1.0),
    )
    spawn_arm_body.collision = ShapeCollection(
        shapes=[box], reference_frame=spawn_arm_body
    )

    dof = DegreeOfFreedom(name=PrefixedName(name="arm_joint"))

    # Mount the joint on top of the robot base and rotate into a horizontal pose.
    connection_origin = HomogeneousTransformationMatrix3Dimensional.from_xyz_quaternion(
        pos_x=0.0,
        pos_y=0.3,
        pos_z=0.9,
        quat_w=0.707,
        quat_x=0.707,
        quat_y=0.0,
        quat_z=0.0,
    )

    with spawn_world.modify_world():
        spawn_world.add_degree_of_freedom(dof=dof)
        arm_connection = ScrewAxisConnection(
            screw_axis=ScrewAxis(rotation_per_unit_position=Vector3Dimensional.Z()),
            name=dof.name,
            parent=root_body,
            child=spawn_arm_body,
            dof_id=dof.id,
            parent_T_connection_expression=connection_origin,
        )
        spawn_world.add_connection(connection=arm_connection)

    return arm_connection

```

Unlike the previous section, we start from an empty `World` rather than from a predefined scene.

```python
world = World()
```

Before launching the simulation we bring up a ROS node and attach `TFPublisher` and `VizMarkerPublisher`, so that transforms and visualization markers are streamed to RViz as the world changes.

```python
rclpy.init()
node = rclpy.create_node("semantic_digital_twin")
spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
spin_thread.start()

tf_publisher = TFPublisher(_world=world, node=node)
viz_publisher = VizMarkerPublisher(_world=world, node=node)
```

`MujocoSim` is then started on this empty world.

```python
headless = os.environ.get("CI", "false").lower() == "true"

multi_sim = MujocoSim(
    world=world,
    headless=headless,
    step_size=0.001,
)
multi_sim.start_simulation()

```

While the simulation is already running, we dynamically spawn the robot base, the revolute arm, and a free-floating box using the helper functions defined above.
Each `modify_world()` block is propagated to the physics engine immediately, without pausing or restarting it.
Finally, the arm joint position is commanded in a loop to exercise the state-synchronization path between the world description and the simulator.

```python
try:
    # Build the scene: fixed robot base, revolute arm, and a free-falling box.
    robot_body = spawn_robot_body(world)
    arm_connection = spawn_arm(spawn_world=world, root_body=robot_body)
    spawn_free_box(world)

    # Slowly rotate the arm joint to exercise state synchronization.
    for i in range(60):
        arm_connection.position = 2 * math.pi / 60 * i
        time.sleep(0.5)
finally:
    multi_sim.stop_simulation()
    rclpy.shutdown()
```

As reflected in the output, new bodies, connections, and degrees of freedom are inserted into the running physics engine without any visible interruption.
The simulated state remains continuous, and subsequent arm-joint commands are forwarded to the simulator on the fly, while RViz reflects the evolving scene through the TF and marker publishers.

### Common Mistakes to Avoid

**1. Do not rely on catching an exact step number inside the simulation loop**
(e.g., `if multi_sim.simulator.current_number_of_steps == 100`)

The simulation runs asynchronously in a very high-frequency loop. Reliably catching an exact step index would require polling that condition at the same high frequency.
This introduces unnecessary overhead, degrades performance, and can significantly slow down the simulation.
Instead, use event-driven logic, time-based conditions, or external synchronization mechanisms when precise triggering is required

**2. Do not spawn objects in collision states**

Spawning an object at a pose that immediately results in collisions can destabilize the physics engine. In severe cases, this may cause numerical instability or cause the simulation to “explode.”
Always validate the target pose before spawning:
* Check for collisions in advance, or
* Pause the simulation before spawning and ensure the new object is placed in a collision-free state.

# Deformable Cables

Cables do not fit MuJoCo's rigid bodies well. A
{py:class}`~semantic_digital_twin.semantic_annotations.deformable_cable.DeformableCable`
describes a cable by its centreline, its radius and its
{py:class}`~semantic_digital_twin.semantic_annotations.deformable_cable.RodMaterial`.
Each node of the centreline is a body of the world on a free connection, carrying only
visual shapes. A simulation moves the cable by changing the world's state, so the cable
reaches everything that follows the world, such as forward kinematics, synchronized worlds,
RViz and the MuJoCo viewer. It is simulated as a Cosserat rod by
[SuperDex](https://github.com/facebookresearch/project_superdex), next to the MuJoCo
simulation of the world's rigid bodies. SuperDex ships for CPython 3.12 only, so it is an
optional extra. SuperDex 1.0 pins an older `rerun-sdk` than this package needs, so install it
with uv from the root of the workspace, whose `pyproject.toml` lifts that pin:

```bash
uv sync --active --inexact --extra superdex
```

{py:class}`~semantic_digital_twin.adapters.superdex.mujoco_cable_simulation.MujocoSuperdexSim`
steps MuJoCo and then the cables over the same period. The cables touch the collision
shapes of the bodies you list, which follow the poses MuJoCo simulates them in. The cables
push nothing back onto the rigid bodies. A gripper holds a cable by friction alone, and
{py:meth}`~semantic_digital_twin.adapters.superdex.cable_simulation.SuperdexCableSimulation.pin`
holds a node to a body where friction is not wanted yet, such as while a gripper closes on
the cable:

```python
from datetime import timedelta

from semantic_digital_twin.adapters.superdex.mujoco_cable_simulation import MujocoSuperdexSim
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.semantic_annotations.deformable_cable import DeformableCable
from krrood_spatial_math.spatial_types import Point3Dimensional

cable = DeformableCable.along_polyline(
    world=world,
    name=PrefixedName(name="cable"),
    polyline=[Point3Dimensional(0.3, 0.6, 1.0, reference_frame=world.root),
              Point3Dimensional(0.3, 0.6, 0.7, reference_frame=world.root)],
    number_of_segments=15,
    radius=0.0025,
)

simulation = MujocoSuperdexSim(world=world, colliding_bodies=[table, *finger_tips])
simulation.start_stepped_simulation()
pin = simulation.cable_simulation.pin(cable=cable, node_index=0, body=gripper_tool_frame)
for _ in range(50):
    simulation.step_simulation(duration=timedelta(milliseconds=20))
simulation.cable_simulation.release(pin=pin)
print(cable.point_at_arc_length(arc_length=0.1))
```

The polyline sets the cable's length, and `number_of_segments` sets how finely it is
simulated. A
{py:class}`~semantic_digital_twin.semantic_annotations.deformable_cable.RodMaterial` sets
its density, damping and friction. By default the cable is as stiff as a solid rod of that
material. A stranded cable bends far more easily than that, so you can pass a
{py:class}`~semantic_digital_twin.semantic_annotations.deformable_cable.RodStiffness` to
state how strongly it resists stretching, bending and twisting:

```python
from semantic_digital_twin.semantic_annotations.deformable_cable import (
    RodMaterial,
    RodStiffness,
)

flexible_cable = DeformableCable.along_polyline(
    world=world,
    name=PrefixedName(name="flexible_cable"),
    polyline=[Point3Dimensional(0.5, 0.6, 1.0, reference_frame=world.root),
              Point3Dimensional(0.5, 0.6, 0.6, reference_frame=world.root)],
    number_of_segments=20,
    radius=0.003,
    material=RodMaterial(density=2500.0, friction_coefficient=0.6),
    stiffness=RodStiffness(axial=2.0e3, bending=2.0e-5, torsional=1.0e-5),
)
```

The DAiSy cable demonstrations take these as `cable_length`, `cable_radius`,
`number_of_cable_segments`, `cable_material` and `cable_stiffness`.

Only the stepped simulation advances the cables, which is what
{py:class}`~coraplex.plans.executors.PhysicallySimulatedPlanExecutor` uses. In the
`experiments.minimal_cable_demo` package DAiSy picks a cable up from its table with one
gripper, hands it to the other and drops it back onto the table (`demo`), and picks a
cable up from its table and lays it down elsewhere (`pick_and_place`). With
`--running-giskard` either sends the robot's motions to a Giskard node already running,
whose commanded joint positions the simulated robot replays, instead of controlling it
with a Giskard in its own process. The cable is then also laid in the world that Giskard
shares, and it follows the simulated cable there, so Giskard and RViz show it. Giskard
moves its robot in real time, which the physics may be too slow to keep, so the robot
Giskard shows runs ahead of the simulated one. The simulated world, robot and cable as
MuJoCo has them, is published to tf under the prefix `simulated/` and its shapes on
`/simulated/viz_marker`; add a MarkerArray display for that topic in RViz to see it.
Either records a video of the run with `--headless --video <file>.mp4`.
