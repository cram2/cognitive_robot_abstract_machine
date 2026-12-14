---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.17.3
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

(world-state-manipulation-exercise)=
# World State Manipulation

This exercise shows how to manipulate the state of an active connection.

You will:
- Create a world with a prismatic connection
- Update the connection position via its convenience property

## 0. Setup

```{code-cell} ipython3
:tags: [remove-input]
from krrood_spatial_math.spatial_types import ScrewAxis
from semantic_digital_twin.world import World
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.world_description.world_entity import Body
from semantic_digital_twin.world_description.connections import ScrewAxisConnection
from krrood_spatial_math.spatial_types import Vector3Dimensional
from semantic_digital_twin.world_description.geometry import (
    Box,
    Scale,
)
from krrood_image.color import Color
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.spatial_computations.raytracer import RayTracer
from semantic_digital_twin.exceptions import ExerciseVerificationFailed
```

## 1. Create and move a prismatic connection
Your goal:
- Create a `World` with two bodies named `root` and `slider`
- Add a small red box shape to `root`, and a small green box shape to `slider` for visibility
- Add a prismatic `ScrewAxisConnection` along the X axis from `root` to `slider`
- Keep a reference to this connection in a variable named `root_C_slider`
- Set `root_C_slider.position = 0.2`

```{code-cell} ipython3
:tags: [exercise]
# TODO: build the world and set the prismatic connection position to 0.2
world = ...
red_box = ...
green_box = ...
root = ...
slider = ...
root_C_slider: ScrewAxisConnection = ...

```

```{code-cell} ipython3
:tags: [example-solution]
world = World()
red_box = ShapeCollection(shapes=[Box(
    scale=Scale(x=0.1, y=0.1, z=0.1),
    color=Color.from_red_green_blue(red=1.0, green=0.0, blue=0.0),
)])
green_box = ShapeCollection(shapes=[Box(
    scale=Scale(x=0.1, y=0.1, z=0.1),
    color=Color.from_red_green_blue(red=0.0, green=1.0, blue=0.0),
)])
root = Body(name=PrefixedName(name="root"), visual=red_box, collision=red_box)
slider = Body(name=PrefixedName(name="slider"), visual=green_box, collision=green_box)
with world.modify_world():
    root_C_slider: ScrewAxisConnection = ScrewAxisConnection.create_with_dofs(
        screw_axis=ScrewAxis(translation_per_unit_position=Vector3Dimensional.X(reference_frame=root)), parent=root,
        child=slider,
        world=world,
    )
    world.add_connection(connection=root_C_slider)
rt = RayTracer(world=world); rt.update_scene(); rt.scene.show("jupyter")
```
```{code-cell} ipython3
:tags: [example-solution]
root_C_slider.position = 0.2
```

```{code-cell} ipython3
:tags: [verify-solution, remove-input]
if world is ...: raise ExerciseVerificationFailed(requirement="The world should be created.")
if root is ...: raise ExerciseVerificationFailed(requirement="The root body should be created.")
if slider is ...: raise ExerciseVerificationFailed(requirement="The slider body should be created.")
if root_C_slider is ...: raise ExerciseVerificationFailed(requirement="The prismatic connection should be created.")
if not isinstance(root, Body): raise ExerciseVerificationFailed(requirement="`root` must be a Body.")
if not isinstance(slider, Body): raise ExerciseVerificationFailed(requirement="`slider` must be a Body.")
if not (isinstance(root_C_slider, ScrewAxisConnection) and root_C_slider.behaves_like_a_prismatic_connection): raise ExerciseVerificationFailed(requirement="`root_C_slider` must be a prismatic ScrewAxisConnection.")
if not abs(root_C_slider.position - 0.2) < 1e-6: raise ExerciseVerificationFailed(requirement="The slider should be at position 0.1 along X.")
rt = RayTracer(world=world); rt.update_scene(); rt.scene.show("jupyter")
```
