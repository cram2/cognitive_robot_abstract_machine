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

(world-structure-manipulation-exercise)=
# World Structure Manipulation

This exercise demonstrates adding and removing entities from the kinematic structure.

You will:
- Create a simple world with a passive 6DoF connection and an active revolute joint
- Remove the revolute connection and its child body in a single modification block

## 0. Setup

```{code-cell} ipython3
:tags: [remove-input]
from krrood_spatial_math.spatial_types import ScrewAxis
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body
from semantic_digital_twin.world_description.connections import (
    Connection6DoF,
    ScrewAxisConnection,
)
from semantic_digital_twin.world_description.degree_of_freedom import DegreeOfFreedom
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from krrood_spatial_math.spatial_types import Vector3Dimensional
from semantic_digital_twin.exceptions import ExerciseVerificationFailed
from krrood.entity_query_language.factories import entity, variable, an, the
```

## 1. Create a simple kinematic structure
Your goal:
- Create a `World` and three bodies named `root`, `base`, and `body`
- Add a passive `Connection6DoF` between `root` (parent) and `base` (child)
- Add a revolute `ScrewAxisConnection` between `base` (parent) and `body` (child) using a Z axis on `base`
- Store the world in a variable named `world` and the revolute connection in `base_C_body`
- Add the Connections to the world.

```{code-cell} ipython3
:tags: [exercise]
# TODO: create the world and connections described above
world: World = ...
root: Body = ...
base: Body = ...
body: Body = ...
root_C_base: Connection6DoF = ...
base_C_body_dof: DegreeOfFreedom = ...
base_C_body: ScrewAxisConnection = ...


```

```{code-cell} ipython3
:tags: [example-solution]
world = World()
root = Body(name=PrefixedName(name="root", prefix="world"))
base = Body(name=PrefixedName(name="base"))
body = Body(name=PrefixedName(name="body"))

with world.modify_world():
    root_C_base = Connection6DoF.create_with_dofs(parent=root, child=base, world=world)
    base_C_body = ScrewAxisConnection.create_with_dofs(
            screw_axis=ScrewAxis(rotation_per_unit_position=Vector3Dimensional.Z(reference_frame=base)), parent=base,
            child=body,
            world=world
        )
    world.add_connection(connection=root_C_base)    
    world.add_connection(connection=base_C_body)
```

```{code-cell} ipython3
:tags: [verify-solution, remove-input]

# Check that the world contains the expected entities
if len(world.bodies) != 3: raise ExerciseVerificationFailed(requirement="The world should contain exactly three bodies.")
if len(world.connections) != 2: raise ExerciseVerificationFailed(requirement="The world should contain exactly two connections.")
```
## 2. Remove a connection and its child
Your goal:
- In a single `with world.modify_world():` block, remove the revolute connection and the now disconnected child body `body`.

```{code-cell} ipython3
:tags: [exercise]
# TODO: remove the revolute connection and its child body in one modification block, without using the objects you defined above, but instead querying the world directly

```

```{code-cell} ipython3
:tags: [example-solution]

hinge = variable(ScrewAxisConnection, world.connections)
base_C_body_query = the(
    entity(hinge).where(hinge.behaves_like_a_revolute_connection)
)

base_C_body = base_C_body_query.first()
body = base_C_body.child

with world.modify_world():
    world.remove_connection(connection=base_C_body)
    world.remove_kinematic_structure_entity(kinematic_structure_entity=body)
```

```{code-cell} ipython3
:tags: [verify-solution, remove-input]
# After removal, the body must be gone and only one connection should remain
if not all(b is not body for b in world.bodies): raise ExerciseVerificationFailed(requirement="The child body `body` should be removed.")
if len(world.connections) != 1: raise ExerciseVerificationFailed(requirement="There should be exactly one connection left (root -> base).")
```