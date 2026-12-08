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

(semantic-annotation-part-whole-exercise)=
# Part-Whole Relationships

This exercise demonstrates how `add` routes parts to the part-whole relationship fields of a
whole, and how to declare such a field on your own annotation class.

You will:
- Build a dresser whose drawer has a handle and a slider, wired together with `add`
- Declare a custom annotation that reuses the `HasHandle` mixin and a new mixin of your own for
  a part kind no built-in mixin covers, then verify `add` routes into both

## 0. Setup

```{code-cell} ipython3
:tags: [remove-input]
import logging
from dataclasses import dataclass, field
from typing import Optional

from krrood_spatial_math.spatial_types import ScrewAxis
from krrood.patterns.mixin import Mixin
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.semantic_annotations.part_whole.relationship import HasParts
from semantic_digital_twin.semantic_annotations.part_whole.relationship_marker import IsPartWholeRelationship
from semantic_digital_twin.semantic_annotations.part_whole.furniture_parts import HasHandle
from semantic_digital_twin.specifications.connections import ScrewAxisConnectionSpecification
from semantic_digital_twin.semantic_annotations.semantic_annotations import Drawer, Dresser, Handle
from semantic_digital_twin.world_description.connections import ScrewAxisConnection
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix3Dimensional, Vector3Dimensional
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import Scale
from semantic_digital_twin.exceptions import ExerciseVerificationFailed

logging.disable(logging.CRITICAL)
```

## 1. Compose built-in annotations with `add`
Your goal:
- Create a world with a root body and store it in a variable named `world`
- Inside one `with world.modify_world():` block, use `create_with_new_body_in_world` to create
  a `Dresser` named `dresser` (scale `Scale(0.31, 0.31, 0.21)`), a `Drawer` named `drawer`
  (scale `Scale(0.3, 0.3, 0.2)`) that slides on
  `ScrewAxisConnectionSpecification(screw_axis=ScrewAxis(translation_per_unit_position=Vector3Dimensional.X()))`, and a `Handle` named `drawer_handle`
- Wire them together with `add`: the handle onto the drawer, the drawer onto the dresser
- Store the annotations in variables named `dresser`, `drawer`, and `handle`

```{code-cell} ipython3
:tags: [exercise]
# TODO: create the three annotations and wire them together with add
# world = World.create_with_root_body()
# with world.modify_world():
#     dresser = Dresser.create_with_new_body_in_world(name="dresser", scale=Scale(0.31, 0.31, 0.21), world=world)
#     drawer = ...  # pass parent_connection_specification=ScrewAxisConnectionSpecification(screw_axis=ScrewAxis(translation_per_unit_position=Vector3Dimensional.X()))
#     handle = ...
#     drawer.add(part=...)
#     dresser.add(part=...)
```

```{code-cell} ipython3
:tags: [example-solution]
world = World.create_with_root_body()
with world.modify_world():
    dresser = Dresser.create_with_new_body_in_world(
        name="dresser", scale=Scale(x=0.31, y=0.31, z=0.21), world=world
    )
    drawer = Drawer.create_with_new_body_in_world(
        name="drawer",
        scale=Scale(x=0.3, y=0.3, z=0.2),
        world=world,
        parent_connection_specification=ScrewAxisConnectionSpecification(screw_axis=ScrewAxis(translation_per_unit_position=Vector3Dimensional.X())),
    )
    handle = Handle.create_with_new_body_in_world(
        name="drawer_handle",
        world=world,
        world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=-0.15),
    )
    # One method, routed by type: handle -> drawer.handle
    drawer.add(part=handle)
    # drawer -> dresser.drawers (a list field, so it is appended)
    dresser.add(part=drawer)
```

```{code-cell} ipython3
:tags: [verify-solution, remove-input]
if drawer.handle is not handle: raise ExerciseVerificationFailed(requirement="The handle should be routed to drawer.handle.")
if not (isinstance(drawer.movable_joint, ScrewAxisConnection) and drawer.movable_joint.behaves_like_a_prismatic_connection): raise ExerciseVerificationFailed(requirement="The drawer should slide on a prismatic connection.")
if drawer.movable_joint.parent is not dresser.root: raise ExerciseVerificationFailed(requirement="The drawer should keep sliding once it is part of the dresser.")
if drawer not in dresser.drawers: raise ExerciseVerificationFailed(requirement="The drawer should be appended to dresser.drawers.")
if handle.root.parent_connection.parent is not drawer.root: raise ExerciseVerificationFailed(requirement="The handle should be a kinematic child of the drawer.")
```

## 2. Reuse a mixin, add a mixin for a new part kind
Part kinds the library already models come with ready-made mixins (`HasHandle`, `HasDrawers`,
`HasDoors`, ...). Inheriting the mixin gives your annotation the field and its `add` routing for
free — do not re-declare such a field yourself. A part kind no mixin covers gets a mixin of its
own, even while only one annotation has it, whose field is marked with `IsPartWholeRelationship`
metadata.

Your goal:
- Declare a dataclass `SafetyLatch(HasRootBody)` — a part kind no built-in mixin covers
- Declare a mixin `HasSafetyLatch(HasParts, Mixin)` with a field
  `latch: Optional[SafetyLatch]`, defaulting to `None`, marked with
  `metadata=IsPartWholeRelationship().as_dict()`
- Declare a dataclass `ToolRack(HasHandle, HasSafetyLatch)` with a plain field
  `label: Optional[str]`, defaulting to `None`
- Create a `ToolRack` named `rack` (scale `Scale(0.4, 0.1, 0.3)`), a `Handle` named
  `rack_handle`, and a `SafetyLatch` named `rack_latch` (scale `Scale(0.02, 0.02, 0.02)`) in
  `world`, then add the handle and the latch to the rack inside a modification block

```{code-cell} ipython3
:tags: [exercise]
# TODO: declare SafetyLatch and ToolRack, then route a handle and a latch into the rack with add
# @dataclass(eq=False)
# class SafetyLatch(HasRootBody):
#     ...
#
# @dataclass(eq=False, kw_only=True)
# class HasSafetyLatch(HasParts, Mixin):
#     latch: Optional[SafetyLatch] = field(default=None, metadata=...)
#
# @dataclass(eq=False)
# class ToolRack(HasHandle, HasSafetyLatch):  # both part fields come from mixins
#     label: Optional[str] = field(default=None)
#
# with world.modify_world():
#     rack = ToolRack.create_with_new_body_in_world(...)
#     rack_handle = Handle.create_with_new_body_in_world(...)
#     rack_latch = SafetyLatch.create_with_new_body_in_world(...)
#     rack.add(part=rack_handle)
#     rack.add(part=rack_latch)
```

```{code-cell} ipython3
:tags: [example-solution]
@dataclass(eq=False)
class SafetyLatch(HasRootBody):
    """A part kind none of the built-in mixins cover."""


@dataclass(eq=False, kw_only=True)
class HasSafetyLatch(HasParts, Mixin):
    """A mixin for annotations that have a safety latch."""

    latch: Optional[SafetyLatch] = field(
        default=None,
        metadata=IsPartWholeRelationship().as_dict(),
    )
    """A part-whole relationship field: parts of type ``SafetyLatch`` are routed here by ``add``."""


@dataclass(eq=False)
class ToolRack(HasHandle, HasSafetyLatch):
    """A rack with a handle and a safety latch as structural parts."""

    label: Optional[str] = field(default=None)
    """A plain field — *not* a part-whole relationship field, so ``add`` never touches it."""


with world.modify_world():
    rack = ToolRack.create_with_new_body_in_world(
        name="rack", scale=Scale(x=0.4, y=0.1, z=0.3), world=world
    )
    rack_handle = Handle.create_with_new_body_in_world(name="rack_handle", world=world)
    rack_latch = SafetyLatch.create_with_new_body_in_world(
        name="rack_latch", world=world, scale=Scale(x=0.02, y=0.02, z=0.02)
    )
    rack.add(part=rack_handle)
    rack.add(part=rack_latch)
```

```{code-cell} ipython3
:tags: [verify-solution, remove-input]
if ToolRack.__dataclass_fields__["handle"] is not HasHandle.__dataclass_fields__["handle"]: raise ExerciseVerificationFailed(requirement="The handle field must come from the HasHandle mixin, not be re-declared.")
if ToolRack.__dataclass_fields__["latch"] is not HasSafetyLatch.__dataclass_fields__["latch"]: raise ExerciseVerificationFailed(requirement="The latch field must come from the HasSafetyLatch mixin, not be declared on ToolRack.")
if rack.handle is not rack_handle: raise ExerciseVerificationFailed(requirement="The handle should be routed to the inherited rack.handle field.")
if rack.latch is not rack_latch: raise ExerciseVerificationFailed(requirement="The latch should be routed to rack.latch.")
if rack.label is not None: raise ExerciseVerificationFailed(requirement="add must not touch plain fields.")
if rack_handle.root.parent_connection.parent is not rack.root: raise ExerciseVerificationFailed(requirement="The handle should be a kinematic child of the rack.")
if rack_latch.root.parent_connection.parent is not rack.root: raise ExerciseVerificationFailed(requirement="The latch should be a kinematic child of the rack.")
```
