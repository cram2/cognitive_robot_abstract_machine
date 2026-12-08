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

(semantic_annotation_part_whole)=
# Part-Whole Relationships

Many semantic annotations are made of *parts*: a drawer has a handle and a slider, a dresser has
drawers and doors. This structural *part-of* relation is the **part-whole relationship**, and the
semantic digital twin models it with the single, type-routed method
{py:meth}`semantic_digital_twin.semantic_annotations.part_whole.relationship.HasParts.add`.

Calling `whole.add(part=part)` does two things:

1. It finds the typed *part-whole relationship field* of `whole` whose element type matches
   `type(part)` and stores the part there (a single-valued field like `handle`, or appends to a
   list field like `drawers`).
2. It lets the part mount itself into the kinematic structure (by default it becomes a kinematic
   child of the whole), so moving the whole moves the part with it.

A part-whole relationship is *parthood*, not occupancy: a handle is *part of* a drawer. The cup
standing *on* a table is not part of the table — that "located-in/on" relation handled
separately by {py:class}`semantic_digital_twin.semantic_annotations.mixins.IsStorageSpace` and its
`add_object` method.

Used Concepts:
- [](world-structure-manipulation)
- [](semantic_annotations)
- [](semantic_annotation_factories)
- [Entity Query Language](https://cram2.github.io/cognitive_robot_abstract_machine/krrood/eql/intro.html)

## Composing built-in annotations with `add`

Let's build a dresser whose drawer has a handle and slides on rails. We use the factories
(`create_with_new_body_in_world`) to quickly spawn each part with geometry, then wire them
together with `add`. The rails are no part of their own: they are the prismatic connection the
drawer hangs from, which `drawer.movable_joint` returns.

```{code-cell} ipython3
import numpy as np

from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix3Dimensional, Vector3Dimensional
from krrood_spatial_math.spatial_types import ScrewAxis
from semantic_digital_twin.specifications.connections import ScrewAxisConnectionSpecification
from semantic_digital_twin.semantic_annotations.semantic_annotations import Drawer, Handle, Dresser
from semantic_digital_twin.spatial_computations.raytracer import RayTracer
from semantic_digital_twin.world_description.geometry import Scale
from semantic_digital_twin.world import World

world = World.create_with_root_body()

with world.modify_world():
    dresser = Dresser.create_with_new_body_in_world(
        name="dresser",
        scale=Scale(x=0.31, y=0.31, z=0.21),
        world=world,
        world_root_T_self=HomogeneousTransformationMatrix3Dimensional(),
    )
    drawer = Drawer.create_with_new_body_in_world(
        name="drawer",
        scale=Scale(x=0.3, y=0.3, z=0.2),
        world=world,
        world_root_T_self=HomogeneousTransformationMatrix3Dimensional(),
        parent_connection_specification=ScrewAxisConnectionSpecification(
            screw_axis=ScrewAxis(translation_per_unit_position=Vector3Dimensional.X()),
        ),
    )
    handle = Handle.create_with_new_body_in_world(
        name="drawer_handle",
        world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=-0.15),
        world=world,
    )

    # One method, routed by type: handle -> drawer.handle
    drawer.add(part=handle)
    # drawer -> dresser.drawers (a list field, so it is appended)
    dresser.add(part=drawer)

# add routed each part to the field whose element type it matches.
assert drawer.handle is handle
assert drawer in dresser.drawers
# Mounting the drawer kept the rails it slides on, now anchored at the dresser.
assert drawer.movable_joint.parent is dresser.root
print("drawer.handle:", drawer.handle)
print("drawer.movable_joint:", drawer.movable_joint)
print("dresser.drawers:", dresser.drawers)

rt = RayTracer(world=world)
rt.update_scene()
rt.scene.show("jupyter")
```

`add` raised nothing and put each part in the right place, because every part type matched
exactly one part-whole relationship field of its target.

## Part-whole relationship fields for your own annotations

Part kinds the library already models come with ready-made mixins — `HasHandle`, `HasDrawers`,
`HasDoors`, `HasApertures`, `HasLegs`, `HasSink`. Inheriting the mixin
gives your annotation the field, its metadata, and the `add` routing for free; do not re-declare
such a field yourself. A part kind that no mixin covers gets a mixin of its own, even while only one
annotation has that part: a `Has...` class deriving from `HasParts` and `Mixin` that declares the
field with `field(metadata=IsPartWholeRelationship().as_dict())`. The mixin makes the part kind
an explicit class that the next annotation needing it finds and reuses (see
[](semantic-annotation-design)). The marker in the field's metadata — not
where the field sits in the class hierarchy — is what makes it a part-whole relationship field,
so a plain `field(...)` on the same class is simply *not* one and is ignored by `add`.

The `ControlPanel` below combines both: its handle field comes from `HasHandle` (the same mixin
`Drawer` inherits it from), and the emergency button, a part kind no built-in mixin models, comes
from a new `HasEmergencyButton` mixin.

```{code-cell} ipython3
from dataclasses import dataclass, field
from typing import Optional

from krrood.patterns.mixin import Mixin
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.semantic_annotations.part_whole.relationship import HasParts
from semantic_digital_twin.semantic_annotations.part_whole.relationship_marker import IsPartWholeRelationship
from semantic_digital_twin.semantic_annotations.part_whole.furniture_parts import HasHandle

@dataclass(eq=False)
class EmergencyButton(HasRootBody):
    """A part kind none of the built-in mixins cover."""

@dataclass(eq=False, kw_only=True)
class HasEmergencyButton(HasParts, Mixin):
    """A mixin for annotations that have an emergency button."""

    emergency_button: Optional[EmergencyButton] = field(
        default=None,
        metadata=IsPartWholeRelationship().as_dict(),
    )
    """A part-whole relationship field: parts of type ``EmergencyButton`` are routed here by ``add``."""

@dataclass(eq=False)
class ControlPanel(HasHandle, HasEmergencyButton):
    """A custom annotation with a handle and an emergency button as structural parts."""

    label: Optional[str] = field(default=None)
    """A plain field — *not* a part-whole relationship field, so ``add`` never touches it."""
```

Now we can build a `ControlPanel` and add its parts exactly like the built-in annotations —
`add` routes the handle into the field of `HasHandle` and the button into the field of
`HasEmergencyButton`:

```{code-cell} ipython3
with world.modify_world():
    panel = ControlPanel.create_with_new_body_in_world(
        name="panel",
        scale=Scale(x=0.3, y=0.2, z=0.02),
        world=world,
        world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(z=0.5),
    )
    panel_handle = Handle.create_with_new_body_in_world(
        name="panel_handle",
        world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=0.1, z=0.5, roll=np.pi / 2
        ),
        world=world,
        scale=Scale(x=0.05, y=0.02, z=0.1),
    )
    panel_button = EmergencyButton.create_with_new_body_in_world(
        name="panel_button",
        world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=-0.1, z=0.5),
        world=world,
        scale=Scale(x=0.03, y=0.03, z=0.02),
    )
    panel.add(part=panel_handle)
    panel.add(part=panel_button)

assert panel.handle is panel_handle
assert panel.emergency_button is panel_button
print("panel.handle is panel_handle:", panel.handle is panel_handle)
print("panel.emergency_button is panel_button:", panel.emergency_button is panel_button)
```

If you try to add a part whose type matches none of the part-whole relationship fields, `add`
refuses with
{py:class}`semantic_digital_twin.exceptions.NoFieldAcceptsEntity` — a `ControlPanel` has nowhere to put
a `Drawer`:

```{code-cell} ipython3
from semantic_digital_twin.exceptions import NoFieldAcceptsEntity

with world.modify_world():
    stray_drawer = Drawer.create_with_new_body_in_world(
        name="stray_drawer",
        scale=Scale(x=0.2, y=0.2, z=0.2),
        world=world,
        world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(y=0.6),
    )
    rejected = False
    try:
        panel.add(part=stray_drawer)
    except NoFieldAcceptsEntity as error:
        rejected = True
        print("Rejected as expected:", error)

assert rejected
```

If you think you have understood everything in this tutorial, you may try out
[our self-assessment quiz for this user guide](semantic-annotation-part-whole-quiz)
