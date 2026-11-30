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

(semantic-annotation-design)=
# Designing Semantic Annotations

A semantic annotation
({py:class}`~semantic_digital_twin.world_description.world_entity.SemanticAnnotation`) says
what a part of the world *is*: this body is a handle, this plane and that handle together are a
door. This page explains what belongs in an annotation and what does not. Read it before you add
or change one; the tutorials [](semantic_annotations), [](semantic_annotation_part_whole) and
[](semantic_annotation_factories) show how to *use* them.

## An annotation is a view

A semantic annotation works like a view in a relational database. A view stores no rows of its
own: it is a named query that presents rows of existing tables under a meaning. Dropping a view
deletes no rows, several views can show the same rows, and nobody puts business logic into a view
because some report happens to read it.

An annotation relates to the world the same way:

- It owns no geometry. Its fields are the
  {py:class}`~semantic_digital_twin.world_description.world_entity.KinematicStructureEntity`
  objects it gives meaning to, the annotations it is made of, and qualities of what it describes,
  such as the ripeness of a fruit.
- Removing it from the world leaves every body in place.
- The same body can appear in several annotations: a handle is a
  {py:class}`~semantic_digital_twin.semantic_annotations.semantic_annotations.Handle`
  and also a part of a
  {py:class}`~semantic_digital_twin.semantic_annotations.semantic_annotations.Door`.

State that a caller needs *next to* the annotation, such as a planner's cache or the result of
some computation, is not something the annotation claims about the world, so it is not a field.

## The root is the smallest part that justifies the name

Annotations that inherit
{py:class}`~semantic_digital_twin.semantic_annotations.mixins.HasRootKinematicStructureEntity`,
above all {py:class}`~semantic_digital_twin.semantic_annotations.mixins.HasRootBody`, have a
`root`. The root is the *smallest* part without which nothing is left that could be called by
the annotation's name.

Take a door. A door plane with a handle is a door. A door plane without a handle is still a door:
the perception may not have found the handle yet, or the door opens electrically and has none.
Remove the plane, however, and nothing is left to call a door. So the plane is the root, and the
handle is an optional part.

In database terms, the root is the table the view selects *from*; every other part is a
`LEFT JOIN` that may come back empty.

This has three consequences:

1. An annotation built on its root alone is valid.
2. Every other part may be missing, and may be added later without creating a new annotation.
3. The root is never chosen for convenience: not the frame a planner happens to want, not a body
   that already merges optional parts, and never an optional part itself. A handle without a
   plane is a {py:class}`~semantic_digital_twin.semantic_annotations.semantic_annotations.Handle`,
   not a door.

Here is a door that starts as a bare plane and receives its handle later:

```{code-cell} ipython3
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from semantic_digital_twin.semantic_annotations.semantic_annotations import Door, Handle
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import Scale

world = World.create_with_root_body()
with world.modify_world():
    door = Door.create_with_new_body_in_world(
        name="door", world=world, scale=Scale(0.03, 1.0, 2.0)
    )

assert door.handle is None
identity_without_handle = hash(door)

with world.modify_world():
    handle = Handle.create_with_new_body_in_world(
        name="door_handle",
        world=world,
        scale=Scale(0.05, 0.02, 0.1),
        world_root_T_self=HomogeneousTransformationMatrix.from_xyz_rpy(
            x=0.05, y=0.4, z=1.0
        ),
    )
    door.add(part=handle)

assert door.handle is handle
assert hash(door) == identity_without_handle
```

The door was a door before it had a handle, and it is the *same* door afterwards: its identity is
its type and its root.

Because the root is the physical part that carries the meaning, a root body must have collision
geometry. A body without any shape cannot be annotated:

```{code-cell} ipython3
:tags: [raises-exception]

from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.world_description.world_entity import Body

Handle(root=Body(name=PrefixedName("shapeless")))
```

## Behaviour that needs a part lives on the part

A method that needs one optional part usually belongs on that part's annotation, not on the
whole, since many instances of the whole do not have that part.

Where a method of the whole does need an optional part, its docstring says what it does when
the part is missing. {py:meth}`~semantic_digital_twin.semantic_annotations.part_whole.furniture_parts.HasHandle.grasped_part`
returns the handle when there is one and falls back to the annotation's own grasp otherwise.

## Only behaviour the meaning implies

An annotation holds behaviour that follows from what it *means*: which way a drawer slides, where
the supporting surface of a table is. It does not hold code that merely needs the annotation as
input.

```{list-table}
:header-rows: 1

* - Belongs on the annotation
  - Belongs on a class of its own that takes the annotation
* - The direction a drawer opens
  - Sampling free positions on a surface
* - The handle of a door
  - Inflated collision boxes for a motion planner
* - The supporting surface of a table
  - Simulation and rendering helpers
```

The test: would the method still make sense if you described the object to someone who has never
seen a robot? A drawer opening outwards does; a Gaussian sampler over its top does not. Putting
such code on the annotation couples every user of the annotation to it, and every subclass
inherits it, whether it applies or not.

## When a new annotation or mixin is justified

Add an annotation only for a meaning that no existing annotation or mixin expresses.

- A new name for an existing structure is not a new meaning. Add a synonym instead.
- A class whose only purpose is to give one caller's code a home is not an annotation.
- A `Has...` or `Is...` mixin stands for *one* capability, such as
  {py:class}`~semantic_digital_twin.semantic_annotations.part_whole.furniture_parts.HasHandle`.
  Add one once two annotations share that capability, not in anticipation.

## Contracts

Every annotation keeps these contracts, because the world, the reasoner and the rules rely on
them:

- **Identity.** An annotation with a root is identified by its type and its root; one without a
  root by its type and its entities. Rules use this to recognise an annotation they have already
  inferred. No annotation type overrides the `__hash__` or `__eq__` it inherits, and every
  annotation is declared with `@dataclass(eq=False)` so the dataclass does not generate them.
- **Substitutability.** A subclass keeps every meaning of its base. A
  {py:class}`~semantic_digital_twin.semantic_annotations.semantic_annotations.Fridge` is a
  {py:class}`~semantic_digital_twin.semantic_annotations.semantic_annotations.Cabinet` everywhere a
  cabinet is expected; a subclass that has to switch off what its base promises is not a
  subclass.
- **A physical root.** The root body of an annotation has collision geometry.

## Checklist

Before you open a pull request that adds or changes an annotation, check:

- [ ] Every field is an entity, an annotation it is made of, or a quality of what it describes.
- [ ] The root is the smallest part without which the name no longer applies.
- [ ] The annotation is valid with its root alone; optional parts default to `None` or empty.
- [ ] Every method follows from the annotation's meaning; helpers that only need it as input
  live elsewhere.
- [ ] No existing annotation or mixin already expresses this meaning.
- [ ] `__hash__` and `__eq__` are inherited unchanged, and the class uses `@dataclass(eq=False)`.
- [ ] The subclass can stand in for its base everywhere.
