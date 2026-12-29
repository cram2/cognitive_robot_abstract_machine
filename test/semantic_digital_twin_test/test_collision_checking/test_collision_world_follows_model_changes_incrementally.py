"""
Tests that a model change updates only the Bullet objects of the bodies it concerns.
"""

from __future__ import annotations

from collections.abc import Callable

import giskardpy_bullet_bindings as bullet
import pytest

from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.collision_checking.pybullet_collision_detector import (
    BulletCollisionDetector,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

# %% a world of a few boxes


def add_box(*, world: World, name: str, x: float) -> Body:
    """
    Add a small box to the world, fixed to its root at ``x``.
    """
    box = Body(
        name=PrefixedName(name=name),
        collision=ShapeCollection(shapes=[Box(scale=Scale(x=0.1, y=0.1, z=0.1))]),
    )
    world.add_connection(
        connection=FixedConnection(
            parent=world.root,
            child=box,
            parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=x
            ),
        )
    )
    return box


@pytest.fixture
def world_of_boxes() -> World:
    """
    Three boxes half a meter apart, fixed to a root without collision shapes.
    """
    world = World()
    with world.modify_world():
        world.add_body(body=Body(name=PrefixedName(name="root")))
        for index in range(3):
            add_box(world=world, name=f"box_{index}", x=index * 0.5)
    return world


def detector_of(world: World) -> BulletCollisionDetector:
    """
    :return: The detector checking the collisions of the world.
    """
    return world.collision_manager.collision_detector


def distance_between(
    detector: BulletCollisionDetector, body_a: Body, body_b: Body
) -> float:
    """
    :return: The distance the detector finds between two bodies.
    """
    return detector.check_collision_between_bodies(
        body_a=body_a, body_b=body_b, distance=1.0
    ).distance


# %% a model change leaves the collision objects of the other bodies alone


def test_adding_a_body_keeps_the_collision_objects_of_the_other_bodies(
    world_of_boxes: World,
):
    """
    The bodies that were there before keep the very same Bullet objects.
    """
    detector = detector_of(world_of_boxes)
    objects_before = dict(detector.body_to_bullet_objects)

    with world_of_boxes.modify_world():
        add_box(world=world_of_boxes, name="late_box", x=2.0)

    assert {
        body: [
            id(collision_object)
            for collision_object in detector.body_to_bullet_objects[body]
        ]
        for body in objects_before
    } == {
        body: [id(collision_object) for collision_object in collision_objects]
        for body, collision_objects in objects_before.items()
    }


# %% the collision world holds what the bodies are built from now


def test_removing_a_body_removes_its_collision_object(world_of_boxes: World):
    """
    The Bullet world holds the objects of the remaining bodies only.
    """
    detector = detector_of(world_of_boxes)
    box = world_of_boxes.get_body_by_name(name="box_1")

    with world_of_boxes.modify_world():
        world_of_boxes.remove_connection(connection=box.parent_connection)
        world_of_boxes.remove_kinematic_structure_entity(kinematic_structure_entity=box)

    assert {
        collision_object.name
        for collision_object in detector.kineverse_world.collision_objects
    } == {world_of_boxes.get_body_by_name(name=name).id for name in ("box_0", "box_2")}


def enlarge_in_place(box: Body) -> None:
    """
    Make the shape of the box 0.2 m wider along x.
    """
    box.collision.shapes[0].scale = Scale(x=0.3, y=0.1, z=0.1)


def shift_in_place(box: Body) -> None:
    """
    Move the shape of the box 0.1 m towards the next box.
    """
    box.collision.shapes[
        0
    ].origin = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=0.1, reference_frame=box
    )


def replace_shapes(box: Body) -> None:
    """
    Give the box a new collection of shapes, 0.2 m wider along x.
    """
    box.collision = ShapeCollection(
        shapes=[Box(scale=Scale(x=0.3, y=0.1, z=0.1))], reference_frame=box
    )


@pytest.mark.parametrize("change", [enlarge_in_place, shift_in_place, replace_shapes])
def test_a_changed_shape_is_checked_after_the_next_model_change(
    world_of_boxes: World, change: Callable[[Body], None]
):
    """
    A body whose shape changed gets new Bullet objects, also where the shape itself was
    changed rather than replaced.

    Every change brings the box 0.1 m closer to the next.
    """
    detector = detector_of(world_of_boxes)
    box = world_of_boxes.get_body_by_name(name="box_0")
    neighbour = world_of_boxes.get_body_by_name(name="box_1")
    distance_before = distance_between(detector, box, neighbour)

    with world_of_boxes.modify_world():
        change(box)
        add_box(world=world_of_boxes, name="late_box", x=2.0)

    assert distance_between(detector, box, neighbour) == pytest.approx(
        distance_before - 0.1, abs=1e-3
    )


def test_a_kept_object_follows_its_body_after_a_model_change(world_of_boxes: World):
    """
    A body fixed somewhere else by a model change is checked at its new pose.
    """
    detector = detector_of(world_of_boxes)
    box = world_of_boxes.get_body_by_name(name="box_0")
    neighbour = world_of_boxes.get_body_by_name(name="box_1")
    distance_before = distance_between(detector, box, neighbour)

    with world_of_boxes.modify_world():
        world_of_boxes.remove_connection(connection=box.parent_connection)
        world_of_boxes.add_connection(
            connection=FixedConnection(
                parent=world_of_boxes.root,
                child=box,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=0.1
                ),
            )
        )

    assert distance_between(detector, box, neighbour) == pytest.approx(
        distance_before - 0.1, abs=1e-3
    )


# %% objects enter the collision world at the pose of their body


def test_objects_are_added_at_the_pose_of_their_body(world_of_boxes: World):
    """
    An object is placed before it is added, not by the state update that follows.
    """
    added_at = []

    class RecordingBulletWorld(bullet.KineverseWorld):
        """
        A Bullet world that remembers where objects were when they were added.
        """

        def add_collision_object(self, collision_object: bullet.CollisionObject):
            """
            Add the object, remembering its x coordinate.
            """
            added_at.append(collision_object.transform.origin.x)
            super().add_collision_object(collision_object)

    detector = detector_of(world_of_boxes)
    detector.kineverse_world = RecordingBulletWorld()
    detector.body_to_bullet_objects = {}

    detector.sync_world_model()

    assert added_at == pytest.approx([0.0, 0.5, 1.0])
