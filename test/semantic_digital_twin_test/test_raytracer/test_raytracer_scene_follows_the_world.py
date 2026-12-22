"""
Tests that the scene a ray tracer traces holds exactly the bodies of its world, with the
collision shapes they have now.
"""

from __future__ import annotations

import numpy as np
import pytest

from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

# %% small boxes placed along x, and a ray shot straight down onto one of them


def add_box(*, world: World, name: PrefixedName, x: float) -> Body:
    """
    Add a small box to the world, fixed to its root at ``x``.
    """
    box = Body(
        name=name,
        collision=ShapeCollection(shapes=[Box(scale=Scale(x=0.2, y=0.2, z=0.2))]),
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


def bodies_hit_from_above(*, world: World, x: float) -> list[Body]:
    """
    :return: The bodies a ray shot straight down at ``x`` hits first.
    """
    return world.ray_tracer.ray_test(
        origin_points=np.array([[x, 0.0, 2.0]]),
        target_points=np.array([[x, 0.0, -2.0]]),
    ).bodies


@pytest.fixture
def world_of_a_root() -> World:
    """
    A world holding nothing but a root without collision shapes.
    """
    world = World()
    with world.modify_world():
        world.add_body(body=Body(name=PrefixedName(name="root")))
    return world


# %% the scene holds exactly the bodies of the world


def test_a_ray_hits_each_of_two_bodies_that_share_a_name_under_different_prefixes(
    world_of_a_root: World,
):
    """
    Two bodies whose names differ only in their prefix are both in the scene.
    """
    with world_of_a_root.modify_world():
        first_cup = add_box(
            world=world_of_a_root, name=PrefixedName(name="cup", prefix="first"), x=0.0
        )
        second_cup = add_box(
            world=world_of_a_root, name=PrefixedName(name="cup", prefix="second"), x=2.0
        )

    assert bodies_hit_from_above(world=world_of_a_root, x=0.0) == [first_cup]
    assert bodies_hit_from_above(world=world_of_a_root, x=2.0) == [second_cup]


def test_a_ray_hits_a_body_added_after_one_whose_name_contains_its_name(
    world_of_a_root: World,
):
    """
    A body is added to the scene although its name is part of the name of another one.
    """
    with world_of_a_root.modify_world():
        add_box(world=world_of_a_root, name=PrefixedName(name="door_handle"), x=0.0)
    bodies_hit_from_above(world=world_of_a_root, x=0.0)
    with world_of_a_root.modify_world():
        handle = add_box(world=world_of_a_root, name=PrefixedName(name="handle"), x=2.0)

    assert bodies_hit_from_above(world=world_of_a_root, x=2.0) == [handle]


def test_a_ray_does_not_hit_a_body_removed_from_the_world(world_of_a_root: World):
    """
    A body that left the world leaves the scene.
    """
    with world_of_a_root.modify_world():
        box = add_box(world=world_of_a_root, name=PrefixedName(name="box"), x=0.0)
    bodies_hit_from_above(world=world_of_a_root, x=0.0)
    with world_of_a_root.modify_world():
        world_of_a_root.remove_connection(connection=box.parent_connection)
        world_of_a_root.remove_kinematic_structure_entity(
            kinematic_structure_entity=box
        )

    assert bodies_hit_from_above(world=world_of_a_root, x=0.0) == []


def test_a_body_that_left_the_world_leaves_no_mesh_in_the_scene(world_of_a_root: World):
    """
    The mesh of a removed body is dropped together with its scene node.
    """
    scene = world_of_a_root.ray_tracer.scene
    with world_of_a_root.modify_world():
        box = add_box(world=world_of_a_root, name=PrefixedName(name="box"), x=0.0)
    bodies_hit_from_above(world=world_of_a_root, x=0.0)
    with world_of_a_root.modify_world():
        world_of_a_root.remove_connection(connection=box.parent_connection)
        world_of_a_root.remove_kinematic_structure_entity(
            kinematic_structure_entity=box
        )
    bodies_hit_from_above(world=world_of_a_root, x=0.0)

    assert (len(scene.geometry), list(scene.graph.nodes_geometry)) == (0, [])


# %% the scene shows the shapes and poses the bodies have now


def test_a_ray_hits_the_shape_that_replaced_another_one(world_of_a_root: World):
    """
    A body whose collision shapes are replaced is traced by its new ones.
    """
    with world_of_a_root.modify_world():
        box = add_box(world=world_of_a_root, name=PrefixedName(name="box"), x=0.0)
    bodies_hit_from_above(world=world_of_a_root, x=0.0)
    with world_of_a_root.modify_world():
        box.collision = ShapeCollection(
            shapes=[
                Box(
                    origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        x=1.0, reference_frame=box
                    ),
                    scale=Scale(x=0.2, y=0.2, z=0.2),
                )
            ],
            reference_frame=box,
        )
        add_box(world=world_of_a_root, name=PrefixedName(name="late_box"), x=5.0)

    assert bodies_hit_from_above(world=world_of_a_root, x=0.0) == []
    assert bodies_hit_from_above(world=world_of_a_root, x=1.0) == [box]


def test_a_kept_body_is_traced_where_a_model_change_moved_it(world_of_a_root: World):
    """
    A body fixed somewhere else by a model change is traced at its new pose.
    """
    with world_of_a_root.modify_world():
        box = add_box(world=world_of_a_root, name=PrefixedName(name="box"), x=0.0)
    bodies_hit_from_above(world=world_of_a_root, x=0.0)
    with world_of_a_root.modify_world():
        world_of_a_root.remove_connection(connection=box.parent_connection)
        world_of_a_root.add_connection(
            connection=FixedConnection(
                parent=world_of_a_root.root,
                child=box,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=2.0
                ),
            )
        )

    assert bodies_hit_from_above(world=world_of_a_root, x=0.0) == []
    assert bodies_hit_from_above(world=world_of_a_root, x=2.0) == [box]
