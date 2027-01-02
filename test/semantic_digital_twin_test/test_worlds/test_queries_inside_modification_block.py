"""
Queries of a world inside an open modification block.
"""

from __future__ import annotations

import pytest

from krrood.patterns.caching import clear_memoization_cache
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.exceptions import WorldHasNoUniqueRootError
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.world_entity import Body


# %% queries inside an open modification block see the changes made in it


def test_name_lookup_finds_a_body_added_after_an_earlier_lookup_in_the_same_block() -> (
    None
):
    world = World()
    root = Body(name=PrefixedName(name="root"))
    child = Body(name=PrefixedName(name="child"))

    with world.modify_world():
        world.add_kinematic_structure_entity(kinematic_structure_entity=root)
        world.get_kinematic_structure_entities_by_name(name="child")
        world.add_connection(connection=FixedConnection(parent=root, child=child))
        found = world.get_kinematic_structure_entities_by_name(name="child")

    assert found == [child]


def test_removing_a_branch_removes_a_body_added_to_it_in_the_same_block() -> None:
    world = World()
    root = Body(name=PrefixedName(name="root"))
    branch_root = Body(name=PrefixedName(name="branch_root"))
    with world.modify_world():
        world.add_connection(connection=FixedConnection(parent=root, child=branch_root))

    with world.modify_world():
        world.get_kinematic_structure_entities_of_branch(root=branch_root)
        world.add_connection(
            connection=FixedConnection(
                parent=branch_root, child=Body(name=PrefixedName(name="leaf"))
            )
        )
        world.remove_branch_from_world(root=branch_root)

    assert world.kinematic_structure_entities == [root]


def test_a_lookup_finds_a_body_added_in_a_nested_block_after_an_earlier_lookup() -> (
    None
):
    world = World.create_with_root_body(root_body_name="root")
    child = Body(name=PrefixedName(name="child"))

    with world.modify_world():
        world.get_bodies_by_name(name="child")
        with world.modify_world():
            world.add_connection(
                connection=FixedConnection(parent=world.root, child=child)
            )
        found = world.get_bodies_by_name(name="child")

    assert found == [child]


# %% the root while a modification block is open


def test_the_root_stays_the_same_until_an_added_body_is_connected() -> None:
    world = World.create_with_root_body(root_body_name="root")
    [root] = world.bodies
    child = Body(name=PrefixedName(name="child"))

    with world.modify_world():
        world.add_body(body=child)
        root_before_connecting = world.root
        world.add_connection(
            connection=FixedConnection(parent=root_before_connecting, child=child)
        )

    assert root_before_connecting is root
    assert world.root is root


def test_a_body_connected_above_the_root_is_the_root_within_the_same_block() -> None:
    world = World.create_with_root_body(root_body_name="old_root")
    old_root = world.root
    new_root = Body(name=PrefixedName(name="new_root"))

    with world.modify_world():
        world.add_connection(
            connection=FixedConnection(parent=new_root, child=old_root)
        )
        root_within_the_block = world.root

    assert root_within_the_block is new_root


def test_a_world_with_two_roots_that_never_had_one_has_no_root() -> None:
    world = World()
    bodies = [Body(name=PrefixedName(name=name)) for name in ("first", "second")]

    with world.modify_world():
        for body in bodies:
            world.add_body(body=body)
        with pytest.raises(WorldHasNoUniqueRootError) as raised:
            world.root
        world.add_connection(
            connection=FixedConnection(parent=bodies[0], child=bodies[1])
        )

    assert raised.value.possible_roots == bodies


def test_the_root_can_be_read_while_a_body_is_only_partly_added() -> None:
    world = World.create_with_root_body(root_body_name="root")
    root = world.root
    child = Body(name=PrefixedName(name="child"))

    with world.modify_world():
        world.add_body(body=child)
        index_of_child = child.index
        child.index = None
        clear_memoization_cache(world)
        root_seen_by_another_thread = world.root
        child.index = index_of_child
        world.add_connection(connection=FixedConnection(parent=root, child=child))

    assert root_seen_by_another_thread is root
