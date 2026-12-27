"""
The pouring scenes the motion statechart tests share.
"""

from __future__ import annotations

import pytest

from semantic_digital_twin.datastructures.definitions import StaticJointState
from semantic_digital_twin.robots.tracy import Tracy
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body

from .pouring_scene import PourableContainer, PouringSetup


@pytest.fixture
def pouring_setup() -> PouringSetup:
    """
    The scene and controller settings the pouring tests share.
    """
    return PouringSetup()


@pytest.fixture
def tracy_transfer_world(
    tracy_world_copy: World, pouring_setup: PouringSetup
) -> tuple[World, PourableContainer, PourableContainer, Body]:
    """
    Tracy with both arms parked, then a full source cup held upright in its left
    gripper, pre-tilted, and an empty receiving cup on the table coupled to it.

    :return:``(world, source_cup, receiving_cup, left_tool_frame)``
    """
    world = tracy_world_copy
    [tracy] = world.get_semantic_annotations_by_type(semantic_annotation_type=Tracy)
    for arm in (tracy.left_arm, tracy.right_arm):
        arm.get_joint_state_by_type(state_type=StaticJointState.PARK).apply_to(
            world=world
        )
    left_tool_frame = world.get_body_by_name(name="l_gripper_tool_frame")
    pouring_setup.move_left_tool_upright(world=world, left_tool_frame=left_tool_frame)
    source_cup = pouring_setup.grasp_cup(
        world=world, left_tool_frame=left_tool_frame, name="source_cup"
    )
    receiving_cup = pouring_setup.place_receiving_cup(world=world)
    receiving_cup.receive_outflow_from(source=source_cup)
    pouring_setup.pre_tilt_left_wrist(world=world)
    return world, source_cup, receiving_cup, left_tool_frame


@pytest.fixture
def tracy_pouring_world(
    tracy_transfer_world: tuple[World, PourableContainer, PourableContainer, Body],
) -> World:
    """
    The world of :func:`tracy_transfer_world`.
    """
    return tracy_transfer_world[0]
