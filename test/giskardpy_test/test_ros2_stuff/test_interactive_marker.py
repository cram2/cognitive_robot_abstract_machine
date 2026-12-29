"""
Tests for pairing the root links and tip links of the interactive marker tool.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from cramph.context import StatechartContext
from cramph.data_types import Framework
from giskardpy.exceptions import UnpairedKinematicChainParametersError
from giskardpy.middleware.ros2.scripts.tools.interactive_marker import (
    InteractiveMarkerNode,
    RootTipPair,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.world_entity import Body

# %% pairing root links with tip links

ROOT_LINKS = ["map", "arm_mount_left_link"]
"""
Root links of two chains, used to pair against a matching and a mismatched tip list.
"""

TIP_LINKS = ["right_hand_tcp", "left_hand_tcp"]
"""
Tip links belonging to :data:`ROOT_LINKS`, in the same order.
"""


def test_endpoints_are_paired_by_index():
    chains = RootTipPair.pair_up(root_links=ROOT_LINKS, tip_links=TIP_LINKS)

    assert chains == [
        RootTipPair(root_link=ROOT_LINKS[0], tip_link=TIP_LINKS[0]),
        RootTipPair(root_link=ROOT_LINKS[1], tip_link=TIP_LINKS[1]),
    ]


def test_more_root_links_than_tip_links_raises():
    with pytest.raises(UnpairedKinematicChainParametersError):
        RootTipPair.pair_up(root_links=ROOT_LINKS, tip_links=TIP_LINKS[:1])


def test_more_tip_links_than_root_links_raises():
    with pytest.raises(UnpairedKinematicChainParametersError):
        RootTipPair.pair_up(root_links=ROOT_LINKS[:1], tip_links=TIP_LINKS)


# %% finding the bodies of the chains


@dataclass(kw_only=True)
class ExecutorOnWorld:
    """
    Stands in for the executor that runs the motions: it holds the world its context was
    built on.
    """

    context: StatechartContext
    """
    The context whose world holds the bodies of the chains.
    """


@dataclass(kw_only=True)
class MarkerNodeWithoutRos(InteractiveMarkerNode):
    """
    A marker node that does not connect to ROS when it is created.
    """

    def __post_init__(self) -> None:
        pass


def test_a_marker_is_made_for_the_bodies_of_its_chain_in_the_world_of_the_executor() -> (
    None
):
    world = World()
    root = Body(name=PrefixedName(name="root"))
    tip = Body(name=PrefixedName(name="tip"))
    with world.modify_world():
        world.add_connection(connection=FixedConnection(parent=root, child=tip))
    chain = RootTipPair(root_link=str(root.name), tip_link=str(tip.name))
    node = MarkerNodeWithoutRos(chains=[chain])
    node.markers = {}
    node.giskard = ExecutorOnWorld(
        context=StatechartContext(world=world, framework=Framework.CORAPLEX)
    )

    node._initialize_markers()

    [marker] = node.markers.values()
    assert (marker.root_body, marker.tip_body) == (root, tip)
