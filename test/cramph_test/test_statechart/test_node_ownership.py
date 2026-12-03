"""
Tests that every node has a framework that ticks it and every composite node a framework
that may change its children, and that a statechart lets only that framework change
them.
"""

from __future__ import annotations

import json

import pytest
from typing_extensions import Any

from cramph.composites import Sequence
from cramph.context import StatechartContext
from cramph.data_types import Framework, ObservationStateValue
from cramph.exceptions import (
    ChildrenOwnedByAnotherFrameworkError,
    TerminalNodeTickedByAFrameworkError,
)
from cramph.node import EndStatechart, ReadingFramework, StructureCopyCompositeNode
from cramph.nodes_for_testing import NodeSucceedingOnObservingTrue
from cramph.statechart import Statechart
from krrood.adapters.json_serializer import from_json, to_json
from semantic_digital_twin.world import World

# %% helpers


def through_json_string(*, document: dict[str, Any]) -> dict[str, Any]:
    """
    :return: `document` after a trip through a JSON string, as another process gets it.
    """
    return json.loads(json.dumps(document))


def statechart_of(*, framework: Framework | None) -> Statechart:
    """
    :return: An empty statechart that `framework` runs.
    """
    return Statechart(context=StatechartContext(world=World(), framework=framework))


def step(*, name: str) -> NodeSucceedingOnObservingTrue:
    """
    :return: A structure node, which succeeds once it observes True.
    """
    return NodeSucceedingOnObservingTrue(
        name=name, observation=ObservationStateValue.TRUE
    )


def read_by(*, statechart: Statechart, framework: Framework) -> Statechart:
    """
    :return: `statechart` as `framework` reads its whole document in another process.
    """
    return Statechart.from_json(
        data=through_json_string(document=statechart.to_json()),
        context=StatechartContext(world=World(), framework=framework),
        **ReadingFramework(reader=framework).create_kwargs(),
    )


def follow(*, statechart: Statechart, framework: Framework) -> Statechart:
    """
    :return: A statechart of `framework` that applied every change block of
        `statechart`.
    """
    follower = statechart_of(framework=framework)
    for block in statechart.structure_change_recorder.change_blocks:
        follower.apply_change_block_from_json(
            data=through_json_string(document=block.to_json()),
            **ReadingFramework(reader=framework).create_kwargs(),
        )
    return follower


def sequence_perception_ticks(
    *, structuring_framework: Framework | None = None
) -> Sequence:
    """
    :return: A sequence of two structure nodes that the perception framework ticks.
    """
    return Sequence(
        name="look around",
        nodes=[step(name="look left"), step(name="look right")],
        ticking_framework=Framework.ROBOKUDO,
        structuring_framework=structuring_framework,
    )


# %% who ticks a node


def test_a_structure_node_below_a_node_a_framework_ticks_names_no_framework() -> None:
    """
    Every framework builds and ticks the structure nodes of cramph, wherever they sit.
    """
    sequence = sequence_perception_ticks()
    statechart_of(framework=Framework.CORAPLEX).add_node(node=sequence)

    assert [child.ticking_framework for child in sequence.children] == [None, None]


def test_a_node_below_a_node_another_framework_ticks_keeps_its_own_framework() -> None:
    """
    The framework a node names outranks the one of the parent.
    """
    reaching = NodeSucceedingOnObservingTrue(
        name="reach",
        observation=ObservationStateValue.TRUE,
        ticking_framework=Framework.GISKARDPY,
    )
    sequence = Sequence(
        name="look and reach",
        nodes=[step(name="look"), reaching],
        ticking_framework=Framework.ROBOKUDO,
    )
    statechart_of(framework=Framework.CORAPLEX).add_node(node=sequence)

    assert [child.ticking_framework for child in sequence.children] == [
        None,
        reaching.ticking_framework,
    ]


def test_a_structure_node_below_a_node_another_framework_ticks_is_read_as_itself() -> (
    None
):
    """
    The reader holds a stand-in for the node it does not tick, and the structure nodes
    below it.
    """
    statechart = statechart_of(framework=Framework.CORAPLEX)
    statechart.add_node(node=sequence_perception_ticks())

    read = read_by(statechart=statechart, framework=Framework.GISKARDPY)

    assert [type(node) for node in read.nodes] == [
        StructureCopyCompositeNode,
        NodeSucceedingOnObservingTrue,
        NodeSucceedingOnObservingTrue,
    ]


def test_a_terminal_node_naming_a_ticking_framework_is_refused() -> None:
    """
    Every framework ends its statechart through the terminal nodes, so they name none.
    """
    with pytest.raises(TerminalNodeTickedByAFrameworkError):
        EndStatechart(name="end", ticking_framework=Framework.ROBOKUDO)


# %% who may change the children of a composite node


def test_a_composite_node_naming_no_structuring_framework_is_owned_by_its_ticking_framework() -> (
    None
):
    """
    The framework that ticks a composite node may change its children.
    """
    sequence = sequence_perception_ticks()

    assert sequence.structure_owner == sequence.ticking_framework


def test_a_composite_node_naming_a_structuring_framework_is_owned_by_it() -> None:
    """
    The framework holding what a choice is made from may change the children of a node
    another framework ticks.
    """
    sequence = sequence_perception_ticks(structuring_framework=Framework.CORAPLEX)

    assert sequence.structure_owner == Framework.CORAPLEX


def test_the_structure_owner_survives_a_trip_through_json() -> None:
    """
    A framework reading the node knows who may change its children.
    """
    sequence = sequence_perception_ticks(structuring_framework=Framework.CORAPLEX)
    statechart_of(framework=Framework.CORAPLEX).add_node(node=sequence)

    read = from_json(
        through_json_string(document=to_json(sequence)),
        **ReadingFramework(reader=Framework.ROBOKUDO).create_kwargs(),
    )

    assert read.structure_owner == sequence.structure_owner


@pytest.mark.parametrize("ticking_framework", [None, Framework.ROBOKUDO])
def test_a_structure_copy_keeps_the_structure_owner(
    ticking_framework: Framework | None,
) -> None:
    """
    The copy names the framework that may change the children of the node it copies.
    """
    sequence = Sequence(
        name="steps",
        nodes=[step(name="first")],
        ticking_framework=ticking_framework,
        structuring_framework=Framework.CORAPLEX,
    )
    statechart = statechart_of(framework=Framework.CORAPLEX)
    statechart.add_node(node=sequence)

    copy = statechart.create_structure_copy().get_node_by_index(index=sequence.index)

    assert copy.structure_owner == sequence.structure_owner


def test_a_framework_may_not_change_the_children_of_a_node_another_framework_owns() -> (
    None
):
    """
    The motion framework cannot add a step to a sequence the perception framework ticks.
    """
    sequence = sequence_perception_ticks()
    statechart = statechart_of(framework=Framework.GISKARDPY)
    statechart.add_node(node=sequence)

    with pytest.raises(ChildrenOwnedByAnotherFrameworkError):
        sequence.add_node(node=step(name="look up"))


def test_a_refused_change_of_children_leaves_the_statechart_usable() -> None:
    """
    The change is refused before anything changed, so the statechart is not broken.
    """
    sequence = sequence_perception_ticks()
    statechart = statechart_of(framework=Framework.GISKARDPY)
    statechart.add_node(node=sequence)

    with pytest.raises(ChildrenOwnedByAnotherFrameworkError):
        sequence.add_node(node=step(name="look up"))

    statechart.check_not_broken()
    assert [child.name for child in sequence.children] == ["look left", "look right"]


def test_the_owning_framework_may_change_the_children() -> None:
    """
    The perception framework adds a step to a sequence it ticks.
    """
    sequence = sequence_perception_ticks()
    statechart = statechart_of(framework=Framework.ROBOKUDO)
    statechart.add_node(node=sequence)

    sequence.add_node(node=(looking_up := step(name="look up")))

    assert sequence.children[-1] is looking_up


def test_a_refused_removal_leaves_the_statechart_usable() -> None:
    """
    The motion framework cannot remove a step of a sequence the perception framework
    ticks, and the statechart stays as it was.
    """
    sequence = sequence_perception_ticks()
    statechart = statechart_of(framework=Framework.GISKARDPY)
    statechart.add_node(node=sequence)

    with pytest.raises(ChildrenOwnedByAnotherFrameworkError):
        statechart.remove_node(node=sequence.children[1])

    statechart.check_not_broken()
    assert [child.name for child in sequence.children] == ["look left", "look right"]


def test_a_refused_replacement_leaves_the_statechart_usable() -> None:
    """
    The motion framework cannot replace a step of a sequence the perception framework
    ticks, and the statechart stays as it was.
    """
    sequence = sequence_perception_ticks()
    statechart = statechart_of(framework=Framework.GISKARDPY)
    statechart.add_node(node=sequence)

    with pytest.raises(ChildrenOwnedByAnotherFrameworkError):
        statechart.replace(node=sequence.children[0], replacement=step(name="look up"))

    statechart.check_not_broken()
    assert [child.name for child in sequence.children] == ["look left", "look right"]


def test_any_framework_may_change_the_children_of_a_node_no_framework_owns() -> None:
    """
    A node naming no framework is changed as before.
    """
    sequence = Sequence(name="steps", nodes=[step(name="first")])
    statechart = statechart_of(framework=Framework.GISKARDPY)
    statechart.add_node(node=sequence)

    sequence.add_node(node=(second := step(name="second")))

    assert sequence.children[-1] is second


def test_a_statechart_naming_no_framework_may_change_the_children_of_every_node() -> (
    None
):
    """
    A statechart that runs every node in its own process changes them as before.
    """
    sequence = sequence_perception_ticks()
    statechart = statechart_of(framework=None)
    statechart.add_node(node=sequence)

    sequence.add_node(node=(looking_up := step(name="look up")))

    assert sequence.children[-1] is looking_up


def test_a_framework_adds_a_node_another_framework_owns_with_its_children() -> None:
    """
    The framework sending a statechart builds every node in it, including the children a
    node takes while it joins.
    """
    sequence = sequence_perception_ticks()

    statechart_of(framework=Framework.CORAPLEX).add_node(node=sequence)

    assert [child.name for child in sequence.children] == ["look left", "look right"]


def test_a_framework_follows_the_change_of_children_the_owner_made() -> None:
    """
    A framework that does not own a node takes over the changes its owner made to it.
    """
    owner = statechart_of(framework=Framework.ROBOKUDO)
    owner.add_node(node=(sequence := sequence_perception_ticks()))
    sequence.add_node(node=step(name="look up"))

    follower = follow(statechart=owner, framework=Framework.GISKARDPY)

    assert [child.name for child in follower.nodes[0].children] == [
        "look left",
        "look right",
        "look up",
    ]


def test_a_framework_adds_the_nodes_the_owner_wrote_below_its_node() -> None:
    """
    Nodes the owner added below a node it ticks reach a framework that read the
    statechart before.
    """
    owner = statechart_of(framework=Framework.ROBOKUDO)
    owner.add_node(node=(sequence := sequence_perception_ticks()))
    reader = read_by(statechart=owner, framework=Framework.GISKARDPY)
    first_new_index = len(owner.nodes)
    sequence.add_node(node=step(name="look up"))

    reader.add_nodes_from_json(
        data=through_json_string(
            document=owner.nodes_from_to_json(first_node_index=first_new_index)
        ),
        **ReadingFramework(reader=Framework.GISKARDPY).create_kwargs(),
    )

    assert [child.name for child in reader.nodes[0].children] == [
        child.name for child in sequence.children
    ]


def test_a_framework_follows_the_owner_removing_a_child_and_its_parent() -> None:
    """
    The owner removes a step and then its sequence in one block, which holds no change
    of the children of the sequence.
    """
    owner = statechart_of(framework=Framework.ROBOKUDO)
    owner.add_node(node=(sequence := sequence_perception_ticks()))
    with owner.modify():
        owner.remove_node(node=sequence.children[1])
        owner.remove_node(node=sequence)

    assert follow(statechart=owner, framework=Framework.GISKARDPY).nodes == []
