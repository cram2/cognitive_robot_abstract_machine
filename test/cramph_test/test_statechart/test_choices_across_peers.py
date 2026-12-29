"""
Tests that the children a peer chooses for the nodes it ticks reach the copy of a peer
ticking those children, which runs them without a chooser of its own.
"""

from __future__ import annotations


from cramph.composites import (
    ChildChooser,
    ChildChooserAccess,
    CompositeNodeChoosingItsChild,
    Parallel,
)
from cramph.context import StatechartContext
from cramph.data_types import Framework, LifeCycleValue, ObservationStateValue
from cramph.monitors import CountTicks
from cramph.node import StatechartNode
from cramph.nodes_for_testing import NodeSucceedingOnObservingTrue
from cramph.statechart import Statechart
from semantic_digital_twin.world import World

from .test_composite_node_choosing_its_child import (
    ChooserAnsweringInTurn,
    ChooserGivingUpOnItsChildren,
    ChooserHandingTheOthersTheirChildren,
)
from .test_partitioned_ticking import TwoPeers

# %% helpers


def motion_succeeding_at_once(name: str) -> NodeSucceedingOnObservingTrue:
    """
    :return: A node the motion framework ticks, succeeding on the tick after it starts.
    """
    return NodeSucceedingOnObservingTrue(
        name=name,
        observation=ObservationStateValue.TRUE,
        ticking_framework=Framework.GISKARDPY,
    )


def peers_choosing_with(
    *, chooser: ChildChooser, choosing_nodes: list[StatechartNode]
) -> TwoPeers:
    """
    :param chooser: Chooses on the plan peer, the only peer that has a chooser.
    :param choosing_nodes: The top-level nodes of the statechart, which the plan peer
        ticks.
    :return: Both peers of the statechart, compiled.
    """
    context = StatechartContext(world=World(), framework=Framework.CORAPLEX)
    context.add_extension(extension=ChildChooserAccess(choosers=[chooser]))
    statechart = Statechart(context=context)
    statechart.add_nodes(nodes=choosing_nodes)
    return TwoPeers.from_plan_statechart(statechart=statechart)


def child_names(*, node: StatechartNode) -> list[str]:
    """
    :return: The names of the children of `node`, in order.
    """
    return [child.name for child in node.children]


# %% the motion peer runs what the plan peer chose


def test_the_motion_peer_runs_the_child_the_plan_peer_chose() -> None:
    peers = peers_choosing_with(
        chooser=ChooserAnsweringInTurn(children=[motion_succeeding_at_once("child")]),
        choosing_nodes=[CompositeNodeChoosingItsChild(name="choosing")],
    )

    peers.tick_in_turn(rounds=8)

    for peer in (peers.plan, peers.motion):
        choosing = peer.node_named(name="choosing")
        assert child_names(node=choosing) == ["child"]
        assert choosing.life_cycle_state == LifeCycleValue.SUCCEEDED
    assert (
        peers.motion.statechart.last_observation_state[
            peers.motion.node_named(name="child")
        ]
        == ObservationStateValue.TRUE
    )


def test_the_motion_peer_leaves_the_choice_to_the_plan_peer() -> None:
    """
    The motion peer has no chooser, and never ticks the node choosing its child.
    """
    peers = peers_choosing_with(
        chooser=ChooserAnsweringInTurn(children=[]),
        choosing_nodes=[CompositeNodeChoosingItsChild(name="choosing")],
    )

    for _ in range(3):
        peers.motion.executor.tick()

    choosing = peers.motion.node_named(name="choosing")
    assert choosing.children == []
    assert choosing.life_cycle_state == LifeCycleValue.NOT_STARTED


def test_the_motion_peer_gives_up_on_a_child_whose_failure_monitor_fired() -> None:
    peers = peers_choosing_with(
        chooser=ChooserGivingUpOnItsChildren(
            children=[
                NodeSucceedingOnObservingTrue(
                    name="undecided",
                    observation=ObservationStateValue.UNKNOWN,
                    ticking_framework=Framework.GISKARDPY,
                ),
                motion_succeeding_at_once("chosen again"),
            ],
            failure_monitors=[[CountTicks(name="timeout", ticks=2)], []],
        ),
        choosing_nodes=[CompositeNodeChoosingItsChild(name="choosing")],
    )

    peers.tick_in_turn(rounds=12)

    assert [
        peers.motion.node_named(name=name).life_cycle_state
        for name in ("undecided", "chosen again", "choosing")
    ] == [LifeCycleValue.FAILED, LifeCycleValue.SUCCEEDED, LifeCycleValue.SUCCEEDED]


# %% several nodes choosing together


def test_children_handed_to_parallel_branches_start_together_on_the_motion_peer() -> (
    None
):
    branches = [CompositeNodeChoosingItsChild(name=f"branch {i}") for i in range(2)]
    chooser = ChooserHandingTheOthersTheirChildren(
        children={
            branch: motion_succeeding_at_once(f"child of {branch.name}")
            for branch in branches
        }
    )
    peers = peers_choosing_with(
        chooser=chooser, choosing_nodes=[Parallel(name="branches", nodes=branches)]
    )

    peers.tick_in_turn(rounds=8)

    history = peers.motion.statechart.state_history
    start_ticks = {
        history.get_current_run_ticks_of_node(
            node=peers.motion.node_named(name=f"child of branch {i}")
        ).start_tick
        for i in range(2)
    }
    assert len(start_ticks) == 1
    assert chooser.asked_nodes == [branches[0]]
    assert [
        peers.motion.node_named(name=branch.name).life_cycle_state
        for branch in branches
    ] == [LifeCycleValue.SUCCEEDED] * 2
