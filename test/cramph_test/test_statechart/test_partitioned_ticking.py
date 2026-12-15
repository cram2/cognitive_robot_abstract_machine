"""
Tests that two copies of one statechart, each ticked by a framework of its own, tick
only the nodes of their framework and take over the states of the other's nodes from its
updates.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import timedelta

import pytest

from cramph.causal_edges import ObservationEdges, WorldAccessOfNodes
from cramph.composites import Sequence
from cramph.context import StatechartContext
from cramph.data_types import Framework, LifeCycleValue, ObservationStateValue
from cramph.exceptions import NodeWithoutTickingFrameworkError
from cramph.executor import StatechartExecutor
from cramph.node import EndStatechart, ReadingFramework, StatechartNode
from cramph.node_runs import StatechartRuns
from cramph.nodes_for_testing import NodeSucceedingOnObservingTrue
from cramph.statechart import Statechart
from cramph.world_access import WorldAccess
from semantic_digital_twin.world import World

from ..dataset.statechart_stream_mimics import (
    FloatVariableTrackerOfAnotherProcess,
    NodeReachingAGoal,
    NodeSettingAGoalWhenItStarts,
    TickedSynchronizerPublishingIntoList,
)
from .test_required_context_extensions import NodeRequiringAnExtension
from .test_statechart_stream import deliver, unstarted_ticked_synchronizer

# %% two peers ticking one statechart


@dataclass(kw_only=True)
class Peer:
    """
    A process of one framework ticking its copy of a shared statechart.
    """

    statechart: Statechart
    """
    The copy of this process.
    """

    executor: StatechartExecutor
    """
    Ticks the nodes of the framework of this process.
    """

    synchronizer: TickedSynchronizerPublishingIntoList
    """
    Publishes the changes of this copy and applies those of the other peer.
    """

    def node_named(self, *, name: str) -> StatechartNode:
        """
        :return: The node of this copy called `name`.
        """
        [node] = [node for node in self.statechart.nodes if node.name == name]
        return node


def start_peer(*, statechart: Statechart) -> Peer:
    """
    :return: A peer ticking `statechart` as the framework of its context, compiled.
    """
    synchronizer = unstarted_ticked_synchronizer(
        node_name=f"{statechart.context.framework} process"
    )
    executor = StatechartExecutor(context=statechart.context, extensions=[synchronizer])
    executor.compile(statechart=statechart)
    return Peer(statechart=statechart, executor=executor, synchronizer=synchronizer)


def copy_in(*, framework: Framework, statechart: Statechart) -> Statechart:
    """
    :return: The copy a process of `framework` reads from the document of `statechart`.
    """
    return Statechart.from_json(
        data=json.loads(json.dumps(statechart.to_json())),
        context=StatechartContext(world=World(), framework=framework),
        **ReadingFramework(reader=framework).create_kwargs(),
        **FloatVariableTrackerOfAnotherProcess().create_kwargs(),
    )


@dataclass(kw_only=True)
class TwoPeers:
    """
    A statechart the plan framework builds and ticks, and a motion framework ticking its
    own nodes in a copy.
    """

    plan: Peer
    """
    The peer that built the statechart.
    """

    motion: Peer
    """
    The peer that ticks the motion nodes.
    """

    @classmethod
    def from_plan_statechart(cls, *, statechart: Statechart) -> TwoPeers:
        """
        :param statechart: The statechart the plan framework built.
        :return: The plan peer ticking `statechart` and the motion peer ticking the copy
            the plan peer handed over once it compiled.
        """
        plan = start_peer(statechart=statechart)
        motion = start_peer(
            statechart=copy_in(framework=Framework.GISKARDPY, statechart=statechart)
        )
        motion.synchronizer.record_applied(
            position=plan.synchronizer.mark_handed_over()
        )
        return cls(plan=plan, motion=motion)

    def tick_in_turn(self, *, rounds: int) -> None:
        """
        Tick each peer once per round, handing each the updates of the other before its
        tick.
        """
        for _ in range(rounds):
            deliver(publisher=self.motion.synchronizer, receiver=self.plan.synchronizer)
            self.plan.executor.tick()
            deliver(publisher=self.plan.synchronizer, receiver=self.motion.synchronizer)
            self.motion.executor.tick()


@pytest.fixture
def two_peers() -> TwoPeers:
    """
    A sequence of a motion step, which the motion framework ticks, and a plan step,
    which the plan framework ticks with the sequence, followed by the end of the
    statechart.
    """
    statechart = Statechart(
        context=StatechartContext(world=World(), framework=Framework.CORAPLEX)
    )
    sequence = Sequence(
        name="steps",
        nodes=[
            NodeSucceedingOnObservingTrue(
                name="motion step",
                observation=ObservationStateValue.TRUE,
                ticking_framework=Framework.GISKARDPY,
            ),
            NodeSucceedingOnObservingTrue(
                name="plan step", observation=ObservationStateValue.TRUE
            ),
        ],
    )
    statechart.add_node(node=sequence)
    end = EndStatechart()
    statechart.add_node(node=end)
    end.start_condition = sequence.is_succeeded
    return TwoPeers.from_plan_statechart(statechart=statechart)


# %% ticking only the nodes of the own framework


def test_a_sequence_whose_steps_two_peers_tick_runs_to_its_end(
    two_peers: TwoPeers,
) -> None:
    two_peers.tick_in_turn(rounds=10)

    for peer in (two_peers.plan, two_peers.motion):
        assert [
            peer.node_named(name=name).life_cycle_state
            for name in ("steps", "motion step", "plan step")
        ] == [LifeCycleValue.SUCCEEDED] * 3


def test_both_peers_end_the_statechart(two_peers: TwoPeers) -> None:
    """
    Every framework ticks the end of the statechart, reading the states the other peer
    published.
    """
    two_peers.tick_in_turn(rounds=10)

    assert two_peers.plan.statechart.is_ended()
    assert two_peers.motion.statechart.is_ended()


def test_a_node_another_peer_ticks_keeps_its_state_through_the_ticks_of_this_peer(
    two_peers: TwoPeers,
) -> None:
    """
    Without the updates of the plan peer, the motion peer never starts the sequence,
    although nothing keeps a top-level node from starting.
    """
    for _ in range(5):
        two_peers.motion.executor.tick()

    assert (
        two_peers.motion.node_named(name="steps").life_cycle_state
        == LifeCycleValue.NOT_STARTED
    )


def test_a_node_waits_for_the_update_of_the_peer_ticking_the_node_it_reads(
    two_peers: TwoPeers,
) -> None:
    """
    The plan step starts once the plan peer took over the success of the motion step,
    which arrives with the update after the tick of the motion peer.
    """
    for _ in range(5):
        two_peers.plan.executor.tick()
    deliver(
        publisher=two_peers.plan.synchronizer,
        receiver=two_peers.motion.synchronizer,
    )
    for _ in range(5):
        two_peers.motion.executor.tick()
    plan_step_before_the_update = two_peers.plan.node_named(
        name="plan step"
    ).life_cycle_state

    deliver(
        publisher=two_peers.motion.synchronizer,
        receiver=two_peers.plan.synchronizer,
    )
    two_peers.plan.executor.tick()

    assert plan_step_before_the_update == LifeCycleValue.NOT_STARTED
    assert (
        two_peers.plan.node_named(name="plan step").life_cycle_state
        != LifeCycleValue.NOT_STARTED
    )


# %% float variables a node of another peer writes


@pytest.fixture
def two_peers_passing_on_a_goal() -> TwoPeers:
    """
    A sequence of a plan step that sets a goal when it starts and a motion step that
    reaches that goal.
    """
    statechart = Statechart(
        context=StatechartContext(world=World(), framework=Framework.CORAPLEX)
    )
    measuring = NodeSettingAGoalWhenItStarts(name="measure goal")
    statechart.add_node(
        node=Sequence(
            name="steps",
            nodes=[
                measuring,
                NodeReachingAGoal(
                    name="reach goal",
                    goal=measuring.goal,
                    expected_goal=measuring.goal_when_started,
                    ticking_framework=Framework.GISKARDPY,
                ),
            ],
        )
    )
    return TwoPeers.from_plan_statechart(statechart=statechart)


def test_a_node_reads_the_variable_a_node_of_another_peer_set(
    two_peers_passing_on_a_goal: TwoPeers,
) -> None:
    two_peers_passing_on_a_goal.tick_in_turn(rounds=10)

    assert (
        two_peers_passing_on_a_goal.motion.node_named(
            name="reach goal"
        ).life_cycle_state
        == LifeCycleValue.SUCCEEDED
    )


# %% what a peer compiles


def test_a_peer_compiles_without_what_the_nodes_of_another_peer_require() -> None:
    """
    Only the framework ticking a node needs the context extensions it requires.
    """
    statechart = Statechart(
        context=StatechartContext(world=World(), framework=Framework.CORAPLEX)
    )
    statechart.add_node(
        node=NodeRequiringAnExtension(
            name="motion step",
            observation=ObservationStateValue.TRUE,
            ticking_framework=Framework.GISKARDPY,
        )
    )

    peer = start_peer(statechart=statechart)

    assert peer.statechart.compiler.is_compiled


# %% what a peer publishes


def test_a_peer_publishes_the_states_of_the_nodes_its_framework_ticks(
    two_peers: TwoPeers,
) -> None:
    two_peers.plan.synchronizer.take_published()
    two_peers.motion.synchronizer.take_published()
    two_peers.tick_in_turn(rounds=1)
    two_peers.motion.statechart.observation_state[
        two_peers.motion.node_named(name="motion step")
    ] = ObservationStateValue.FALSE

    [update] = two_peers.motion.synchronizer.take_unpublished_updates(tick_count=1)

    assert update.node_states.node_ids == [
        node._node_id
        for node in two_peers.motion.statechart.nodes
        if node.is_ticked_by(framework=Framework.GISKARDPY)
    ]


def test_a_peer_keeps_the_states_of_its_own_nodes_when_another_peer_reports_them(
    two_peers: TwoPeers,
) -> None:
    """
    Every framework ticks the end of the statechart, so both peers report it.
    """
    two_peers.tick_in_turn(rounds=10)
    end = two_peers.plan.node_named(name=EndStatechart().name)
    two_peers.plan.statechart.life_cycle_state[end] = LifeCycleValue.NOT_STARTED
    two_peers.motion.statechart.observation_state[
        two_peers.motion.node_named(name="motion step")
    ] = ObservationStateValue.FALSE
    two_peers.motion.synchronizer.publish_changes(tick_count=11)

    deliver(
        publisher=two_peers.motion.synchronizer,
        receiver=two_peers.plan.synchronizer,
    )
    two_peers.plan.synchronizer.apply_ready_messages()

    assert two_peers.plan.statechart.life_cycle_state[end] == (
        LifeCycleValue.NOT_STARTED
    )


# %% lost updates


def test_a_peer_takes_over_the_states_of_a_lost_update_once_they_are_repeated(
    two_peers: TwoPeers,
) -> None:
    """
    A peer repeats the states of its nodes although they did not change, so that the
    other peers catch up with the states an update lost on the way carried.
    """
    two_peers.plan.synchronizer.node_states_repeat_period = timedelta(0)
    two_peers.plan.executor.tick()
    two_peers.plan.synchronizer.take_published()

    two_peers.plan.executor.tick()
    deliver(
        publisher=two_peers.plan.synchronizer, receiver=two_peers.motion.synchronizer
    )
    two_peers.motion.executor.tick()

    assert (
        two_peers.motion.node_named(name="steps").life_cycle_state
        == two_peers.plan.node_named(name="steps").life_cycle_state
        == LifeCycleValue.RUNNING
    )


# %% causal edges a peer reads from its copy


def test_a_peer_knows_nothing_of_what_a_node_another_peer_ticks_does_to_the_world(
    two_peers: TwoPeers,
) -> None:
    """
    The plan peer never builds the motion step, although the step ran in its copy.
    """
    two_peers.tick_in_turn(rounds=10)
    runs = StatechartRuns(statechart=two_peers.plan.statechart)

    access = WorldAccessOfNodes(runs=runs)

    assert access[two_peers.plan.node_named(name="motion step")] == WorldAccess()


def test_a_peer_reads_no_observation_edges_from_a_node_another_peer_ticks(
    two_peers: TwoPeers,
) -> None:
    """
    The observation of the motion step exists only in the copy of the motion peer, and
    the observations the plan peer built read no other node.
    """
    two_peers.tick_in_turn(rounds=10)
    runs = StatechartRuns(statechart=two_peers.plan.statechart)

    edges = ObservationEdges().find_edges(
        runs=runs, access=WorldAccessOfNodes(runs=runs)
    )

    assert edges == []


# %% a node naming no ticking framework


def test_whether_a_framework_ticks_a_node_naming_none_is_unknown() -> None:
    node = NodeSucceedingOnObservingTrue(
        name="unnamed", observation=ObservationStateValue.TRUE
    )

    with pytest.raises(NodeWithoutTickingFrameworkError):
        node.is_ticked_by(framework=Framework.CORAPLEX)


def test_every_node_is_ticked_by_a_copy_naming_no_framework() -> None:
    node = NodeSucceedingOnObservingTrue(
        name="unnamed", observation=ObservationStateValue.TRUE
    )

    assert node.is_ticked_by(framework=None)


def test_a_terminal_node_is_ticked_by_every_framework() -> None:
    assert EndStatechart().is_ticked_by(framework=Framework.GISKARDPY)
