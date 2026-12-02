"""
Tests for :class:`~cramph.reported_statechart.ReportedStatechart`, the copy of a
statechart rebuilt from the payloads a server reports it in.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import pytest
from typing_extensions import Any

from cramph.composites import (
    ChildChooserAccess,
    CompositeNodeChoosingItsChild,
    Sequence,
)
from cramph.context import StatechartContext
from cramph.reported_statechart import (
    NodeStatesPublisher,
    ReportedStatechart,
    StatechartPayloadKey,
)
from cramph.executor import StatechartExecutor
from cramph.monitors import CountTicks
from cramph.nodes_for_testing import ConstTrueNode
from cramph.statechart import Statechart
from krrood.adapters.json_serializer import to_json
from krrood_synchronization.messages import Sender

from .test_composite_node_choosing_its_child import ChooserAnsweringInTurn

# %% helpers


def _states_payload(
    *, executor: StatechartExecutor, publisher: NodeStatesPublisher, goal_id: int = 0
) -> dict[str, Any]:
    """
    :return: The states of the statechart of `executor`, as a server running it for the
        goal `goal_id` reports them through `publisher`, after a trip through a JSON
        string.
    """
    payload = {
        StatechartPayloadKey.GOAL_ID: goal_id,
        StatechartPayloadKey.NODE_STATES: to_json(
            publisher.report(
                statechart=executor.statechart, tick_count=executor.tick_count
            )
        ),
    }
    return json.loads(json.dumps(payload))


def _structure_payload(
    *, executor: StatechartExecutor, publisher: NodeStatesPublisher, goal_id: int = 0
) -> dict[str, Any]:
    """
    :return: The structure and the states of the statechart of `executor`, as a server
        running it for the goal `goal_id` reports them once it compiled.
    """
    return {
        **_states_payload(executor=executor, publisher=publisher, goal_id=goal_id),
        StatechartPayloadKey.STATECHART: json.loads(
            json.dumps(executor.statechart.create_structure_copy().to_json())
        ),
    }


@pytest.fixture
def publisher() -> NodeStatesPublisher:
    """
    :return: A publisher numbering the node states a server reports.
    """
    return NodeStatesPublisher(sender=Sender(node_name="server", process_id=0))


# %% following the payloads


def test_states_reported_before_any_structure_are_ignored(
    statechart_context: StatechartContext,
    statechart_executor: StatechartExecutor,
    publisher: NodeStatesPublisher,
) -> None:
    """
    States arriving before the structure belong to nodes the copy does not know yet.
    """
    statechart = Statechart(context=statechart_context)
    statechart.add_node(node=ConstTrueNode(name="running"))
    statechart_executor.compile(statechart=statechart)
    reported_statechart = ReportedStatechart()

    reported_statechart.take_over(
        payload=_states_payload(executor=statechart_executor, publisher=publisher)
    )

    assert reported_statechart.statechart is None


def test_states_of_a_goal_whose_structure_was_not_received_are_ignored(
    statechart_context: StatechartContext,
    statechart_executor: StatechartExecutor,
    publisher: NodeStatesPublisher,
) -> None:
    """
    The server compiled the next goal but never reported its structure, for example
    because compiling it failed, so its states name nodes the copy does not hold.
    """
    first_goal = Statechart(context=statechart_context)
    first_goal.add_node(node=ConstTrueNode(name="first"))
    statechart_executor.compile(statechart=first_goal)
    reported_statechart = ReportedStatechart()
    reported_statechart.take_over(
        payload=_structure_payload(executor=statechart_executor, publisher=publisher)
    )
    states_before = reported_statechart.statechart.life_cycle_state.data.tolist()
    next_goal = Statechart(context=statechart_context)
    next_goal.add_node(node=ConstTrueNode(name="next"))
    statechart_executor.compile(statechart=next_goal)

    reported_statechart.take_over(
        payload=_states_payload(
            executor=statechart_executor, publisher=publisher, goal_id=1
        )
    )

    assert reported_statechart.statechart.life_cycle_state.data.tolist() == (
        states_before
    )


def test_a_structure_received_twice_keeps_the_states_taken_over(
    statechart_context: StatechartContext,
    statechart_executor: StatechartExecutor,
    publisher: NodeStatesPublisher,
) -> None:
    """
    A follower subscribed twice receives every payload twice.
    """
    statechart = Statechart(context=statechart_context)
    statechart.add_node(node=ConstTrueNode(name="running"))
    statechart_executor.compile(statechart=statechart)
    payload = _structure_payload(executor=statechart_executor, publisher=publisher)
    reported_statechart = ReportedStatechart()

    reported_statechart.take_over(payload=payload)
    reported_statechart.take_over(payload=payload)

    assert (
        reported_statechart.statechart.life_cycle_state == statechart.life_cycle_state
    )


@dataclass(kw_only=True)
class ChoiceReportedWhileRunning:
    """
    A statechart whose node chose its child while it ran, and the copy rebuilt from the
    structure reported at compile time and the change blocks reported afterwards.
    """

    statechart: Statechart
    """
    The statechart that ran.
    """

    choosing_node: CompositeNodeChoosingItsChild
    """
    The node of :attr:`statechart` that chose its child.
    """

    reported_statechart: ReportedStatechart
    """
    The copy rebuilt from the payloads.
    """


@pytest.fixture
def choice_reported_while_running(
    statechart_context: StatechartContext,
    statechart_executor: StatechartExecutor,
    publisher: NodeStatesPublisher,
) -> ChoiceReportedWhileRunning:
    """
    A node that chooses its child once a delay ended, reported before and after it
    chose.
    """
    statechart_context.add_extension(
        extension=ChildChooserAccess(
            choosers=[ChooserAnsweringInTurn(children=[ConstTrueNode(name="chosen")])]
        )
    )
    statechart = Statechart(context=statechart_context)
    choosing_node = CompositeNodeChoosingItsChild(name="statement")
    statechart.add_node(
        node=Sequence(nodes=[CountTicks(name="delay", ticks=2), choosing_node])
    )
    statechart_executor.compile(statechart=statechart)
    reported_statechart = ReportedStatechart()
    reported_statechart.take_over(
        payload=_structure_payload(executor=statechart_executor, publisher=publisher)
    )
    reported_block_count = len(statechart.structure_change_recorder.change_blocks)

    for _ in range(4):
        statechart_executor.tick()
    reported_statechart.take_over(
        payload={
            **_states_payload(executor=statechart_executor, publisher=publisher),
            StatechartPayloadKey.CHANGE_BLOCKS: json.loads(
                json.dumps(
                    [
                        block.create_structure_copy().to_json()
                        for block in statechart.structure_change_recorder.change_blocks[
                            reported_block_count:
                        ]
                    ]
                )
            ),
        }
    )
    return ChoiceReportedWhileRunning(
        statechart=statechart,
        choosing_node=choosing_node,
        reported_statechart=reported_statechart,
    )


def test_the_copy_holds_the_children_chosen_while_the_statechart_runs(
    choice_reported_while_running: ChoiceReportedWhileRunning,
) -> None:
    """
    The child joined after the structure was reported, and its states follow.
    """
    statechart = choice_reported_while_running.statechart
    reported_statechart = choice_reported_while_running.reported_statechart

    assert [node.name for node in reported_statechart.statechart.nodes] == [
        node.name for node in statechart.nodes
    ]
    assert (
        reported_statechart.statechart.life_cycle_state == statechart.life_cycle_state
    )


def test_the_copy_reads_the_conditions_a_choice_gave_its_node(
    choice_reported_while_running: ChoiceReportedWhileRunning,
) -> None:
    """
    The node that chose succeeds once its child succeeds, although it joined the copy
    before it chose.
    """
    choosing_node = choice_reported_while_running.choosing_node
    reported_node = (
        choice_reported_while_running.reported_statechart.statechart.get_node_by_index(
            index=choosing_node.index
        )
    )

    assert [str(condition) for condition in reported_node.conditions] == [
        str(condition) for condition in choosing_node.conditions
    ]
