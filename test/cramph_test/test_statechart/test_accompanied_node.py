"""
Tests a node running alongside companions that do not decide when it is done.
"""

from __future__ import annotations

from cramph.composites import AccompaniedNode, Sequence
from cramph.data_types import LifeCycleValue, ObservationStateValue
from cramph.executor import StatechartExecutor
from cramph.node import EndStatechart, StatechartNode
from cramph.nodes_for_testing import (
    ConstFalseNode,
    ConstTrueNode,
    NodeFailingOnObservingFalse,
)
from cramph.statechart import Statechart

# %% helpers


def run_in_sequence(
    *, statechart_executor: StatechartExecutor, node: StatechartNode, ticks: int
) -> Sequence:
    """
    :param statechart_executor: The executor to run on.
    :param node: The node to run as the only step of a sequence.
    :param ticks: How many ticks to run at most.
    :return: The sequence, after it ended or `ticks` ran out.
    """
    statechart = Statechart(context=statechart_executor.context)
    root = Sequence(name="root", nodes=[node])
    statechart.add_node(node=root)
    statechart.add_node(node=EndStatechart.when_true(node=root))
    statechart_executor.compile(statechart=statechart)
    for _ in range(ticks):
        if statechart_executor.statechart.is_ended():
            break
        statechart_executor.tick()
    return root


# %% what decides the goal


def test_succeeds_once_its_main_node_is_at_its_goal_whatever_its_companions_observe(
    statechart_executor: StatechartExecutor,
) -> None:
    companion = ConstFalseNode(name="companion")
    accompanied = AccompaniedNode(
        name="accompanied",
        main_node=ConstTrueNode(name="main"),
        companion_nodes=[companion],
    )

    root = run_in_sequence(
        statechart_executor=statechart_executor, node=accompanied, ticks=30
    )

    assert root.life_cycle_state == LifeCycleValue.SUCCEEDED
    assert accompanied.life_cycle_state == LifeCycleValue.SUCCEEDED


def test_companions_at_their_goals_do_not_end_it(
    statechart_executor: StatechartExecutor,
) -> None:
    accompanied = AccompaniedNode(
        name="accompanied",
        main_node=ConstFalseNode(name="main"),
        companion_nodes=[ConstTrueNode(name="companion")],
    )

    run_in_sequence(statechart_executor=statechart_executor, node=accompanied, ticks=10)

    assert accompanied.life_cycle_state == LifeCycleValue.RUNNING


def test_companions_run_alongside_the_main_node(
    statechart_executor: StatechartExecutor,
) -> None:
    companion = ConstTrueNode(name="companion")
    accompanied = AccompaniedNode(
        name="accompanied",
        main_node=ConstFalseNode(name="main"),
        companion_nodes=[companion],
    )

    run_in_sequence(statechart_executor=statechart_executor, node=accompanied, ticks=10)

    assert companion.life_cycle_state == LifeCycleValue.RUNNING


def test_fails_once_its_main_node_failed(
    statechart_executor: StatechartExecutor,
) -> None:
    accompanied = AccompaniedNode(
        name="accompanied",
        main_node=NodeFailingOnObservingFalse(
            name="main", observation=ObservationStateValue.FALSE
        ),
        companion_nodes=[ConstTrueNode(name="companion")],
    )

    run_in_sequence(statechart_executor=statechart_executor, node=accompanied, ticks=30)

    assert accompanied.life_cycle_state == LifeCycleValue.FAILED
