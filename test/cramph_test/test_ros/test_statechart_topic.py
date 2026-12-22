"""
Tests that copies of a statechart in different processes stay in step over the one ROS
topic all statechart updates travel on.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from rclpy.node import Node

from krrood.adapters.exceptions import ClassNotSerializableError
from typing_extensions import Iterator

from cramph.composites import (
    ChildChooserAccess,
    CompositeNodeChoosingItsChild,
    Sequence,
)
from cramph.context import StatechartContext
from cramph.executor import StatechartExecutor
from cramph.monitors import CountTicks
from cramph.nodes_for_testing import ConstTrueNode
from cramph.ros.statechart_topic import (
    StatechartSynchronizerOnTopic,
    StatechartTopic,
    TickedStatechartSynchronizerOnTopic,
)
from cramph.statechart import Statechart
from krrood_synchronization.messages import Sender, StreamPosition

from ...krrood_synchronization_test.dataset.counter_peers import (
    ReadingNoSerializerKnows,
)
from ...krrood_synchronization_test.test_topic_synchronizer import (
    unique_topic,
    wait_until,
)
from ..test_statechart.test_composite_node_choosing_its_child import (
    ChooserAnsweringInTurn,
)
from ..test_statechart.test_statechart_changes import (
    node_arriving_at_once,
    structure,
)
from ..test_statechart.test_statechart_stream import copy_from_document

# %% fixtures


@dataclass(kw_only=True)
class TwoProcessesOnTheTopic:
    """
    A process that runs a statechart and one that follows it, each with a connection of
    its own to the statechart topic.
    """

    executor: StatechartExecutor
    """
    Ticks the statechart of the running process.
    """

    running: TickedStatechartSynchronizerOnTopic
    """
    Keeps the statechart :attr:`executor` compiles in step.
    """

    following: StatechartSynchronizerOnTopic
    """
    Keeps the copy of the following process in step.
    """


def running_statechart(*, context: StatechartContext) -> Statechart:
    """
    :return: A node that chooses its child once a delay ended, so that the statechart
        changes its structure while it runs.
    """
    context.add_extension(
        extension=ChildChooserAccess(
            choosers=[ChooserAnsweringInTurn(children=[ConstTrueNode(name="chosen")])]
        )
    )
    statechart = Statechart(context=context)
    statechart.add_node(
        node=Sequence(
            nodes=[
                CountTicks(name="delay", ticks=2),
                CompositeNodeChoosingItsChild(name="statement"),
            ]
        )
    )
    return statechart


@pytest.fixture
def two_processes(
    rclpy_node: Node, statechart_context: StatechartContext
) -> Iterator[TwoProcessesOnTheTopic]:
    """
    Two processes on a topic no other test uses, before the statechart compiled.
    """
    topic_name = unique_topic(scenario="statechart")
    running_topic = StatechartTopic(node=rclpy_node, topic_name=topic_name)
    following_topic = StatechartTopic(node=rclpy_node, topic_name=topic_name)
    running = TickedStatechartSynchronizerOnTopic(
        sender=Sender(node_name="running", process_id=1), topic=running_topic
    )
    following = StatechartSynchronizerOnTopic(
        sender=Sender(node_name="following", process_id=2), topic=following_topic
    )
    yield TwoProcessesOnTheTopic(
        executor=StatechartExecutor(context=statechart_context, extensions=[running]),
        running=running,
        following=following,
    )
    running_topic.close()
    following_topic.close()


def follow_and_compile(
    *, processes: TwoProcessesOnTheTopic, statechart: Statechart
) -> None:
    """
    Let the following process follow a copy of `statechart` built from its document,
    then compile `statechart` in the running process.
    """
    processes.following.start_synchronizing(
        statechart=copy_from_document(statechart=statechart)
    )
    processes.executor.compile(statechart=statechart)


def has_caught_up(*, processes: TwoProcessesOnTheTopic) -> bool:
    """
    :return: Whether the following process applied everything the running one
        published.
    """
    return processes.following.has_caught_up_with(
        position=processes.running.latest_published_position
    )


# %% following


def test_a_copy_in_another_process_follows_the_running_statechart(
    two_processes: TwoProcessesOnTheTopic, statechart_context: StatechartContext
) -> None:
    statechart = running_statechart(context=statechart_context)
    follow_and_compile(processes=two_processes, statechart=statechart)

    for _ in range(4):
        two_processes.executor.tick()

    assert wait_until(condition=lambda: has_caught_up(processes=two_processes))
    copy = two_processes.following.statechart
    assert structure(statechart=copy) == structure(statechart=statechart)
    assert copy.life_cycle_state == statechart.life_cycle_state


def test_a_copy_follows_the_next_statechart_it_is_given(
    two_processes: TwoProcessesOnTheTopic, statechart_context: StatechartContext
) -> None:
    follow_and_compile(
        processes=two_processes,
        statechart=running_statechart(context=statechart_context),
    )
    next_statechart = Statechart(context=statechart_context)
    next_statechart.add_node(node=ConstTrueNode(name="next"))

    follow_and_compile(processes=two_processes, statechart=next_statechart)
    next_statechart.add_node(node=node_arriving_at_once(name="added"))
    two_processes.executor.tick()

    assert wait_until(condition=lambda: has_caught_up(processes=two_processes))
    assert structure(statechart=two_processes.following.statechart) == structure(
        statechart=next_statechart
    )


def test_the_updates_of_a_statechart_nobody_follows_are_ignored(
    two_processes: TwoProcessesOnTheTopic, statechart_context: StatechartContext
) -> None:
    statechart = running_statechart(context=statechart_context)
    follow_and_compile(processes=two_processes, statechart=statechart)
    unfollowed = TickedStatechartSynchronizerOnTopic(
        sender=Sender(node_name="unfollowed", process_id=1),
        topic=two_processes.running.topic,
    )
    unfollowed_statechart = Statechart(context=statechart_context)
    unfollowed.start_synchronizing(statechart=unfollowed_statechart)
    unfollowed_statechart.add_node(node=node_arriving_at_once(name="unfollowed"))

    unfollowed.publish_changes(tick_count=0)
    two_processes.executor.tick()

    assert wait_until(condition=lambda: has_caught_up(processes=two_processes))
    assert structure(statechart=two_processes.following.statechart) == structure(
        statechart=statechart
    )


# %% an update that cannot be applied


def test_an_update_that_cannot_be_applied_counts_as_a_divergence(
    two_processes: TwoProcessesOnTheTopic, statechart_context: StatechartContext
) -> None:
    """
    It is received on the thread that spins the node, which must keep running.
    """
    statechart = running_statechart(context=statechart_context)
    two_processes.following.start_synchronizing(
        statechart=copy_from_document(statechart=statechart)
    )
    statechart.add_node(node=node_arriving_at_once(name="never published"))
    two_processes.executor.compile(statechart=statechart)

    assert wait_until(
        condition=lambda: (
            two_processes.following.divergence_from(
                publisher=two_processes.running.origin
            )
            is not None
        )
    )


# %% an update that cannot be sent


def test_an_update_that_cannot_be_sent_leaves_its_position_to_the_next(
    two_processes: TwoProcessesOnTheTopic, statechart_context: StatechartContext
) -> None:
    """
    Otherwise the following process would count the update as lost.
    """
    follow_and_compile(
        processes=two_processes,
        statechart=running_statechart(context=statechart_context),
    )
    published_before = two_processes.running.latest_published_position

    with pytest.raises(ClassNotSerializableError):
        two_processes.running.publish(
            message=ReadingNoSerializerKnows(
                position=StreamPosition(origin=two_processes.running.origin)
            )
        )

    assert two_processes.running.latest_published_position == published_before
