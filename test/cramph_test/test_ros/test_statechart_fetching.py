"""
Tests that a process joins a statechart another process runs, as an
inspector does:

it fetches the snapshot the running process serves and follows the
statechart topic from there on, missing none of the updates published
meanwhile.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import timedelta
from uuid import uuid4

import pytest
from rclpy.node import Node
from typing_extensions import Iterator

from cramph.context import StatechartContext
from cramph.executor import StatechartExecutor
from cramph.ros.exceptions import StatechartNotServedError
from cramph.ros.statechart_fetching import (
    StatechartFetchClient,
    StatechartFetchServer,
)
from cramph.ros.statechart_topic import (
    StatechartObserverOnTopic,
    StatechartTopic,
    TickedStatechartSynchronizerOnTopic,
)
from krrood_synchronization.messages import Sender

from ...krrood_synchronization_test.test_topic_synchronizer import (
    unique_topic,
    wait_until,
)
from ..test_statechart.test_statechart_changes import structure
from .test_statechart_topic import running_statechart

# %% fixtures


@dataclass(kw_only=True)
class RunningAndJoiningProcess:
    """
    A process that runs a statechart and serves its snapshot, and one that joins it,
    each with a connection of its own to the statechart topic.
    """

    executor: StatechartExecutor
    """
    Ticks the statechart of the running process.
    """

    running: TickedStatechartSynchronizerOnTopic
    """
    Keeps the statechart :attr:`executor` compiles in step.
    """

    joining: StatechartObserverOnTopic
    """
    Observes the statechart of the running process.
    """

    stop_ticking: threading.Event = field(default_factory=threading.Event)
    """
    Ends the ticks of :meth:`tick_in_background`.
    """

    def tick_until_stopped(self, *, period: timedelta) -> None:
        """
        Tick :attr:`executor` every `period` until :attr:`stop_ticking` is set.
        """
        while not self.stop_ticking.wait(timeout=period.total_seconds()):
            self.executor.tick()

    def tick_in_background(
        self, *, period: timedelta = timedelta(seconds=0.05)
    ) -> threading.Thread:
        """
        :return: A started thread that runs :meth:`tick_until_stopped`.
        """
        ticking = threading.Thread(
            target=self.tick_until_stopped, kwargs={"period": period}
        )
        ticking.start()
        return ticking


@pytest.fixture
def running_and_joining(
    rclpy_node: Node, statechart_context: StatechartContext
) -> Iterator[RunningAndJoiningProcess]:
    """
    The two processes on a topic no other test uses, the running one with its statechart
    compiled and serving snapshots that wait for its ticks at most a short time.
    """
    topic_name = unique_topic(scenario="joining")
    running_topic = StatechartTopic(node=rclpy_node, topic_name=topic_name)
    joining_topic = StatechartTopic(node=rclpy_node, topic_name=topic_name)
    running = TickedStatechartSynchronizerOnTopic(
        sender=Sender(node_name=f"running_{uuid4().hex}", process_id=1),
        topic=running_topic,
    )
    server = StatechartFetchServer(
        node=rclpy_node,
        synchronizer=running,
        answer_timeout=timedelta(seconds=0.3),
    )
    joining = StatechartObserverOnTopic(
        sender=Sender(node_name="joining", process_id=2),
        topic=joining_topic,
        fetch_client=StatechartFetchClient(node=rclpy_node),
    )
    executor = StatechartExecutor(context=statechart_context, extensions=[running])
    executor.compile(statechart=running_statechart(context=statechart_context))
    yield RunningAndJoiningProcess(executor=executor, running=running, joining=joining)
    server.close()
    running_topic.close()
    joining_topic.close()


# %% joining


def test_a_process_joining_a_running_statechart_holds_its_later_structure_and_states(
    running_and_joining: RunningAndJoiningProcess,
) -> None:
    running_and_joining.executor.tick()
    ticking = running_and_joining.tick_in_background()

    running_and_joining.joining.join(
        peer=running_and_joining.running.sender,
        statechart_id=running_and_joining.executor.statechart.statechart_id,
    )
    assert wait_until(condition=lambda: running_and_joining.executor.tick_count > 6)
    running_and_joining.stop_ticking.set()
    ticking.join()

    running = running_and_joining.executor.statechart
    joined = running_and_joining.joining
    assert wait_until(
        condition=lambda: joined.has_caught_up_with(
            position=running_and_joining.running.latest_published_position
        )
    )
    assert structure(statechart=joined.statechart) == structure(statechart=running)
    assert joined.statechart.life_cycle_state == running.life_cycle_state


def test_a_process_that_no_longer_ticks_serves_no_snapshot(
    running_and_joining: RunningAndJoiningProcess,
) -> None:
    with pytest.raises(StatechartNotServedError):
        running_and_joining.joining.join(
            peer=running_and_joining.running.sender,
            statechart_id=running_and_joining.executor.statechart.statechart_id,
        )
