"""
Tests that the processes of three frameworks run one statechart together over ROS
topics, and that only the peers of one namespace answer an offer.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import timedelta
from uuid import uuid4

import pytest
import rclpy
from rclpy.node import Node
from typing_extensions import Iterator

from cramph.context import StatechartContext
from cramph.data_types import Framework, LifeCycleValue
from cramph.executor import RealTimePacer, StatechartExecutor
from cramph.ros.statechart_runs import (
    StatechartRunInitiatorOnTopics,
    StatechartRunTopic,
)
from cramph.ros.statechart_topic import (
    StatechartTopic,
    StatechartTopicName,
    TickedStatechartSynchronizerOnTopic,
)
from cramph.statechart_run import StatechartRunInitiator
from krrood_synchronization.messages import Sender
from semantic_digital_twin.adapters.ros.world_synchronizer import WorldSynchronizer
from semantic_digital_twin.world import World

from ..dataset.statechart_run_mimics import (
    PresenceNamingDepartedPeers,
    TickingParticipantOfAnotherProcess,
)
from ..test_statechart.test_statechart_run import compile_steps

# %% the processes of three frameworks on the topics


@dataclass(kw_only=True)
class ProcessOnTheTopics:
    """
    The process of one framework, connected to the others by the topics of a test.
    """

    framework: Framework
    """
    The framework of the process.
    """

    sender: Sender
    """
    The peer the process is.
    """

    run_topic: StatechartRunTopic
    """
    Carries the messages of runs.
    """

    update_topic: StatechartTopic
    """
    Carries the updates of the copies.
    """

    synchronizer: TickedStatechartSynchronizerOnTopic
    """
    Keeps the copy of the process in step.
    """

    executor: StatechartExecutor
    """
    Ticks the nodes of :attr:`framework`.
    """

    presence: PresenceNamingDepartedPeers = field(
        default_factory=PresenceNamingDepartedPeers
    )
    """
    Tells that no peer left.
    """

    def close(self) -> None:
        """
        Withdraw from the topics.
        """
        self.run_topic.close()
        self.update_topic.close()


@dataclass(kw_only=True)
class TopicsOfATest:
    """
    Topics no other test uses, and the processes connected by them.
    """

    node: Node
    """
    The node every process publishes and subscribes on.
    """

    run_topic_name: str = field(default_factory=lambda: f"runs_{uuid4().hex}")
    """
    The topic of the messages of runs, relative to the namespace of :attr:`node`.
    """

    update_topic_name: str = field(default_factory=lambda: f"/updates_{uuid4().hex}")
    """
    The topic of the updates of the copies.
    """

    processes: list[ProcessOnTheTopics] = field(default_factory=list)
    """
    The processes started.
    """

    stopped: threading.Event = field(default_factory=threading.Event)
    """
    Set to stop every participant serving offers.
    """

    def start_process(
        self, *, framework: Framework, process_id: int
    ) -> ProcessOnTheTopics:
        """
        :return: A process of `framework`, ticking 100 times a second.
        """
        sender = Sender(node_name=f"{framework.value} process", process_id=process_id)
        update_topic = StatechartTopic(
            node=self.node, topic_name=self.update_topic_name
        )
        synchronizer = TickedStatechartSynchronizerOnTopic(
            sender=sender, topic=update_topic
        )
        process = ProcessOnTheTopics(
            framework=framework,
            sender=sender,
            run_topic=StatechartRunTopic(
                node=self.node, topic_name=self.run_topic_name
            ),
            update_topic=update_topic,
            synchronizer=synchronizer,
            executor=StatechartExecutor(
                context=StatechartContext(
                    world=World(), framework=framework, tick_duration=0.01
                ),
                extensions=[synchronizer],
                pacer=RealTimePacer(),
            ),
        )
        self.processes.append(process)
        return process

    def serve(self, *, framework: Framework, process_id: int) -> ProcessOnTheTopics:
        """
        :return: A process of `framework` taking part in every offered run on a thread
            of its own.
        """
        process = self.start_process(framework=framework, process_id=process_id)
        participant = TickingParticipantOfAnotherProcess(
            sender=process.sender,
            framework=framework,
            channel=process.run_topic,
            presence=process.presence,
            executor=process.executor,
            synchronizer=process.synchronizer,
            start_timeout=timedelta(seconds=5),
        )
        threading.Thread(
            target=participant.serve,
            kwargs=dict(stopped=self.stopped, poll_interval=timedelta(seconds=0.01)),
            daemon=True,
        ).start()
        return process

    def close(self) -> None:
        """
        Stop serving and withdraw every process from the topics.
        """
        self.stopped.set()
        for process in self.processes:
            process.close()


@pytest.fixture
def topics(rclpy_node: Node) -> Iterator[TopicsOfATest]:
    """
    :return: Topics no other test uses, closed after the test.
    """
    connected = TopicsOfATest(node=rclpy_node)
    yield connected
    connected.close()


# %% running together


def test_three_frameworks_run_a_statechart_together_over_the_topics(
    topics: TopicsOfATest,
) -> None:
    topics.serve(framework=Framework.ROBOKUDO, process_id=2)
    topics.serve(framework=Framework.SEGMIND, process_id=3)
    plan = topics.start_process(framework=Framework.CORAPLEX, process_id=1)
    statechart = compile_steps(executor=plan.executor)

    StatechartRunInitiator(
        sender=plan.sender,
        channel=plan.run_topic,
        presence=plan.presence,
        synchronizer=plan.synchronizer,
        answer_timeout=timedelta(seconds=10),
        end_timeout=timedelta(seconds=10),
    ).run(executor=plan.executor)

    assert statechart.is_ended()
    assert [
        node.life_cycle_state
        for node in statechart.nodes
        if node.name in ("perception step", "segmentation step", "plan step")
    ] == [LifeCycleValue.SUCCEEDED] * 3


# %% one namespace per robot


def test_the_peers_of_a_robot_meet_in_the_namespace_of_its_nodes() -> None:
    if not rclpy.ok():
        rclpy.init()
    node = rclpy.create_node("peer", namespace="robot_a")
    run_topic = StatechartRunTopic(node=node)

    assert run_topic.subscription.topic_name == (
        f"/robot_a/{StatechartTopicName.RUNS.value}"
    )

    run_topic.close()
    node.destroy_node()


# %% an initiator built from a node


@pytest.fixture
def initiator_on_topics(rclpy_node: Node) -> Iterator[StatechartRunInitiatorOnTopics]:
    """
    :return: An initiator on the topics of the node of the test, closed after it.
    """
    world = World()
    WorldSynchronizer(node=rclpy_node, _world=world)
    initiator = StatechartRunInitiatorOnTopics.from_node(node=rclpy_node, world=world)
    yield initiator
    initiator.close()


def test_an_initiator_built_from_a_node_is_named_after_the_synchronizer_of_the_world(
    initiator_on_topics: StatechartRunInitiatorOnTopics,
) -> None:
    assert initiator_on_topics.sender == initiator_on_topics.synchronizer.sender


def test_an_initiator_built_from_a_node_serves_the_namespace_of_the_node(
    initiator_on_topics: StatechartRunInitiatorOnTopics,
    rclpy_node: Node,
) -> None:
    assert initiator_on_topics.channel.node is rclpy_node


def test_closing_an_initiator_withdraws_its_run_topic(
    initiator_on_topics: StatechartRunInitiatorOnTopics,
) -> None:
    initiator_on_topics.close()

    assert initiator_on_topics.channel.subscription is None
    assert initiator_on_topics.channel.publisher is None
