"""
The ROS 2 topic the messages about running one statechart in the processes of several
frameworks travel on, see :mod:`cramph.statechart_run`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import std_msgs.msg
from rclpy.node import Node
from rclpy.publisher import Publisher
from rclpy.subscription import Subscription
from typing_extensions import Self

from cramph.ros.separately_spun_node import SeparatelySpunNode
from cramph.ros.statechart_fetching import StatechartFetchServer
from cramph.ros.statechart_presence import StatechartPresence
from cramph.ros.statechart_topic import (
    StatechartTopic,
    StatechartTopicName,
    TickedStatechartSynchronizerOnTopic,
)
from cramph.statechart_run import StatechartRunChannel, StatechartRunInitiator
from krrood.adapters.json_serializer import JSONData
from krrood.patterns.called_positionally import called_positionally
from semantic_digital_twin.adapters.ros.world_synchronizer import WorldSynchronizer
from semantic_digital_twin.world import World

# %% the topic


@dataclass(kw_only=True)
class StatechartRunTopic(StatechartRunChannel):
    """
    A process's connection to the peers it runs statecharts with, over a topic relative
    to the namespace of :attr:`node`: only the peers of one namespace run a statechart
    together.
    """

    node: Node
    """
    The node of the process, which names the namespace of the topic.
    """

    topic_name: str = StatechartTopicName.RUNS
    """
    The topic the messages travel on.
    """

    queue_size: int = 100
    """
    How many messages the topic keeps for a subscriber that has not taken them yet.
    """

    message_node: SeparatelySpunNode = field(init=False)
    """
    Sends and receives the messages, so none waits while :attr:`node` is busy: the end
    of a run that arrives late makes its peer look gone.
    """

    publisher: Publisher | None = field(init=False, default=None)
    """
    Sends the messages of this process; ``None`` once closed.
    """

    subscription: Subscription | None = field(init=False, default=None)
    """
    Receives the messages of every process, this one included; ``None`` once closed.
    """

    def __post_init__(self) -> None:
        """
        Publish and subscribe the topic on :attr:`message_node`.
        """
        self.message_node = SeparatelySpunNode(
            owner=self.node, name_suffix="statechart_runs"
        )
        self.publisher = self.message_node.node.create_publisher(
            std_msgs.msg.String, self.topic_name, self.queue_size
        )
        self.subscription = self.message_node.node.create_subscription(
            std_msgs.msg.String,
            self.topic_name,
            self.receive_message,
            self.queue_size,
        )

    @property
    def has_stopped_receiving(self) -> bool:
        return self.message_node.has_failed

    def _transmit(self, *, content: JSONData) -> None:
        self.publisher.publish(std_msgs.msg.String(data=json.dumps(content)))

    @called_positionally
    def receive_message(self, message: std_msgs.msg.String) -> None:
        """
        Hand a message arriving on the topic to the peers of this process, see
        :meth:`~cramph.statechart_run.StatechartRunChannel.receive`.
        """
        self.receive(content=json.loads(message.data))

    def close(self) -> None:
        """
        Stop publishing and subscribing the topic.

        Does nothing if already closed.
        """
        self.message_node.stop()
        self.subscription = None
        self.publisher = None


# %% initiating runs


@dataclass(kw_only=True)
class StatechartRunInitiatorOnTopics(StatechartRunInitiator):
    """
    An initiator connected to its peers by ROS topics, which also serves the snapshot of
    the statechart it runs to the processes that join it, such as an inspector.
    """

    channel: StatechartRunTopic
    """
    Carries the messages to the other peers.
    """

    presence: StatechartPresence
    """
    Announces the run and tells which peers left.
    """

    synchronizer: TickedStatechartSynchronizerOnTopic
    """
    Keeps the copy of this process in step with the others.
    """

    fetch_server: StatechartFetchServer
    """
    Serves the snapshot of the running statechart.
    """

    @classmethod
    def from_node(cls, *, node: Node, world: World) -> Self:
        """
        :param node: The node the topics are published and subscribed on.
        :param world: The world the statecharts run in, whose synchronizer names this
            peer and whose changes the peers wait for before they compile.
        :return: An initiator on the topics of `node`.
        """
        world_synchronizer = WorldSynchronizer.from_world(world=world)
        sender = world_synchronizer.origin.sender
        synchronizer = TickedStatechartSynchronizerOnTopic(
            sender=sender,
            topic=StatechartTopic(node=node),
            required_participants=[world_synchronizer],
        )
        return cls(
            sender=sender,
            channel=StatechartRunTopic(node=node),
            presence=StatechartPresence(node=node, peer=sender),
            synchronizer=synchronizer,
            fetch_server=StatechartFetchServer(node=node, synchronizer=synchronizer),
        )

    def close(self) -> None:
        """
        Withdraw from the topics and stop announcing and serving the statechart, see
        :meth:`StatechartRunInitiator.close`.
        """
        self.fetch_server.close()
        self.presence.stop()
        self.channel.close()
        self.synchronizer.topic.close()
