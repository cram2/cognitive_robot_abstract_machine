"""
What a closed Giskard and its client leave in the ROS graph.

A Giskard left in the graph keeps answering the offers of later peers, so they could run
their statecharts with it instead of with the live one.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from time import monotonic, sleep

from rclpy.node import Node
from typing_extensions import Callable

from semantic_digital_twin.adapters.ros import background_node

from .test_integration_stretch import StretchTester

# %% the ROS graph as a test sees it


@dataclass(kw_only=True)
class ObservedRosGraph:
    """
    The ROS graph as seen from one node, which takes in a change only after a moment.
    """

    observer: Node
    """
    The node whose view of the graph is read.
    """

    settling_time: timedelta = timedelta(seconds=5)
    """
    How long a change may take to show up in the view of :attr:`observer`.
    """

    def published_topics(self, *, node_name: str) -> list[str]:
        """
        :return: The topics the node called ``node_name`` publishes on.
        """
        return [
            topic_name
            for topic_name, _ in self.observer.get_publisher_names_and_types_by_node(
                node_name, self.observer.get_namespace()
            )
        ]

    def wait_until(self, *, condition: Callable[[], bool]) -> None:
        """
        Return once ``condition`` holds or :attr:`settling_time` has passed.
        """
        deadline = monotonic() + self.settling_time.total_seconds()
        while not condition() and monotonic() < deadline:
            sleep(0.01)


# %% closing a Giskard and its client


def test_a_closed_giskard_and_its_client_leave_the_graph(init_background_node) -> None:
    """
    The client's node is destroyed by closing it, so it has to disappear from the graph,
    and the node Giskard answers offered runs on has to disappear with Giskard.
    """
    graph = ObservedRosGraph(observer=background_node.get_node())
    tester = StretchTester()
    client_node_name = tester.client_node.get_name()
    run_topic = tester.giskard.statechart_run_topic
    run_node_name = run_topic.message_node.node.get_name()
    run_topic_name = run_topic.publisher.topic_name
    graph.wait_until(
        condition=lambda: (
            run_node_name in graph.observer.get_node_names()
            and run_topic_name in graph.published_topics(node_name=run_node_name)
        )
    )
    assert run_topic_name in graph.published_topics(node_name=run_node_name)

    tester.close()
    graph.wait_until(
        condition=lambda: (
            not {client_node_name, run_node_name} & set(graph.observer.get_node_names())
        )
    )

    assert client_node_name not in graph.observer.get_node_names()
    assert run_node_name not in graph.observer.get_node_names()
