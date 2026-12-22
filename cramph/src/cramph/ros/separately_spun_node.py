"""
A ROS node beside another one whose callbacks run while the other node is busy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from threading import Thread

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node

# %% a node with a thread of its own


@dataclass(kw_only=True)
class SeparatelySpunNode:
    """
    A node in the namespace of another node, spun by a thread of its own, so that its
    messages never wait behind the callbacks of the other node, whose executor can be
    out of free threads for seconds.
    """

    owner: Node
    """
    The node whose name, namespace and context :attr:`node` takes over.
    """

    name_suffix: str
    """
    What the name of :attr:`node` adds to the name of :attr:`owner`.
    """

    node: Node = field(init=False)
    """
    The node to publish and subscribe on.
    """

    executor: SingleThreadedExecutor = field(init=False)
    """
    Executor that serves nothing but :attr:`node`.
    """

    thread: Thread = field(init=False)
    """
    Thread that spins :attr:`executor`.
    """

    is_stopped: bool = field(init=False, default=False)
    """
    Whether :meth:`stop` was called.
    """

    def __post_init__(self) -> None:
        """
        Create :attr:`node` beside :attr:`owner` and start spinning it on
        :attr:`thread`.
        """
        self.node = rclpy.create_node(
            f"{self.owner.get_name()}_{self.name_suffix}",
            context=self.owner.context,
            namespace=self.owner.get_namespace(),
            start_parameter_services=False,
        )
        self.executor = SingleThreadedExecutor(context=self.owner.context)
        self.executor.add_node(self.node)
        self.thread = Thread(
            target=self.executor.spin,
            daemon=True,
            name=f"{self.node.get_name()} spin",
        )
        self.thread.start()

    @property
    def has_failed(self) -> bool:
        """
        Whether :attr:`thread` ended because a callback raised, rather than because the
        node was stopped or ROS shut down.
        """
        return (
            not self.thread.is_alive()
            and not self.is_stopped
            and self.owner.context.ok()
        )

    def stop(self) -> None:
        """
        Stop the thread and destroy the node with everything created on it.

        Does nothing if already stopped.
        """
        self.is_stopped = True
        self.executor.shutdown()
        self.thread.join()
        self.node.destroy_node()
