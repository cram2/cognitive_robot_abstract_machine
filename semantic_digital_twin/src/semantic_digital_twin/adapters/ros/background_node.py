"""
A process-local ROS node with its own executor and spin thread, shared by every library
in the process.

This module owns the node's lifecycle, for applications that do not run a node of their
own: it creates, registers, spins and shuts it down. Finding topics, waiting for messages
and calling services through a node belongs to
:class:`~semantic_digital_twin.adapters.ros.ros_graph.RosGraph`.
"""

from __future__ import annotations

import functools
import traceback
from contextlib import suppress
from threading import RLock, Thread
from time import sleep

import rclpy
from rclpy.action import ActionClient
from rclpy.exceptions import InvalidHandle
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from semantic_digital_twin.adapters.ros.node_registry import ROSNodeRegistry

executor: MultiThreadedExecutor | None = None
spinner_thread: Thread | None = None


# ROS2 Jazzy race condition fix for ActionClient
# See https://github.com/ros2/rclpy/issues/1589
_original_action_client_init = ActionClient.__init__


@functools.wraps(_original_action_client_init)
def _patched_action_client_init(self, *args, **kwargs):
    if not hasattr(self, "_lock"):
        self._lock = RLock()
    _original_action_client_init(self, *args, **kwargs)


ActionClient.__init__ = _patched_action_client_init


def get_node() -> Node:
    """
    Return the process-local ROS node started by :func:`init_node`.

    The node is stored in the lifecycle-neutral semantic digital twin registry so that
    all libraries in this process resolve the same object. Consumers may use the node,
    but must not destroy it, change its executor ownership, or shut down its context.

    :return: The registered ROS node.
    :raises ROSNodeNotRegisteredError: If :func:`init_node` has not registered a node.
    """
    return ROSNodeRegistry().get()


def spinner_thread_target(node: Node, own_executor: MultiThreadedExecutor) -> None:
    """
    Thread that runs a multithreaded executor in the background, until ROS is shut down
    or :func:`shutdown` takes the executor away. An entity destroyed while the executor
    waits on it does not end the thread.

    :param node: The node registered for shared access.
    :param own_executor: The executor that spins the node, registered as
        :data:`executor`.
    """
    try:
        while rclpy.ok() and executor is own_executor:
            # InvalidHandle means another thread destroyed an entity of the node while the
            # executor built its wait set; the next spin no longer sees that entity.
            with suppress(InvalidHandle):
                own_executor.spin_once(timeout_sec=0.1)
            # Needed: without this pause the threads start choking and everything becomes
            # slower. Do not remove it, not even to raise the callback throughput.
            sleep(0.001)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    except Exception:
        traceback.print_exc()
    # Avoid touching a destroyed node during shutdown
    try:
        node.get_logger().info(f"{node.get_name()} died.")
    except Exception:
        pass


def init_node(node_name: str) -> None:
    """
    Initialize the shared ROS node, executor, and spin thread once.

    This module owns the complete lifecycle. The node is registered before consumers can
    access it and remains registered until :func:`shutdown` stops the executor. Calling
    this function again while the node is registered is a no-op.

    :param node_name: Name of the node to create.
    """
    global executor, spinner_thread
    registry = ROSNodeRegistry()
    if registry.has_node():
        return
    if not rclpy.ok():
        rclpy.init()
    node = Node(node_name)
    registry.register(node=node)
    # Registered before the spin thread starts, so a shutdown right after this call
    # already finds the executor to take away.
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    spinner_thread = Thread(
        target=spinner_thread_target,
        args=(node, executor),
        daemon=True,
        name=f"{node.get_name()} spin",
    )
    spinner_thread.start()


def shutdown() -> None:
    """
    Cleanly shut down the ROS runtime started by :func:`init_node`.

    Node users must already have stopped. The registration is cleared before the node is
    destroyed, as required by the shared-node contract. This also avoids invalid handles
    on subsequent initializations.
    """
    global executor, spinner_thread

    registry = ROSNodeRegistry()
    node = registry.get() if registry.has_node() else None

    # The spin thread runs for as long as its executor is the registered one, so it has
    # stopped spinning by the time the executor is shut down.
    spun_executor = executor
    executor = None
    if spinner_thread is not None:
        spinner_thread.join(2.0)
    if spun_executor is not None:
        spun_executor.shutdown()
    if node is not None:
        registry.clear(expected_node=node)
        node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()

    spinner_thread = None
