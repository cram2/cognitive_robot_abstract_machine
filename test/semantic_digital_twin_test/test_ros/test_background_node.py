from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
from threading import Event
from unittest.mock import patch

import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.guard_condition import GuardCondition
from rclpy.node import Node
from rclpy.waitable import NumberOfEntities, Waitable
from typing_extensions import Any

from semantic_digital_twin.adapters.ros import background_node

# %% shutting down


def test_the_spin_thread_has_ended_before_ros_is_shut_down() -> None:
    """
    Shutting down stops the spin thread itself, so that it no longer runs when the node
    it spins is destroyed and ROS is shut down below it.
    """
    background_node.init_node("node_shut_down_by_the_test")
    spin_thread = background_node.spinner_thread
    spin_thread_was_alive = []
    shut_ros_down = rclpy.shutdown

    def record_then_shut_ros_down() -> None:
        spin_thread_was_alive.append(spin_thread.is_alive())
        shut_ros_down()

    with patch.object(rclpy, "shutdown", side_effect=record_then_shut_ros_down):
        background_node.shutdown()

    assert spin_thread_was_alive == [False]


def test_the_spin_thread_has_ended_before_its_executor_is_shut_down() -> None:
    """
    Shutting down stops the spin thread before it shuts its executor down, so the thread
    never spins an executor that is already shut down.
    """
    background_node.init_node("node_whose_executor_the_test_shuts_down")
    spin_thread = background_node.spinner_thread
    spin_thread_was_alive = []
    shut_executor_down = MultiThreadedExecutor.shutdown

    def record_then_shut_executor_down(
        executor: MultiThreadedExecutor, *args, **kwargs
    ) -> bool:
        spin_thread_was_alive.append(spin_thread.is_alive())
        return shut_executor_down(executor, *args, **kwargs)

    with patch.object(
        MultiThreadedExecutor,
        "shutdown",
        autospec=True,
        side_effect=record_then_shut_executor_down,
    ):
        background_node.shutdown()

    assert spin_thread_was_alive == [False]


# %% entities destroyed while the node spins


@dataclass(kw_only=True, eq=False)
class WaitableDestroyedWhileWaitedOn(Waitable):
    """
    A waitable whose handle is destroyed once the executor has entered it and is adding
    it to its wait set, as when another thread destroys an entity of the spinning node.
    """

    node: Node
    """
    The node the waitable belongs to.
    """

    handle_owner: GuardCondition = field(init=False)
    """
    Owns the handle that is destroyed the first time the waitable joins a wait set.
    """

    destroyed: Event = field(init=False, default_factory=Event)
    """
    Set once the handle was destroyed while the executor waited on it.
    """

    def __post_init__(self) -> None:
        super().__init__(self.node.default_callback_group)
        self.handle_owner = GuardCondition(
            callback=None, callback_group=None, context=self.node.context
        )

    def add_to_wait_set(self, wait_set: Any) -> None:
        if self.destroyed.is_set():
            return
        self.handle_owner.destroy()
        self.destroyed.set()
        with self.handle_owner.handle:
            pass

    def is_ready(self, wait_set: Any) -> bool:
        return False

    def take_data(self) -> None:
        return None

    async def execute(self, taken_data: None) -> None:
        return None

    def get_num_entities(self) -> NumberOfEntities:
        return NumberOfEntities()


def test_the_node_is_still_spun_after_a_handle_was_destroyed_while_it_was_waited_on(
    init_background_node,
) -> None:
    """
    An entity another thread destroys while the executor builds its wait set ends only
    that spin, so the node's callbacks keep running afterwards.
    """
    node = background_node.get_node()
    waitable = WaitableDestroyedWhileWaitedOn(node=node)
    node.add_waitable(waitable)
    assert waitable.destroyed.wait(timeout=timedelta(seconds=5).total_seconds())

    timer_fired = Event()
    node.create_timer(timedelta(milliseconds=10).total_seconds(), timer_fired.set)

    assert timer_fired.wait(timeout=timedelta(seconds=5).total_seconds())
