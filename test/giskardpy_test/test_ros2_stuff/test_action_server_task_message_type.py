"""
The ROS action an :class:`ActionServerTask` calls is the one its class binds, and its
goal and result messages are that action's.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from nav2_msgs.action import NavigateToPose
from typing_extensions import Any

from giskardpy.motion_statechart.ros2_nodes.action_servers import (
    Action,
    ActionGoal,
    ActionResult,
    ActionResultResponse,
    ActionServerTask,
    NavigateActionServerTask,
)
from krrood.exceptions import UnboundGenericParameter

# %% a task binding no action


@dataclass(eq=False, repr=False, kw_only=True)
class ActionLeftUnbound(ActionServerTask[Action]):
    """
    A task that keeps the action it calls a type parameter.
    """

    def build_action_goal(self) -> None:
        self._action_goal = None

    def is_goal_reached(self, *, result: Any) -> bool:
        return True


# %% reading the action


def test_a_task_calls_the_action_its_class_binds() -> None:
    assert NavigateActionServerTask.message_type is NavigateToPose


def test_a_task_binding_no_action_calls_none() -> None:
    with pytest.raises(UnboundGenericParameter):
        ActionLeftUnbound.message_type


def test_a_task_binding_no_action_cannot_be_instantiated() -> None:
    with pytest.raises(UnboundGenericParameter):
        ActionLeftUnbound(action_topic="unbound")


def test_a_task_reads_its_messages_from_the_action_its_class_binds() -> None:
    assert {
        parameter: NavigateActionServerTask.get_type_of_generic_parameter(
            parameter=parameter
        )
        for parameter in (ActionGoal, ActionResult, ActionResultResponse)
    } == {
        ActionGoal: NavigateToPose.Goal,
        ActionResult: NavigateToPose.Result,
        ActionResultResponse: NavigateToPose.Impl.GetResultService.Response,
    }
