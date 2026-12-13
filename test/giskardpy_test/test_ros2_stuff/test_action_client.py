"""
Tests of sending goals to Giskard through :class:`GiskardActionClient`.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from threading import Event, Thread
from time import sleep

import pytest
from action_msgs.msg import GoalStatus
from json_msgs.action import JsonAction
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.action.server import ServerGoalHandle
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from typing_extensions import Any, Iterator

from semantic_digital_twin.adapters.ros import background_node
from giskardpy.middleware.ros2.action_server import ActionServerHandler, GoalOutcome
from giskardpy.middleware.ros2.action_client import GiskardActionClient
from giskardpy.middleware.ros2.exceptions import (
    GoalRejectedError,
    GoalRequestNotAnsweredError,
)
from krrood.patterns.called_positionally import called_positionally

# %% mimics


class FeedbackDeliberatelyRejected(Exception):
    """
    Raised by a feedback callback that fails on purpose.
    """


@dataclass(kw_only=True)
class ServerAnsweringOneGoal:
    """
    Stands in for the motion server: accepts one goal, optionally sends one feedback,
    and answers the goal once its client canceled it or the server ran out of patience.
    """

    action_server: ActionServerHandler
    """
    The action server the goal arrives at.
    """

    outcome_unless_canceled: GoalOutcome
    """
    How the goal ends if its client does not cancel it.
    """

    feedback_json: str | None = None
    """
    The feedback sent once the goal is accepted, None to send none.
    """

    patience: timedelta = timedelta(seconds=5)
    """
    How long the server waits for the goal to arrive, and then for its cancellation.
    """

    ends_canceled_when_asked: bool = True
    """
    Whether a goal its client asked to cancel ends canceled, rather than as
    :attr:`outcome_unless_canceled`, as a goal the server ended before the request.
    """

    cancel_was_requested: bool = field(init=False, default=False)
    """
    Whether the client asked to cancel the goal before it was answered.
    """

    received_goal_message: JsonAction.Goal | None = field(init=False, default=None)
    """
    The goal the client sent, None until it arrived.
    """

    thread: Thread = field(init=False)
    """
    The thread serving the goal.
    """

    def __post_init__(self) -> None:
        self.thread = Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self) -> None:
        """
        Accept the goal, send the feedback and answer.
        """
        self._wait_until(condition=self.action_server.has_goal)
        self.action_server.accept_goal()
        self.received_goal_message = self.action_server.goal_msg
        if self.feedback_json is not None:
            self.action_server.send_feedback(
                message=JsonAction.Feedback(feedback=self.feedback_json)
            )
            self._wait_until(condition=self.action_server.is_cancel_requested)
        self.cancel_was_requested = self.action_server.is_cancel_requested()
        self.action_server.outcome = (
            GoalOutcome.CANCELED
            if self.cancel_was_requested and self.ends_canceled_when_asked
            else self.outcome_unless_canceled
        )
        self.action_server.result_message = JsonAction.Result(result="{}")
        self.action_server.send_result()

    def _wait_until(self, *, condition: Any) -> None:
        """
        :param condition: Called until it returns True or :attr:`patience` ran out.
        """
        deadline = datetime.now() + self.patience
        while not condition() and datetime.now() < deadline:
            sleep(0.01)


@dataclass(kw_only=True)
class ServerNeverAnswering:
    """
    An action server on a node that nothing spins, so a client finds it but never gets
    an answer to a goal request, like the server of a node whose executor stopped.
    """

    action_name: str
    """
    The action the server offers.
    """

    node: Node = field(init=False)
    """
    The node the server lives on.
    """

    action_server: ActionServer = field(init=False)
    """
    The server that never answers.
    """

    def __post_init__(self) -> None:
        self.node = Node("server_never_answering")
        self.action_server = ActionServer(
            node=self.node,
            action_type=JsonAction,
            action_name=self.action_name,
            execute_callback=lambda goal_handle: JsonAction.Result(),
        )

    def close(self) -> None:
        """
        Withdraw the server and its node from the ROS graph.
        """
        self.action_server.destroy()
        self.node.destroy_node()


@dataclass(kw_only=True)
class ServerAcceptingLate:
    """
    An action server that accepts every goal only after
    :attr:`acceptance_delay`, then sends one feedback and runs the goal until
    its client cancels it or :attr:`patience` ran out."""

    action_name: str
    """
    The action the server offers.
    """

    acceptance_delay: timedelta
    """
    How long the server takes to accept a goal.
    """

    patience: timedelta = timedelta(seconds=5)
    """
    How long an accepted goal waits to be canceled before it succeeds.
    """

    canceled_goals: list[str] = field(init=False, default_factory=list)
    """
    The goals whose client canceled them, in the order they ended.
    """

    is_closing: bool = field(init=False, default=False)
    """
    Set by :meth:`close` so that every running goal ends at once.
    """

    node: Node = field(init=False)
    """
    The node the server lives on.
    """

    action_server: ActionServer = field(init=False)
    """
    The server that accepts late.
    """

    executor: MultiThreadedExecutor = field(init=False)
    """
    Spins :attr:`node`, so that goal requests, cancel requests and running goals are
    served at the same time.
    """

    spin_thread: Thread = field(init=False)
    """
    The thread that runs :attr:`executor`.
    """

    def __post_init__(self) -> None:
        self.node = Node("server_accepting_late")
        self.action_server = ActionServer(
            node=self.node,
            action_type=JsonAction,
            action_name=self.action_name,
            execute_callback=self._run_goal,
            goal_callback=self._accept_late,
            cancel_callback=lambda goal_handle: CancelResponse.ACCEPT,
            callback_group=ReentrantCallbackGroup(),
        )
        self.executor = MultiThreadedExecutor()
        self.executor.add_node(self.node)
        self.spin_thread = Thread(target=self.executor.spin, daemon=True)
        self.spin_thread.start()

    @called_positionally
    def _accept_late(self, goal_request: JsonAction.Goal) -> GoalResponse:
        """
        Accept ``goal_request`` once :attr:`acceptance_delay` has passed.
        """
        sleep(self.acceptance_delay.total_seconds())
        return GoalResponse.ACCEPT

    @called_positionally
    def _run_goal(self, goal_handle: ServerGoalHandle) -> JsonAction.Result:
        """
        Send one feedback, wait for the goal to be canceled, and record it in
        :attr:`canceled_goals` if it is.
        """
        goal_handle.publish_feedback(JsonAction.Feedback(feedback="{}"))
        deadline = datetime.now() + self.patience
        while (
            not goal_handle.is_cancel_requested
            and not self.is_closing
            and datetime.now() < deadline
        ):
            sleep(0.01)
        if goal_handle.is_cancel_requested:
            self.canceled_goals.append(goal_handle.request.goal)
            goal_handle.canceled()
        else:
            goal_handle.succeed()
        return JsonAction.Result(result="{}")

    def wait_until_a_goal_was_canceled(self) -> None:
        """
        Return once a goal was canceled or :attr:`patience` has passed.
        """
        deadline = datetime.now() + self.patience
        while not self.canceled_goals and datetime.now() < deadline:
            sleep(0.01)

    def close(self) -> None:
        """
        End every running goal and withdraw the server and its node from the ROS graph.
        """
        self.is_closing = True
        self.executor.shutdown()
        self.spin_thread.join()
        self.action_server.destroy()
        self.node.destroy_node()


def reject_feedback(feedback_message: Any) -> None:
    """
    :param feedback_message: The feedback that is rejected.
    :raises FeedbackDeliberatelyRejected: Always.
    """
    raise FeedbackDeliberatelyRejected()


# %% fixtures


@pytest.fixture()
def giskard_command_server(init_background_node) -> Iterator[ActionServerHandler]:
    """
    A real "giskard/command" action server that a client can send goals to.
    """
    action_server = ActionServerHandler(
        action_name="giskard/command", action_type=JsonAction
    )
    yield action_server
    action_server.close()


@pytest.fixture()
def server_never_answering(init_background_node) -> Iterator[ServerNeverAnswering]:
    """
    A server that is found but never answers, withdrawn again after the test.
    """
    server = ServerNeverAnswering(action_name="never_answered/command")
    yield server
    server.close()


@pytest.fixture()
def client_of_server_never_answering(
    server_never_answering: ServerNeverAnswering,
) -> Iterator[GiskardActionClient]:
    """
    A client that gives up on a goal request after half a second.
    """
    client = GiskardActionClient(
        node_handle=background_node.get_node(),
        action_type=JsonAction,
        action_name=server_never_answering.action_name,
        goal_response_timeout=timedelta(seconds=0.5),
    )
    yield client
    client.close()


@pytest.fixture()
def server_accepting_late(init_background_node) -> Iterator[ServerAcceptingLate]:
    """
    A server that takes a second to accept a goal, withdrawn again after the test.
    """
    server = ServerAcceptingLate(
        action_name="accepted_late/command", acceptance_delay=timedelta(seconds=1)
    )
    yield server
    server.close()


@pytest.fixture()
def client_of_server_accepting_late(
    server_accepting_late: ServerAcceptingLate,
) -> Iterator[GiskardActionClient]:
    """
    A client that gives up on a goal request well before the server accepts it.
    """
    client = GiskardActionClient(
        node_handle=background_node.get_node(),
        action_type=JsonAction,
        action_name=server_accepting_late.action_name,
        goal_response_timeout=server_accepting_late.acceptance_delay / 4,
    )
    yield client
    client.close()


@pytest.fixture()
def server_sending_feedback(giskard_command_server) -> ServerAnsweringOneGoal:
    """
    :return: A server that sends one feedback for the goal it receives.
    """
    return ServerAnsweringOneGoal(
        action_server=giskard_command_server,
        outcome_unless_canceled=GoalOutcome.SUCCEEDED,
        feedback_json="{}",
    )


# %% a feedback callback that fails


def test_an_error_of_the_feedback_callback_is_raised_to_the_sender_of_the_goal(
    server_sending_feedback: ServerAnsweringOneGoal,
) -> None:
    """
    The error a feedback callback raises reaches the caller of
    :meth:`send_goal`."""
    client = GiskardActionClient(
        node_handle=background_node.get_node(),
        action_type=JsonAction,
        action_name="giskard/command",
    )

    with pytest.raises(FeedbackDeliberatelyRejected):
        client.send_goal(goal=JsonAction.Goal(), feedback_callback=reject_feedback)


def test_a_goal_whose_feedback_callback_failed_is_canceled(
    server_sending_feedback: ServerAnsweringOneGoal,
) -> None:
    """
    A goal whose feedback callback raised is canceled on the server.
    """
    client = GiskardActionClient(
        node_handle=background_node.get_node(),
        action_type=JsonAction,
        action_name="giskard/command",
    )

    with pytest.raises(FeedbackDeliberatelyRejected):
        client.send_goal(goal=JsonAction.Goal(), feedback_callback=reject_feedback)

    server_sending_feedback.thread.join()
    assert server_sending_feedback.cancel_was_requested


def test_a_goal_aborted_although_its_feedback_callback_failed_is_returned(
    giskard_command_server: ActionServerHandler,
) -> None:
    """
    Why the server aborted the goal tells its sender more than why the callback failed,
    which the client keeps, see :attr:`GiskardActionClient.feedback_error`.
    """
    server = ServerAnsweringOneGoal(
        action_server=giskard_command_server,
        outcome_unless_canceled=GoalOutcome.ABORTED,
        feedback_json="{}",
        ends_canceled_when_asked=False,
    )
    client = GiskardActionClient(
        node_handle=background_node.get_node(),
        action_type=JsonAction,
        action_name="giskard/command",
    )

    result = client.send_goal(goal=JsonAction.Goal(), feedback_callback=reject_feedback)
    server.thread.join()

    assert result.status == GoalStatus.STATUS_ABORTED
    assert isinstance(client.feedback_error, FeedbackDeliberatelyRejected)


# %% a goal request nobody answers


def test_a_goal_request_nobody_answers_raises_once_the_response_timeout_passed(
    client_of_server_never_answering: GiskardActionClient,
) -> None:
    """
    Sending a goal no server accepts or rejects raises once the response timeout passed.
    """
    with pytest.raises(GoalRequestNotAnsweredError):
        client_of_server_never_answering.send_goal(goal=JsonAction.Goal())


# %% a goal the server rejects


def test_a_goal_the_server_rejects_raises(
    giskard_command_server: ActionServerHandler,
) -> None:
    """
    A server running a statechart its peers offered rejects goals, which nobody would
    ever answer.
    """
    giskard_command_server.rejects_goals.set()
    client = GiskardActionClient(
        node_handle=background_node.get_node(),
        action_type=JsonAction,
        action_name=giskard_command_server.action_name,
    )

    with pytest.raises(GoalRejectedError):
        client.send_goal(goal=JsonAction.Goal())

    client.close()


def test_a_goal_the_server_rejects_is_raised_where_its_result_is_awaited(
    giskard_command_server: ActionServerHandler,
) -> None:
    """
    A goal sent without waiting for the answer raises the rejection when its result is
    awaited, instead of waiting for a result that never comes.
    """
    giskard_command_server.rejects_goals.set()
    client = GiskardActionClient(
        node_handle=background_node.get_node(),
        action_type=JsonAction,
        action_name=giskard_command_server.action_name,
    )
    client.send_goal_async(goal=JsonAction.Goal())

    with pytest.raises(GoalRejectedError):
        asyncio.run(asyncio.wait_for(client.get_result(), timeout=5))

    client.close()


# %% a goal accepted after its client gave up on it


def test_a_goal_accepted_after_its_response_timeout_is_canceled(
    server_accepting_late: ServerAcceptingLate,
    client_of_server_accepting_late: GiskardActionClient,
) -> None:
    """
    A goal the server accepts after the client gave up on it is canceled.
    """
    with pytest.raises(GoalRequestNotAnsweredError):
        client_of_server_accepting_late.send_goal(
            goal=JsonAction.Goal(goal="abandoned")
        )

    server_accepting_late.wait_until_a_goal_was_canceled()

    assert server_accepting_late.canceled_goals == ["abandoned"]


def test_a_late_acceptance_does_not_take_the_place_of_the_goal_sent_after_it(
    server_accepting_late: ServerAcceptingLate,
    client_of_server_accepting_late: GiskardActionClient,
) -> None:
    """
    The goal sent next is still awaiting its own answer when the abandoned goal is
    accepted, so only the abandoned goal may be canceled.
    """
    with pytest.raises(GoalRequestNotAnsweredError):
        client_of_server_accepting_late.send_goal(
            goal=JsonAction.Goal(goal="abandoned")
        )
    client_of_server_accepting_late.send_goal_async(goal=JsonAction.Goal(goal="next"))

    server_accepting_late.wait_until_a_goal_was_canceled()

    assert server_accepting_late.canceled_goals == ["abandoned"]


def test_the_feedback_of_a_goal_given_up_does_not_cancel_the_goal_sent_after_it(
    server_accepting_late: ServerAcceptingLate,
    client_of_server_accepting_late: GiskardActionClient,
) -> None:
    """
    The abandoned goal is accepted late and sends feedback its callback rejects, after
    the next goal was sent but before the next goal is accepted.
    """
    with pytest.raises(GoalRequestNotAnsweredError):
        client_of_server_accepting_late.send_goal(
            goal=JsonAction.Goal(goal="abandoned"), feedback_callback=reject_feedback
        )
    next_goal_answered = Event()
    client_of_server_accepting_late.send_goal_async(
        goal=JsonAction.Goal(goal="next")
    ).add_done_callback(lambda _: next_goal_answered.set())

    next_goal_answered.wait(server_accepting_late.patience.total_seconds())
    sleep(server_accepting_late.acceptance_delay.total_seconds() / 2)

    assert server_accepting_late.canceled_goals == ["abandoned"]
