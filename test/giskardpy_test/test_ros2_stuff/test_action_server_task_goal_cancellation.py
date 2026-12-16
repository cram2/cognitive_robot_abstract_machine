"""
The goal of an :class:`ActionServerTask` is cancelled when the task ends, pauses or is
reset, and the task observes the server's answer to it, tested against in-process action
servers that hold goals until they are cancelled.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, StrEnum, auto

import pytest
from json_msgs.action import JsonAction
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.action.server import ServerGoalHandle
from rclpy.node import Node
from rclpy.task import Future
from typing_extensions import Any, Callable, Iterator

import krrood.symbolic_math.symbolic_math as sm
from cramph.context import StatechartContext
from cramph.data_types import LifeCycleValue, ObservationStateValue
from cramph.executor import RealTimePacer, StatechartExecutor
from cramph.monitors import CountTicks, Pulse
from cramph.node import EndedByOwner, StatechartNode
from cramph.statechart import Statechart
from giskardpy.motion_control import MotionControl
from giskardpy.motion_statechart.graph_node import EndMotion
from giskardpy.motion_statechart.ros2_nodes.action_servers import (
    ActionServerTask,
    NavigateActionServerTask,
    SentGoal,
)
from giskardpy.motion_statechart.ros_context import RosNodeAccess
from krrood.patterns.called_positionally import called_positionally
from krrood_spatial_math.spatial_types import Pose3Dimensional
from semantic_digital_twin.world import World

from ...krrood_synchronization_test.dataset.waiting import wait_until

# %% goal-holding stand-in


class GoalTopic(StrEnum):
    """
    The action topics the stand-in servers serve under.
    """

    HOLDING = "goal_holding_server"
    ANSWERING = "first_goal_answering_server"
    NAVIGATION = "goal_holding_navigation_server"


class UnansweredGoalTreatment(Enum):
    """
    What a :class:`GoalHoldingServer` does with a goal it does not answer.
    """

    HELD = auto()
    """
    The server accepts the goal and keeps it active until it is cancelled.
    """

    LEFT_UNACCEPTED = auto()
    """
    The server neither accepts nor rejects the goal.
    """


@dataclass(kw_only=True)
class GoalHoldingServer:
    """
    Stands in for an action server: answers the first :attr:`answered_goal_count` goals
    with an empty result at once and treats every later one as
    :attr:`unanswered_goal_treatment` says.
    """

    action: type
    """
    The action the server serves.
    """

    answered_goal_count: int = 0
    """
    How many goals, counted from the first, the server answers.
    """

    unanswered_goal_treatment: UnansweredGoalTreatment = UnansweredGoalTreatment.HELD
    """
    What the server does with the goals after the answered ones.
    """

    received_goal_count: int = field(init=False, default=0)
    """
    How many goals the server received.
    """

    cancel_request_count: int = field(init=False, default=0)
    """
    How many cancel requests the server received for its goals.
    """

    @called_positionally
    async def decide_on_goal(self, goal_request: Any) -> GoalResponse:
        """
        Counts the goal and accepts it, except for an unanswered goal that is to stay
        unaccepted, whose decision never comes.
        """
        self.received_goal_count += 1
        if (
            self.received_goal_count > self.answered_goal_count
            and self.unanswered_goal_treatment
            is UnansweredGoalTreatment.LEFT_UNACCEPTED
        ):
            await Future()
        return GoalResponse.ACCEPT

    @called_positionally
    def answer_or_hold(self, goal_handle: ServerGoalHandle) -> None:
        """
        Answers the accepted goal if it is among the answered ones. A held goal is never
        executed, so it stays active.
        """
        if self.received_goal_count <= self.answered_goal_count:
            goal_handle.execute()

    @called_positionally
    def answer(self, goal_handle: ServerGoalHandle) -> Any:
        """
        Finishes the goal successfully with an empty result.
        """
        goal_handle.succeed()
        return self.action.Result()

    @called_positionally
    def count_cancel_request(self, goal_handle: ServerGoalHandle) -> CancelResponse:
        """
        Counts the cancel request and accepts it.
        """
        self.cancel_request_count += 1
        return CancelResponse.ACCEPT

    def serve(self, *, node: Node, action_topic: str) -> ActionServer:
        """
        :return: The action server answering goals on `action_topic`.
        """
        return ActionServer(
            node,
            self.action,
            action_topic,
            execute_callback=self.answer,
            goal_callback=self.decide_on_goal,
            handle_accepted_callback=self.answer_or_hold,
            cancel_callback=self.count_cancel_request,
        )


@pytest.fixture
def holding_server(rclpy_node: Node) -> Iterator[GoalHoldingServer]:
    """
    :return: A server holding every goal it receives.
    """
    server = GoalHoldingServer(action=JsonAction)
    action_server = server.serve(node=rclpy_node, action_topic=GoalTopic.HOLDING)
    yield server
    action_server.destroy()


@pytest.fixture
def answering_server(rclpy_node: Node) -> Iterator[GoalHoldingServer]:
    """
    :return: A server answering the first goal it receives and holding every later one.
    """
    server = GoalHoldingServer(action=JsonAction, answered_goal_count=1)
    action_server = server.serve(node=rclpy_node, action_topic=GoalTopic.ANSWERING)
    yield server
    action_server.destroy()


# %% statechart nodes of the scenarios


@dataclass(eq=False, repr=False, kw_only=True)
class ServerStateMonitor(EndedByOwner, StatechartNode):
    """
    Observes whether :attr:`condition` holds for a stand-in server.
    """

    condition: Callable[[], bool]
    """
    The condition on the server's counts.
    """

    def on_tick(self) -> ObservationStateValue:
        """
        :return: Whether :attr:`condition` holds.
        """
        if self.condition():
            return ObservationStateValue.TRUE
        return ObservationStateValue.FALSE


@dataclass(eq=False, repr=False, kw_only=True)
class ResultObservingTask(
    ActionServerTask[
        JsonAction, JsonAction.Goal, JsonAction.Result, JsonAction.Feedback
    ]
):
    """
    Sends an empty goal and takes any result to report it reached, or not reached.
    """

    message_type: type[JsonAction] = field(default=JsonAction, kw_only=True)
    """
    The action the task sends its goal through.
    """

    any_result_reports_goal_reached: bool = True
    """
    Whether the task takes any result the server sends to report the goal reached.
    """

    def build_action_goal(self) -> None:
        self._action_goal = JsonAction.Goal()

    def is_goal_reached(self, *, result: JsonAction.Result) -> bool:
        return self.any_result_reports_goal_reached


@dataclass(kw_only=True)
class GoalCancellationScenario:
    """
    A statechart holding one :class:`ActionServerTask` that sends its goals to a
    :class:`GoalHoldingServer`.
    """

    task: ActionServerTask
    """
    The task under test.
    """

    server: GoalHoldingServer
    """
    The server the task sends its goals to.
    """

    rclpy_node: Node
    """
    The ROS node the task's action client and the server live on.
    """

    world: World = field(default_factory=World)
    """
    The world the statechart runs in.
    """

    statechart: Statechart = field(init=False)
    """
    The statechart the task runs in.
    """

    def __post_init__(self) -> None:
        """
        Creates :attr:`statechart` in :attr:`world` and adds :attr:`task` to it.
        """
        self.statechart = Statechart(context=StatechartContext(world=self.world))
        self.statechart.add_node(node=self.task)

    def add_server_monitor(
        self, *, condition: Callable[[], bool]
    ) -> ServerStateMonitor:
        """
        :return: A new node of the statechart observing whether `condition` holds.
        """
        monitor = ServerStateMonitor(condition=condition)
        self.statechart.add_node(node=monitor)
        return monitor

    def add_one_tick_trigger(self, *, start_condition: sm.Scalar) -> Pulse:
        """
        :return: A new node of the statechart that observes True for one tick once
            `start_condition` holds, and False ever after.
        """
        trigger = Pulse()
        self.statechart.add_node(node=trigger)
        trigger.start_condition = start_condition
        return trigger

    def add_trigger_on_first_received_goal(self) -> Pulse:
        """
        :return: A new node of the statechart that observes True for one tick once the
            server received the task's first goal.
        """
        first_goal_received = self.add_server_monitor(
            condition=lambda: self.server.received_goal_count >= 1
        )
        return self.add_one_tick_trigger(
            start_condition=first_goal_received.observes_true
        )

    def run_until(self, *, condition: Callable[[], bool]) -> None:
        """
        Ticks the statechart until `condition` holds.
        """
        done = self.add_server_monitor(condition=condition)
        self.statechart.add_node(node=EndMotion.when_true(node=done))
        executor = StatechartExecutor(
            context=self.statechart.context,
            extensions=[RosNodeAccess(ros_node=self.rclpy_node), MotionControl()],
            pacer=RealTimePacer(),
        )
        executor.compile(statechart=self.statechart)
        executor.tick_until_end(timeout=200)


# %% cancelling the goal when the task ends, pauses or is reset


def test_interrupting_the_task_cancels_its_goal(
    holding_server: GoalHoldingServer, rclpy_node: Node
) -> None:
    """
    An interrupted task asks the server to cancel the goal it still pursues.
    """
    task = ResultObservingTask(action_topic=GoalTopic.HOLDING)
    scenario = GoalCancellationScenario(
        task=task, server=holding_server, rclpy_node=rclpy_node
    )
    task.interrupt_condition = (
        scenario.add_trigger_on_first_received_goal().observes_true
    )

    scenario.run_until(condition=lambda: holding_server.cancel_request_count >= 1)

    assert holding_server.received_goal_count == 1
    assert holding_server.cancel_request_count == 1


def test_pausing_the_task_cancels_its_goal_and_unpausing_sends_it_again(
    holding_server: GoalHoldingServer, rclpy_node: Node
) -> None:
    """
    A paused task cancels its goal, and sends it again once it continues.
    """
    task = ResultObservingTask(action_topic=GoalTopic.HOLDING)
    scenario = GoalCancellationScenario(
        task=task, server=holding_server, rclpy_node=rclpy_node
    )
    task.pause_condition = scenario.add_trigger_on_first_received_goal().observes_true

    scenario.run_until(
        condition=lambda: (
            holding_server.received_goal_count >= 2
            and holding_server.cancel_request_count >= 1
        )
    )

    assert holding_server.received_goal_count == 2
    assert holding_server.cancel_request_count == 1


def test_resetting_the_task_cancels_its_goal_before_it_sends_a_new_one(
    holding_server: GoalHoldingServer, rclpy_node: Node
) -> None:
    """
    A reset task cancels its goal, and sends a new one once it starts again.
    """
    task = ResultObservingTask(action_topic=GoalTopic.HOLDING)
    scenario = GoalCancellationScenario(
        task=task, server=holding_server, rclpy_node=rclpy_node
    )
    task.reset_condition = scenario.add_trigger_on_first_received_goal().observes_true

    scenario.run_until(
        condition=lambda: (
            holding_server.received_goal_count >= 2
            and holding_server.cancel_request_count >= 1
        )
    )

    assert holding_server.received_goal_count == 2
    assert holding_server.cancel_request_count == 1


def test_a_task_started_paused_sends_its_goal_only_once_it_continues(
    holding_server: GoalHoldingServer, rclpy_node: Node
) -> None:
    """
    A task paused from its start sends no goal while paused, and one goal once it
    continues.
    """
    task = ResultObservingTask(action_topic=GoalTopic.HOLDING)
    scenario = GoalCancellationScenario(
        task=task, server=holding_server, rclpy_node=rclpy_node
    )
    pause_over = CountTicks(ticks=10)
    scenario.statechart.add_node(node=pause_over)
    task.pause_condition = sm.logic_not(pause_over.observes_true)

    scenario.run_until(
        condition=lambda: (
            task.life_cycle_state == LifeCycleValue.RUNNING
            and holding_server.received_goal_count >= 1
        )
    )

    assert holding_server.received_goal_count == 1
    assert holding_server.cancel_request_count == 0


def test_a_restarted_task_waits_for_the_result_of_its_new_goal(
    answering_server: GoalHoldingServer, rclpy_node: Node
) -> None:
    """
    A task started again does not observe the result of the goal it sent before.
    """
    task = ResultObservingTask(action_topic=GoalTopic.ANSWERING)
    scenario = GoalCancellationScenario(
        task=task, server=answering_server, rclpy_node=rclpy_node
    )
    task.reset_condition = scenario.add_one_tick_trigger(
        start_condition=task.observes_true
    ).observes_true

    scenario.run_until(condition=lambda: answering_server.received_goal_count >= 2)

    assert task.observation_state == ObservationStateValue.UNKNOWN


def test_a_task_paused_after_its_goal_was_answered_keeps_the_answer(
    answering_server: GoalHoldingServer, rclpy_node: Node
) -> None:
    """
    A task paused and continued after the server answered its goal neither sends the
    goal again nor forgets the answer.
    """
    task = ResultObservingTask(action_topic=GoalTopic.ANSWERING)
    scenario = GoalCancellationScenario(
        task=task, server=answering_server, rclpy_node=rclpy_node
    )
    pause = scenario.add_one_tick_trigger(start_condition=task.observes_true)
    task.pause_condition = pause.observes_true
    after_the_pause = CountTicks(ticks=10)
    scenario.statechart.add_node(node=after_the_pause)
    after_the_pause.start_condition = pause.observes_false

    scenario.run_until(
        condition=lambda: (
            after_the_pause.observation_state == ObservationStateValue.TRUE
        )
    )

    assert answering_server.received_goal_count == 1
    assert task.observation_state == ObservationStateValue.TRUE


def test_ending_the_statechart_cancels_the_goal_of_a_running_task(
    holding_server: GoalHoldingServer, rclpy_node: Node
) -> None:
    """
    A task still running when the statechart ends asks the server to cancel its goal.
    """
    task = ResultObservingTask(action_topic=GoalTopic.HOLDING)
    scenario = GoalCancellationScenario(
        task=task, server=holding_server, rclpy_node=rclpy_node
    )

    scenario.run_until(condition=lambda: holding_server.received_goal_count >= 1)
    wait_until(condition=lambda: holding_server.cancel_request_count >= 1)

    assert holding_server.cancel_request_count == 1


# %% the goal's lifetime between sending and the server's answer


@dataclass(kw_only=True)
class GoalHandleCountingRequests:
    """
    Stands in for a client's handle of a goal, counting the cancel and result requests
    sent through it.
    """

    accepted: bool = True
    """
    Whether the server accepted the goal.
    """

    cancel_request_count: int = field(init=False, default=0)
    """
    How many cancel requests were sent through the handle.
    """

    result_request_count: int = field(init=False, default=0)
    """
    How many result requests were sent through the handle.
    """

    def cancel_goal_async(self) -> None:
        """
        Counts one cancel request.
        """
        self.cancel_request_count += 1

    def get_result_async(self) -> Future:
        """
        Counts one result request.

        :return: A result that never arrives.
        """
        self.result_request_count += 1
        return Future()


@dataclass(kw_only=True)
class ResponseCounter:
    """
    Counts the server's responses a :class:`SentGoal` passed on.
    """

    passed_on_count: int = field(init=False, default=0)
    """
    How many responses were passed on.
    """

    def count(self) -> None:
        """
        Counts one response passed on.
        """
        self.passed_on_count += 1


def test_a_goal_cancelled_before_the_server_accepts_it_is_cancelled_once_accepted() -> (
    None
):
    """
    A goal cancelled while its acceptance is on the way is cancelled on the server once accepted.
    """
    goal = SentGoal()
    goal.cancel()
    goal_handle = GoalHandleCountingRequests()

    goal.receive_goal_response(goal_handle=goal_handle, record_response=lambda: None)

    assert goal_handle.cancel_request_count == 1


def test_the_responses_to_a_cancelled_goal_are_not_passed_on() -> None:
    """
    Neither the acceptance nor the result of a cancelled goal reaches the task.
    """
    goal = SentGoal()
    counter = ResponseCounter()
    goal.cancel()

    goal.receive_goal_response(
        goal_handle=GoalHandleCountingRequests(), record_response=counter.count
    )
    goal.receive_result(store_result=counter.count)

    assert counter.passed_on_count == 0


def test_cancelling_a_goal_twice_sends_one_cancel_request() -> None:
    """
    Cancelling a goal again, as resetting an ended task does, sends no second cancel
    request.
    """
    goal = SentGoal()
    goal_handle = GoalHandleCountingRequests()
    goal.receive_goal_response(goal_handle=goal_handle, record_response=lambda: None)

    goal.cancel()
    goal.cancel()

    assert goal_handle.cancel_request_count == 1


def test_a_goal_whose_result_arrived_is_not_cancelled_on_the_server() -> None:
    """
    A goal the server already answered is not cancelled there.
    """
    goal = SentGoal()
    goal_handle = GoalHandleCountingRequests()
    goal.receive_goal_response(goal_handle=goal_handle, record_response=lambda: None)
    goal.receive_result(store_result=lambda: None)

    goal.cancel()

    assert goal_handle.cancel_request_count == 0


def test_a_rejected_goal_is_not_cancelled_on_the_server() -> None:
    """
    A goal the server rejected is not cancelled there.
    """
    goal = SentGoal()
    goal.cancel()
    goal_handle = GoalHandleCountingRequests(accepted=False)

    goal.receive_goal_response(goal_handle=goal_handle, record_response=lambda: None)

    assert goal_handle.cancel_request_count == 0


def test_the_result_of_a_goal_cancelled_before_acceptance_is_not_requested() -> None:
    """
    A goal the task cancelled before the server accepted it gets no result request.
    """
    task = ResultObservingTask(action_topic=GoalTopic.HOLDING)
    goal = SentGoal()
    goal.cancel()
    goal_handle = GoalHandleCountingRequests()
    goal_response = Future()
    goal_response.set_result(goal_handle)

    task.goal_response_callback(goal_response, sent_goal=goal)

    assert goal_handle.result_request_count == 0


def test_a_rejected_goal_is_marked_rejected() -> None:
    """
    A goal the server rejected while the task pursued it is marked rejected.
    """
    goal = SentGoal()

    goal.receive_goal_response(
        goal_handle=GoalHandleCountingRequests(accepted=False),
        record_response=lambda: None,
    )

    assert goal.is_rejected


def test_a_goal_rejected_after_it_was_cancelled_is_not_marked_rejected() -> None:
    """
    A rejection that arrives after the task stopped pursuing the goal is ignored.
    """
    goal = SentGoal()
    goal.cancel()

    goal.receive_goal_response(
        goal_handle=GoalHandleCountingRequests(accepted=False),
        record_response=lambda: None,
    )

    assert not goal.is_rejected


# %% observing the server's answer


def test_a_result_that_does_not_report_the_goal_reached_is_observed_as_false(
    answering_server: GoalHoldingServer, rclpy_node: Node
) -> None:
    """
    A task whose result does not report its goal reached observes False.
    """
    task = ResultObservingTask(
        action_topic=GoalTopic.ANSWERING, any_result_reports_goal_reached=False
    )
    scenario = GoalCancellationScenario(
        task=task, server=answering_server, rclpy_node=rclpy_node
    )

    scenario.run_until(
        condition=lambda: task.observation_state == ObservationStateValue.FALSE
    )

    assert task.observation_state == ObservationStateValue.FALSE


@pytest.fixture
def holding_navigation_server(rclpy_node: Node) -> Iterator[GoalHoldingServer]:
    """
    :return: A navigation server holding every goal it receives.
    """
    server = GoalHoldingServer(action=NavigateToPose)
    action_server = server.serve(node=rclpy_node, action_topic=GoalTopic.NAVIGATION)
    yield server
    action_server.destroy()


def test_a_navigation_task_observes_unknown_until_its_goal_is_answered(
    holding_navigation_server: GoalHoldingServer,
    prismatic_bot: World,
    rclpy_node: Node,
) -> None:
    """
    A navigation task whose goal the server holds observes Unknown.
    """
    task = NavigateActionServerTask(
        action_topic=GoalTopic.NAVIGATION,
        message_type=NavigateToPose,
        target_pose=Pose3Dimensional.from_xyz_rpy(
            x=1.0, reference_frame=prismatic_bot.root
        ),
        base_link=prismatic_bot.root,
    )
    scenario = GoalCancellationScenario(
        task=task,
        server=holding_navigation_server,
        rclpy_node=rclpy_node,
        world=prismatic_bot,
    )

    scenario.run_until(
        condition=lambda: holding_navigation_server.received_goal_count >= 1
    )

    assert task.observation_state == ObservationStateValue.UNKNOWN
