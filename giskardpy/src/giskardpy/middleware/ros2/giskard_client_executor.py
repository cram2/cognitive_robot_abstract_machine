"""
Executors that run a statechart on a remote Giskard over ROS.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import timedelta
from time import monotonic, sleep

from typing_extensions import Any

from json_msgs.action import JsonAction
from json_msgs.action._json_action import (
    JsonAction_FeedbackMessage,
    JsonAction_Result,
)
from std_msgs.msg import String
from cramph.composites import ChildChooserAccess
from cramph.context import ContextExtension, StatechartContext
from cramph.executor import Executor, ExecutorExtension
from cramph.ros.statechart_topic import StatechartSynchronizerOnTopic, StatechartTopic
from cramph.statechart import Statechart
from cramph.statechart_stream import StatechartSynchronizer
from semantic_digital_twin.adapters.ros import background_node
from giskardpy.middleware.ros2.child_choices import (
    ChildChoiceClient,
    child_choices_topic,
)
from giskardpy.middleware.ros2.client_presence import ClientHeartbeatPublisher
from giskardpy.middleware.ros2.exceptions import (
    GiskardStatechartUpdateNotReceivedError,
    NoActiveGoalToCancelError,
    StatechartNotEndedByResultError,
)
from giskardpy.middleware.ros2.feedback_publisher import MotionStatechartPayloadKey
from giskardpy.middleware.ros2.motion_goal import DebugOutput, MotionGoal
from giskardpy.middleware.ros2.action_client import GiskardActionClient
from giskardpy.middleware.ros2.world_updates import ClientWorldUpdates
from giskardpy.motion_control import MotionControl
from rclpy import Context, Parameter, Future
from action_msgs.msg import GoalStatus
from rclpy.action.client import ClientGoalHandle
from rclpy.node import Node
from krrood.adapters.json_serializer import from_json
from krrood_synchronization.messages import Sender, StreamPosition
from semantic_digital_twin.adapters.ros.world_fetcher import join_shared_world
from semantic_digital_twin.adapters.ros.world_synchronizer import WorldSynchronizer
from semantic_digital_twin.adapters.world_entity_kwargs_tracker import (
    WorldEntityWithIDKwargsTracker,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.world import World


# %% a copy lagging behind Giskard


@dataclass(kw_only=True)
class AwaitedChange:
    """
    A change Giskard reported in a feedback that the client's copy of the statechart
    lacked when the feedback arrived.
    """

    position: StreamPosition
    """
    The position the feedback reported.
    """

    reported_at: float
    """
    The :func:`time.monotonic` time the feedback arrived.
    """


@dataclass(kw_only=True)
class StatechartLag:
    """
    Whether the client's copy of the statechart of a goal holds the changes Giskard
    reports in the feedback of the goal, failing the goal once a reported change has not
    arrived for :attr:`timeout`.
    """

    synchronizer: StatechartSynchronizer
    """
    Applies the changes Giskard publishes to the copy.
    """

    timeout: timedelta
    """
    How long a change reported in a feedback may take to reach the copy.
    """

    awaited_change: AwaitedChange | None = field(default=None, init=False)
    """
    The change the copy has been waiting for since an earlier feedback; ``None`` while
    it holds what the latest feedback reported.
    """

    def has_caught_up_with(self, *, position: StreamPosition) -> bool:
        """
        :param position: The position a feedback reports.
        :return: Whether the copy holds the changes up to `position`.
        :raises GiskardStatechartUpdateNotReceivedError: If the copy still lacks a change
            a feedback reported :attr:`timeout` ago.
        """
        if self.synchronizer.has_caught_up_with(position=position):
            self.awaited_change = None
            return True
        if self.awaited_change is None or self.synchronizer.has_caught_up_with(
            position=self.awaited_change.position
        ):
            self.awaited_change = AwaitedChange(
                position=position, reported_at=monotonic()
            )
            return False
        if monotonic() - self.awaited_change.reported_at < self.timeout.total_seconds():
            return False
        raise GiskardStatechartUpdateNotReceivedError(
            awaited_sequence_number=self.awaited_change.position.sequence_number,
            timeout=self.timeout,
        )


# %% the executor


@dataclass(kw_only=True)
class GiskardClientExecutor(Executor):
    """
    Executes a statechart by sending it to Giskard over ROS and waiting until it ended
    there.

    The statechart is built in :attr:`context`, whose world is kept in step with the
    world of Giskard, and follows the changes Giskard publishes while it runs it, see
    :attr:`statechart_synchronizer`. The nodes of the statechart that choose their child
    are answered with the :class:`~cramph.composites.ChildChooserAccess` of
    :attr:`context`, if it has one.

    :param node_handle: node used to talk to Giskard
    :param giskard_node_name: node name of Giskard
    :param world: world to keep in step with the world of Giskard, fetched from Giskard
        when neither it nor :attr:`context` is given
    """

    context: StatechartContext | None = field(default=None, kw_only=True)
    """
    The context the statecharts sent to Giskard are built in.

    When not given, it is built over :attr:`world` with what
    :class:`~giskardpy.motion_control.MotionControl` adds to a context, which the motion
    nodes need to expand.
    """

    node_handle: Node
    giskard_node_name: str = "giskard"
    _goal_handle: ClientGoalHandle | None = None
    _goal_result: JsonAction_Result | None = None
    _result_future: Future | None = None
    world: World = None
    _client: GiskardActionClient = None

    world_updates: ClientWorldUpdates = field(init=False, default=None)
    """
    Keeps this world in step with the world Giskard controls around a goal.
    """

    statechart_update_timeout: timedelta = field(
        default=timedelta(seconds=30), kw_only=True
    )
    """
    How long to wait, once a goal ended, for the changes Giskard published to its
    statechart to reach the compiled one, and how long a change the feedback of a
    running goal reports may take to reach the compiled one.
    """

    statechart_topic: StatechartTopic | None = field(init=False, default=None)
    """
    The connection the changes Giskard publishes to the statecharts arrive through.
    """

    statechart_synchronizer: StatechartSynchronizerOnTopic | None = field(
        init=False, default=None
    )
    """
    Applies the changes Giskard publishes to the compiled statechart while it runs.
    """

    announces_presence: bool = field(default=False, kw_only=True)
    """
    Whether this client announces itself to Giskard from the start, see
    :meth:`announce_presence`.
    """

    heartbeat_publisher: ClientHeartbeatPublisher | None = field(
        init=False, default=None
    )
    """
    Announces to Giskard that this client is still waiting for its goal, or ``None``
    while this client does not announce itself.
    """

    def __post_init__(self):
        """
        Take the world of :attr:`context`, or else join the world Giskard serves, and
        connect to the command action of Giskard.
        """
        super().__post_init__()
        if self.context is not None:
            self.world = self.context.world
        if self.world is None:
            self.node_handle.get_logger().info(
                "No world provided, fetching from service"
            )
            self.world = join_shared_world(self.node_handle, timeout_seconds=300)
            self.node_handle.get_logger().info("world synced")
        if self.context is None:
            self.context = StatechartContext(world=self.world)
            MotionControl().extend_context(context=self.context)
        self.world_updates = ClientWorldUpdates(
            world_synchronizer=WorldSynchronizer.from_world(world=self.world)
        )
        self.statechart_topic = StatechartTopic(node=self.node_handle)
        self.statechart_synchronizer = StatechartSynchronizerOnTopic(
            sender=self.client,
            topic=self.statechart_topic,
            required_participants=[self.world_updates.world_synchronizer],
        )
        if self.announces_presence:
            self.announce_presence()
        giskard_topic = f"{self.giskard_node_name}/command"
        self._client = GiskardActionClient(
            node_handle=self.node_handle,
            action_type=JsonAction,
            action_name=giskard_topic,
        )
        sleep(0.3)

    def default_context_extensions(self) -> list[ContextExtension]:
        return []

    def default_executor_extensions(self) -> list[ExecutorExtension]:
        return []

    @property
    def client(self) -> Sender:
        """
        Who this client is, as it names itself in its goals and its heartbeats.
        """
        return self.world_updates.world_synchronizer.origin.sender

    def announce_presence(self) -> None:
        """
        Start announcing to Giskard that this client is still there.

        Giskard only watches clients that announce themselves. It stops the goal of one
        whose announcements stop arriving, so that a robot does not finish a motion
        nobody is waiting for any more. This is off unless asked for, because a client
        on a machine too busy to announce itself in time looks just like one that died.

        Does nothing if this client already announces itself.
        """
        if self.heartbeat_publisher is not None:
            return
        self.heartbeat_publisher = ClientHeartbeatPublisher(
            node=self.node_handle,
            client=self.client,
            giskard_node_name=self.giskard_node_name,
        )

    @property
    def robot_name(self) -> PrefixedName:
        return self.robot.name

    @property
    def robot(self) -> AbstractRobot:
        """
        :return: The first robot in the world.
        """
        return self.world.get_semantic_annotations_by_type(
            semantic_annotation_type=AbstractRobot
        )[0]

    def compile(self, *, statechart: Statechart) -> None:
        """
        Does what :meth:`Executor.compile` does, follows the changes Giskard will
        publish to `statechart`, then tells every extension that it is compiled.
        """
        super().compile(statechart=statechart)
        self.statechart_synchronizer.start_synchronizing(statechart=statechart)
        self._notify_compiled()

    def execute_async(self, *, debug_output: DebugOutput = DebugOutput()) -> Future:
        """
        Sends the compiled statechart to Giskard without waiting for it to end, see
        :meth:`get_result`.

        :param debug_output: what Giskard produces to debug this goal
        :return: future that completes once Giskard accepted or rejected the goal
        """
        self.statechart.sanity_check()
        return self._client.send_goal_async(
            goal=self._create_goal_message(debug_output=debug_output)
        )

    def execute(self, *, debug_output: DebugOutput = DebugOutput()) -> None:
        """
        Sends the compiled statechart to Giskard, keeps it in step with the changes
        Giskard publishes while it runs, waits until it ended there and its final
        changes arrived, and tells every extension that the run stopped.

        A goal that fails raises the exception that made Giskard abort it, for example
        :class:`WorldModelModifiedDuringMotionError` when another process modified the
        world model while the motion was running.

        :param debug_output: what Giskard produces to debug this goal
        """
        self.statechart.sanity_check()
        child_chooser_access = self.context.get_extension(
            extension_type=ChildChooserAccess
        )
        goal_message = self._create_goal_message(debug_output=debug_output)
        try:
            if child_chooser_access is None:
                result = self._client.send_goal(goal=goal_message)
            else:
                result = self._send_action_goal_choosing_children(
                    child_chooser_access=child_chooser_access,
                    goal_message=goal_message,
                )
            self._take_over_result(result=result)
        finally:
            self.finish_run()

    def _send_action_goal_choosing_children(
        self, *, child_chooser_access: ChildChooserAccess, goal_message: JsonAction.Goal
    ) -> JsonAction_Result:
        """
        Send the goal, and answer every node Giskard reports as waiting for a child once
        the compiled statechart holds what Giskard reports.

        .. note:: The children are chosen in the thread that receives the feedback,
            while no change of Giskard is applied to the statechart.

        :param child_chooser_access: holds the chooser of the children
        :param goal_message: the goal to send
        :return: result of the finished goal
        """
        client = ChildChoiceClient(
            statechart=self.statechart,
            child_chooser_access=child_chooser_access,
            world_updates=self.world_updates,
            required_position=self.world_updates.required_position(),
        )
        publisher = self.node_handle.create_publisher(
            String, child_choices_topic(self.giskard_node_name), 10
        )
        lag = StatechartLag(
            synchronizer=self.statechart_synchronizer,
            timeout=self.statechart_update_timeout,
        )

        def answer(feedback_message: JsonAction_FeedbackMessage) -> None:
            """
            Answer the nodes the feedback reports as waiting for a child, once the
            statechart caught up with the changes the feedback reports.
            """
            feedback = json.loads(feedback_message.feedback.feedback)
            if not self._holds_reported_changes(report=feedback, lag=lag):
                return
            with self.statechart_synchronizer.holding_updates_back():
                choices = client.answer(feedback=feedback)
            for choice in choices:
                publisher.publish(String(data=json.dumps(choice.to_json())))

        try:
            return self._client.send_goal(goal=goal_message, feedback_callback=answer)
        finally:
            self.node_handle.destroy_publisher(publisher)

    def _holds_reported_changes(
        self, *, report: dict[str, Any], lag: StatechartLag
    ) -> bool:
        """
        :param report: A feedback of the running goal.
        :param lag: Tells whether the statechart holds what the feedback reports.
        :return: Whether the compiled statechart holds the changes Giskard reports to
            have published to it.
        :raises DivergedFromPublisherError: If a change Giskard published could not be
            applied to the statechart.
        :raises GiskardStatechartUpdateNotReceivedError: If the statechart still lacks
            a change a feedback reported :attr:`statechart_update_timeout` ago.
        """
        position_json = report.get(MotionStatechartPayloadKey.STATECHART_POSITION)
        if position_json is None:
            return True
        position = from_json(position_json)
        self.statechart_synchronizer.apply_ready_messages()
        divergence = self.statechart_synchronizer.divergence_from(
            publisher=position.origin
        )
        if divergence is not None:
            raise divergence
        return lag.has_caught_up_with(position=position)

    def _wait_for_statechart_update(self, *, position: StreamPosition | None) -> bool:
        """
        Wait until the compiled statechart holds the change Giskard published at
        `position`, see :attr:`statechart_update_timeout`.

        :return: Whether it caught up, which it has if there is no `position`.
        """
        return position is None or self.statechart_synchronizer.wait_for_update(
            position=position, timeout=self.statechart_update_timeout
        )

    def _take_over_result(self, *, result: JsonAction_Result) -> None:
        """
        Wait until the final changes of a finished goal reached the world and the
        compiled statechart. For an aborted goal, a statechart that compiled catches up
        as far as it can before the reason for the abort is raised.

        :param result: result of a goal that succeeded or was aborted
        :raises Exception: The exception that made Giskard abort the goal, see
            :meth:`GiskardActionClient.create_abort_exception`.
        :raises DivergedFromPublisherError: If a change Giskard published to the
            statechart of a goal that succeeded could not be applied to it.
        :raises GiskardStatechartUpdateNotReceivedError: If the statechart of a goal
            that succeeded does not catch up within :attr:`statechart_update_timeout`.
        :raises StatechartNotEndedByResultError: If a goal that succeeded leaves the
            statechart not ended.
        """
        result_json = json.loads(result.result.result)
        position_json = result_json.get(MotionStatechartPayloadKey.STATECHART_POSITION)
        position = None if position_json is None else from_json(position_json)
        if result.status == GoalStatus.STATUS_ABORTED:
            self._wait_for_statechart_update(position=position)
            raise self._client.create_abort_exception(
                result=result,
                **WorldEntityWithIDKwargsTracker.from_world(
                    world=self.world
                ).create_kwargs(),
            )
        self.world_updates.wait_for_the_changes_of_a_goal(result=result_json)
        if not self._wait_for_statechart_update(position=position):
            divergence = self.statechart_synchronizer.divergence_from(
                publisher=position.origin
            )
            if divergence is not None:
                raise divergence
            raise GiskardStatechartUpdateNotReceivedError(
                awaited_sequence_number=position.sequence_number,
                timeout=self.statechart_update_timeout,
            )
        if not self.statechart.is_ended():
            raise StatechartNotEndedByResultError()

    def _create_goal_message(self, *, debug_output: DebugOutput) -> JsonAction.Goal:
        """
        Wrap the compiled statechart into a goal that names the change of this world it
        was built on.

        :param debug_output: what Giskard produces to debug the goal
        :return: action goal message holding the serialized motion goal
        """
        goal_msg = JsonAction.Goal()
        goal = MotionGoal.from_motion_statechart(
            motion_statechart=self.statechart,
            client=self.client,
            required_position=self.world_updates.required_position(),
            debug_output=debug_output,
        )
        goal_msg.goal = json.dumps(goal.to_json())
        return goal_msg

    def cancel_goal_async(self) -> Future:
        """
        Stops the goal that was last sent to Giskard.

        :return: future that completes once the cancel request was answered
        """
        try:
            future = self._client._goal_handle.cancel_goal_async()
        except AttributeError as e:
            raise NoActiveGoalToCancelError()
        return future

    async def get_result(self):
        """
        Wait for the goal sent with :func:`execute_async` and its final changes, and
        tell every extension that the run stopped.

        A goal that fails raises the exception that made Giskard abort it, for example
        :class:`WorldModelModifiedDuringMotionError` when another process modified the
        world model while the motion was running.
        """
        try:
            result = await self._client.get_result()
            self._take_over_result(result=result)
        finally:
            self.finish_run()

    def close(self) -> None:
        """
        Withdraw the action client and the statechart topic connection from the ROS
        graph and stop announcing this client's heartbeat to Giskard, if it announces
        one.

        :attr:`node_handle` is left untouched, since its caller owns it.
        """
        self._client.close()
        self.statechart_topic.close()
        if self.heartbeat_publisher is None:
            return
        self.heartbeat_publisher.stop()


@dataclass(kw_only=True)
class GiskardClientExecutorNode(GiskardClientExecutor):
    """
    A :class:`GiskardClientExecutor` that creates and owns its own ros node.
    """

    node_name: str = "giskard_client"
    """
    The name of the ros node this executor creates.
    """

    giskard_node_name: str = "giskard"
    """
    The name of the ros node of the Giskard this executor talks to.
    """

    ros_context: Context | None = field(kw_only=True, default=None)
    """
    The ros context the node is created in, or None for the default context.
    """

    cli_args: list[str] | None = field(kw_only=True, default=None)
    """
    Command line arguments of the node.
    """

    namespace: str | None = field(kw_only=True, default=None)
    """
    The namespace of the node.
    """

    use_global_arguments: bool = field(kw_only=True, default=True)
    """
    Whether the node uses the global command line arguments.
    """

    enable_rosout: bool = field(kw_only=True, default=True)
    """
    Whether the node logs to rosout.
    """

    start_parameter_services: bool = field(kw_only=True, default=True)
    """
    Whether the node offers its parameter services.
    """

    parameter_overrides: list[Parameter] | None = field(kw_only=True, default=None)
    """
    Parameters that override the declared defaults of the node.
    """

    allow_undeclared_parameters: bool = field(kw_only=True, default=False)
    """
    Whether the node accepts parameters it did not declare.
    """

    automatically_declare_parameters_from_overrides: bool = field(
        kw_only=True, default=False
    )
    """
    Whether the node declares every parameter of :attr:`parameter_overrides`.
    """

    enable_logger_service: bool = field(kw_only=True, default=False)
    """
    Whether the node offers the services to get and set its logger levels.
    """

    node_handle: Node = field(init=False)
    """
    The ros node this executor created.
    """

    def __post_init__(self):
        self.node_handle = Node(
            self.node_name,
            context=self.ros_context,
            cli_args=self.cli_args,
            namespace=self.namespace,
            use_global_arguments=self.use_global_arguments,
            enable_rosout=self.enable_rosout,
            start_parameter_services=self.start_parameter_services,
            parameter_overrides=self.parameter_overrides,
            allow_undeclared_parameters=self.allow_undeclared_parameters,
            automatically_declare_parameters_from_overrides=self.automatically_declare_parameters_from_overrides,
            enable_logger_service=self.enable_logger_service,
        )
        background_node.executor.add_node(self.node_handle)
        super().__post_init__()

    def close(self) -> None:
        """
        Stop the heartbeat and destroy the node this executor created for itself.

        Removes the node from Giskard's shared executor before destroying it, since a
        destroyed node left registered there would break the next spin.
        """
        super().close()
        background_node.executor.remove_node(self.node_handle)
        self.node_handle.destroy_node()
