"""
The server that runs motions in the control loop of Giskard: the goals of its action,
answering each of them, and the statecharts its peers offer to run together.
"""

from __future__ import annotations

import json
import time
import traceback
from dataclasses import dataclass, field
from datetime import timedelta
from threading import Event, Thread
from typing_extensions import Any

import rclpy
from json_msgs.action import JsonAction

from cramph.executor import StatechartExecutor
from cramph.executor import RealTimePacer
from cramph.node import ReadingFramework
from cramph.statechart import Statechart
from cramph.statechart_run import (
    ErrorReport,
    RunInterruption,
    StatechartRunOffer,
    StatechartRunParticipant,
)
from cramph.statechart_stream import TickedStatechartSynchronizer
from semantic_digital_twin.adapters.ros import background_node
from giskardpy.middleware.ros2.action_server import ActionServerHandler
from cramph.ros.statechart_presence import PeerAnnouncement
from giskardpy.middleware.ros2.client_presence import ClientWatchdog
from giskardpy.middleware.ros2.control_loop import ActionGoalInterruption, ControlLoop
from giskardpy.middleware.ros2.cycle_counter import CycleCounter
from giskardpy.middleware.ros2.exceptions import (
    ClientDisconnectedError,
    ExecutionCanceledException,
    MotionServerThreadStillRunningError,
    RequiredWorldUpdateNotAppliedError,
    RequiredWorldUpdateNotReceivedError,
)
from giskardpy.middleware.ros2.feedback_publisher import ActionFeedbackPublisher
from semantic_digital_twin.input_synchronization import WorldStateInputs
from giskardpy.middleware.ros2.plot_archive import (
    GoalPlotKind,
    PlotArchive,
    RunPlotDirectory,
)
from giskardpy.middleware.ros2.motion_goal import DebugOutput, MotionGoal
from giskardpy.motion_control import WorldStateTrajectoryRecording
from giskardpy.motion_statechart.debug_expression_publisher import (
    DebugExpressionPublishing,
)
from giskardpy.middleware.ros2.world_updates import (
    IncomingWorldUpdates,
    OutgoingWorldUpdates,
)
from krrood.adapters.json_serializer import to_json
from krrood.exceptions import DataclassException
from krrood_synchronization.messages import StreamPosition
from semantic_digital_twin.adapters.world_entity_kwargs_tracker import (
    WorldEntityWithIDKwargsTracker,
)
from semantic_digital_twin.world import World


@dataclass(kw_only=True)
class MotionServer(StatechartRunParticipant):
    """
    The motion lifecycle of Giskard.

    While idle, the server keeps the world in sync with the outside and waits for a goal
    of its action or a statechart its peers offer. An accepted goal is parsed, executed
    by the control loop and always answered, even if it fails.
    """

    executor: StatechartExecutor
    """
    Compiles and ticks the motion statecharts of incoming goals.
    """

    action_server: ActionServerHandler
    """
    Receives goals and returns their results.
    """

    control_loop: ControlLoop
    """
    Executes a compiled motion statechart.
    """

    client_watchdog: ClientWatchdog
    """
    Watches the client of the running goal, so that a motion nobody waits for any more
    is stopped instead of run to its end.
    """

    world_updates: IncomingWorldUpdates
    """
    Applies the world updates of other processes that the control loop could not.
    """

    outgoing_world_updates: OutgoingWorldUpdates
    """
    Tells which changes of this world the running goal published to the other processes.
    """

    feedback_publisher: ActionFeedbackPublisher
    """
    Reports the state of the motion statechart to the action client.
    """

    inputs: WorldStateInputs
    """
    Writes the state of the robot into the world while waiting for a goal.
    """

    cycle_counter: CycleCounter
    """
    Ticked once per idle cycle and, through the control loop, once per control cycle.
    """

    debug_expression_publishing: DebugExpressionPublishing
    """
    The extension of :attr:`executor` that publishes the debug expressions of a goal
    that asks for them.
    """

    trajectory_recording: WorldStateTrajectoryRecording
    """
    The extension of :attr:`executor` that records the trajectory of a goal that asks
    for its plot.
    """

    statechart_synchronizer: TickedStatechartSynchronizer
    """
    The extension of :attr:`executor` that publishes the changes of the motion
    statechart of every goal to its client.
    """

    plot_directory: RunPlotDirectory = field(
        default_factory=lambda: PlotArchive().start_run()
    )
    """
    Where the debug plots of the goals this server runs are written, apart from those of
    every other server.
    """

    idle_frequency: float = 20.0
    """
    Frequency in hertz at which the idle loop runs.
    """

    world_update_timeout: float = 30.0
    """
    Seconds a goal waits for the change of the world it was built on.
    """

    idle_pacer: RealTimePacer = field(init=False)
    """
    Paces the idle loop to ``idle_frequency``.
    """

    _background_thread: Thread | None = field(init=False, default=None, repr=False)
    """
    The thread running :meth:`live`, if it was started with :meth:`start_in_background`.
    """

    _stop_requested: Event = field(init=False, default_factory=Event, repr=False)
    """
    Set by :meth:`stop` to make :meth:`live` return after its current idle cycle.
    """

    def __post_init__(self) -> None:
        """
        Take part in the runs offered on :attr:`channel`, and pace the idle loop to
        :attr:`idle_frequency`.
        """
        super().__post_init__()
        self.idle_pacer = RealTimePacer()
        self.idle_pacer.target_frequency = self.idle_frequency

    @property
    def world(self) -> World:
        return self.executor.context.world

    # %% waiting for goals

    def live(self) -> None:
        """
        Run the idle loop until ROS shuts down or :meth:`stop` is called.

        A KeyboardInterrupt is raised when the process is asked to shut down (see
        :class:`~giskardpy.middleware.ros2.graceful_shutdown.GracefulShutdownSignals`),
        whether that happens while idle or while a goal is running. Either way the robot
        is stopped before the interrupt is allowed to propagate further.
        """
        background_node.get_node().get_logger().info("giskard is ready")
        try:
            while rclpy.ok() and not self._stop_requested.is_set():
                self.run_idle_cycle()
                self.idle_pacer.sleep()
        except KeyboardInterrupt:
            background_node.get_node().get_logger().info(
                "Interrupted, stopping the robot."
            )
            self.control_loop.stop()
            raise

    def start_in_background(self) -> None:
        """
        Run :meth:`live` on a new background thread.
        """
        self._stop_requested.clear()
        self._background_thread = Thread(target=self.live, name="motion server")
        self._background_thread.start()

    def stop(self, *, timeout: float = 2.0) -> None:
        """
        Make a background :meth:`live` loop return and wait for it to finish.

        Does nothing if :meth:`start_in_background` was never called.

        :param timeout: Seconds to wait for the loop to notice and exit.
        :raises MotionServerThreadStillRunningError: If it has not stopped by then.
        """
        self._stop_requested.set()
        if self._background_thread is None:
            return
        self._background_thread.join(timeout)
        if self._background_thread.is_alive():
            raise MotionServerThreadStillRunningError(timeout=timeout)
        self._background_thread = None

    def run_idle_cycle(self) -> None:
        """
        Apply everything that happened outside of Giskard, then execute a goal if one is
        waiting, or else take part in a run its peers offered; goals arriving during
        such a run are rejected.
        """
        if self.world.world_is_being_modified:
            return
        self.world_updates.apply_all()
        self.inputs.synchronize_and_announce()
        self.cycle_counter.tick()
        if self.action_server.has_goal():
            self.action_server.accept_goal()
            self.execute_goal()
            return
        offered_run = self.take_next_offered_run(timeout=timedelta(0))
        if offered_run is None:
            return
        self.action_server.rejects_goals.set()
        self.take_part(offered_run=offered_run)
        self.action_server.rejects_goals.clear()

    # %% executing goals

    def execute_goal(self) -> None:
        """
        Execute the accepted goal and answer the client, whatever happens.

        A goal that fails before its statechart compiled reports no states and has no
        trajectory to plot.
        """
        self.start_motion()
        error: Exception | None = None
        debug_output = DebugOutput()
        try:
            goal = MotionGoal.from_json(
                data=json.loads(self.action_server.goal_msg.goal)
            )
            debug_output = goal.debug_output
            self.client_watchdog.watch(
                goal=PeerAnnouncement(
                    statechart_id=goal.statechart_id, peer=goal.client
                )
            )
            self.wait_for_required_world_updates(
                required_position=goal.required_position
            )
            self.compile_goal(goal=goal)
            self.control_loop.run(
                interruption=ActionGoalInterruption(
                    action_server=self.action_server,
                    client_watchdog=self.client_watchdog,
                )
            )
        except Exception as exception:
            if not (
                isinstance(exception, DataclassException)
                and not exception.print_stack_trace
            ):
                traceback.print_exc()
            error = exception
        finally:
            self.finish_goal(error=error, debug_output=debug_output)

    def start_motion(self) -> None:
        """
        Forget the motion statechart of the previous motion, and count only what is
        recorded and published from now on as part of the next one.
        """
        self.executor.statechart = None
        self.trajectory_recording.start_trajectory(executor=self.executor)
        self.outgoing_world_updates.start_goal()

    def wait_for_required_world_updates(
        self, *, required_position: StreamPosition | None
    ) -> None:
        """
        Wait until the world contains the change the goal was built on.

        The change is the one the client published, so a client that left is never going
        to deliver it and waiting out the timeout would only delay the answer.

        :raises RequiredWorldUpdateNotReceivedError: If that change does not arrive
            within ``world_update_timeout``.
        :raises RequiredWorldUpdateNotAppliedError: If an update of the client could not
            be applied to the world.
        :raises ClientDisconnectedError: If the client of the goal disconnects while its
            change is awaited.
        """
        if required_position is None:
            return
        deadline = time.monotonic() + self.world_update_timeout
        while True:
            self.world_updates.apply_all()
            if self.world_updates.has_applied(position=required_position):
                return
            divergence = self.world_updates.divergence_from(
                publisher=required_position.origin
            )
            if divergence is not None:
                raise RequiredWorldUpdateNotAppliedError(
                    publisher_name=required_position.origin.sender.node_name,
                    failed_sequence_number=divergence.position.sequence_number,
                    awaited_sequence_number=required_position.sequence_number,
                    raised_from=divergence,
                )
            if self.client_watchdog.is_client_gone():
                raise ClientDisconnectedError(client=self.client_watchdog.client)
            if time.monotonic() >= deadline:
                raise RequiredWorldUpdateNotReceivedError(
                    current_sequence_number=self.outgoing_world_updates.world_synchronizer.published_sequence_number,
                    publisher_name=required_position.origin.sender.node_name,
                    awaited_sequence_number=required_position.sequence_number,
                    timeout=self.world_update_timeout,
                )
            self.idle_pacer.sleep()

    def compile_goal(self, *, goal: MotionGoal) -> None:
        """
        Turn the goal message into a compiled motion statechart, see
        :meth:`compile_motion_statechart`.
        """
        background_node.get_node().get_logger().info(
            f"Parsing goal #{self.action_server.goal_id} message."
        )
        self.compile_motion_statechart(
            motion_statechart=goal.parse_motion_statechart(
                context=self.executor.context, **self.reading_kwargs()
            ),
            debug_output=goal.debug_output,
        )
        background_node.get_node().get_logger().info("Done parsing goal message.")

    def reading_kwargs(self) -> dict[str, Any]:
        """
        :return: The keyword arguments a motion statechart is read with: the entities of
            the world, and, if the context of :attr:`executor` names a framework,
            reading as that framework, so that the nodes another framework ticks become
            stand-ins, see :class:`~cramph.node.ReadingFramework`.
        """
        tracker = WorldEntityWithIDKwargsTracker.from_world(world=self.world)
        kwargs = tracker.create_kwargs()
        kwargs["world"] = self.world
        framework = self.executor.context.framework
        if framework is not None:
            kwargs.update(ReadingFramework(reader=framework).create_kwargs())
        return kwargs

    def compile_motion_statechart(
        self, *, motion_statechart: Statechart, debug_output: DebugOutput
    ) -> None:
        """
        Compile `motion_statechart` with :attr:`executor`, producing what `debug_output`
        asks for.
        """
        self.debug_expression_publishing.publishes_markers = (
            debug_output.publishes_expression_markers
        )
        self.trajectory_recording.appends_every_tick = debug_output.plots_trajectory
        self.executor.compile(statechart=motion_statechart)

    def write_trajectory_plot(self) -> None:
        """
        Plot the trajectory the goal recorded into :attr:`plot_directory`.

        A plot that fails is only reported as a warning, because it is debug output and
        does not change what the motion did.
        """
        plotter = self.trajectory_recording.plotter
        if not plotter.has_trajectory_to_plot:
            return
        goal_id = self.action_server.goal_id
        file_name = self.plot_directory.goal_plot_path(
            plot_kind=GoalPlotKind.TRAJECTORY, goal_id=goal_id
        )
        try:
            plotter.plot_trajectory(file_name=file_name)
        except Exception as exception:
            background_node.get_node().get_logger().warning(
                f"Could not plot the trajectory of goal #{goal_id}: {exception}"
            )

    def finish_goal(
        self, *, error: Exception | None, debug_output: DebugOutput
    ) -> None:
        """
        Stop the robot, write the trajectory plot the goal asked for, clean up the
        motion statechart, publish its final changes and answer the client, even if
        cleaning up fails, so that a failure here cannot make it wait forever.
        """
        try:
            self.client_watchdog.stop_watching()
            self.stop_motion()
            if debug_output.plots_trajectory:
                self.write_trajectory_plot()
            self.feedback_publisher.publish()
        finally:
            self.action_server.result_message = self.create_result(error=error)
            self.action_server.send_result()

    def stop_motion(self) -> None:
        """
        Stop the robot, clean up the motion statechart and publish its final changes.
        """
        self.control_loop.stop()
        if self.executor.statechart is None:
            return
        self.executor.statechart.cleanup_nodes()
        self.statechart_synchronizer.publish_changes(
            tick_count=self.executor.tick_count
        )

    def create_result(self, *, error: Exception | None) -> JsonAction.Result:
        """
        Mark the goal as canceled, aborted or succeeded and name how far it published.

        A failed goal also reports the error, so that the client can rebuild and raise
        the very same exception, see :class:`~cramph.statechart_run.ErrorReport`.
        """
        match error:
            case ExecutionCanceledException():
                self.action_server.set_canceled()
                background_node.get_node().get_logger().warning(
                    "Goal canceled by user."
                )
            case None:
                self.action_server.set_succeeded()
                background_node.get_node().get_logger().info("Goal succeeded.")
            case _:
                self.action_server.set_aborted()
                background_node.get_node().get_logger().error(f"Goal aborted: {error}")
        result_data = self.create_published_positions()
        if error is not None:
            result_data["error"] = to_json(ErrorReport.from_exception(error=error))
        result = JsonAction.Result()
        result.result = json.dumps(result_data)
        return result

    def create_published_positions(self) -> dict[str, Any]:
        """
        Collect how far the goal published its changes, see
        :meth:`ActionFeedbackPublisher.create_published_positions`.

        A goal whose statechart could not be compiled published none.
        """
        if self.executor.statechart is None:
            return {}
        return self.feedback_publisher.create_published_positions()

    # %% running statecharts offered by peers

    @property
    def is_busy(self) -> bool:
        """
        Also busy while a goal of the action waits or runs, see
        :attr:`StatechartRunParticipant.is_busy`.
        """
        return (
            super().is_busy
            or self.action_server.has_goal()
            or self.action_server.is_running_goal()
        )

    def prepare(self, *, offer: StatechartRunOffer) -> None:
        """
        :raises RequiredWorldUpdateNotReceivedError: If a change of the world the
            statechart builds on does not arrive within :attr:`world_update_timeout`.
        :raises RequiredWorldUpdateNotAppliedError: If an update of the world could not
            be applied.
        """
        self.start_motion()
        for position in offer.required_positions:
            self.wait_for_required_world_updates(required_position=position)
        self.compile_motion_statechart(
            motion_statechart=Statechart.from_json(
                data=json.loads(offer.statechart_document),
                context=self.executor.context,
                **self.reading_kwargs(),
            ),
            debug_output=DebugOutput(),
        )
        self.statechart_synchronizer.record_applied(position=offer.statechart_position)

    def run(self, *, interruption: RunInterruption) -> None:
        self.control_loop.run(interruption=interruption)

    def end_run(self) -> list[StreamPosition]:
        self.stop_motion()
        world_position = self.outgoing_world_updates.published_position_of_goal()
        statechart_position = (
            self.statechart_synchronizer.latest_published_position
            if self.statechart_synchronizer.published_sequence_number > 0
            else None
        )
        return [
            position
            for position in (world_position, statechart_position)
            if position is not None
        ]
