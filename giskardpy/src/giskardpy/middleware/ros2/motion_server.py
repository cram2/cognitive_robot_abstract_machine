"""
The server that runs motions in the control loop of Giskard: the statecharts its peers
offer to run together.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import timedelta
from threading import Event, Thread
from typing_extensions import Any

import rclpy

from cramph.executor import RealTimePacer, StatechartExecutor
from cramph.node import ReadingFramework
from cramph.statechart_run import (
    RunInterruption,
    StatechartRunOffer,
    StatechartRunParticipant,
)
from cramph.statechart_stream import TickedStatechartSynchronizer
from semantic_digital_twin.adapters.ros import background_node
from giskardpy.middleware.ros2.control_loop import ControlLoop
from giskardpy.middleware.ros2.cycle_counter import CycleCounter
from giskardpy.middleware.ros2.debug_output import DebugOutput
from giskardpy.middleware.ros2.exceptions import (
    MotionServerThreadStillRunningError,
    RequiredWorldUpdateNotAppliedError,
    RequiredWorldUpdateNotReceivedError,
)
from semantic_digital_twin.input_synchronization import WorldStateInputs
from giskardpy.middleware.ros2.plot_archive import (
    GoalPlotKind,
    PlotArchive,
    RunPlotDirectory,
)
from giskardpy.motion_control import WorldStateTrajectoryRecording
from giskardpy.motion_statechart.debug_expression_publisher import (
    DebugExpressionPublishing,
)
from giskardpy.middleware.ros2.world_updates import (
    IncomingWorldUpdates,
    OutgoingWorldUpdates,
)
from krrood_synchronization.messages import StreamPosition
from semantic_digital_twin.adapters.world_entity_kwargs_tracker import (
    WorldEntityWithIDKwargsTracker,
)
from semantic_digital_twin.world import World


@dataclass(kw_only=True)
class MotionServer(StatechartRunParticipant):
    """
    The motion lifecycle of Giskard.

    While idle, the server keeps the world in sync with the outside and waits for a
    statechart its peers offer, whose motion nodes it then ticks in the control loop.
    """

    executor: StatechartExecutor
    """
    Compiles and ticks the motion statecharts of the offered runs.
    """

    control_loop: ControlLoop
    """
    Executes a compiled motion statechart.
    """

    world_updates: IncomingWorldUpdates
    """
    Applies the world updates of other processes that the control loop could not.
    """

    outgoing_world_updates: OutgoingWorldUpdates
    """
    Tells which changes of this world the running motion published to the other
    processes.
    """

    inputs: WorldStateInputs
    """
    Writes the state of the robot into the world while waiting for a run.
    """

    cycle_counter: CycleCounter
    """
    Ticked once per idle cycle and, through the control loop, once per control cycle.
    """

    debug_expression_publishing: DebugExpressionPublishing
    """
    The extension of :attr:`executor` that publishes the debug expressions of a run
    whose offer asks for them.
    """

    trajectory_recording: WorldStateTrajectoryRecording
    """
    The extension of :attr:`executor` that records the trajectory of a run whose offer
    asks for its plot.
    """

    statechart_synchronizer: TickedStatechartSynchronizer
    """
    The extension of :attr:`executor` that publishes the changes of the motion
    statechart of every run to its peers.
    """

    plot_directory: RunPlotDirectory = field(
        default_factory=lambda: PlotArchive().start_run()
    )
    """
    Where the debug plots of the runs this server takes part in are written, apart from
    those of every other server.
    """

    idle_frequency: float = 20.0
    """
    Frequency in hertz at which the idle loop runs.
    """

    world_update_timeout: float = 30.0
    """
    Seconds a run waits for the changes of the world it was built on.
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

    _debug_output: DebugOutput = field(init=False, default_factory=DebugOutput)
    """
    What the offer of the current run asked Giskard to produce to debug it.
    """

    run_number: int = field(init=False, default=0)
    """
    How many runs this server prepared, which numbers the plots of the current one.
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

    # %% waiting for runs

    def live(self) -> None:
        """
        Run the idle loop until ROS shuts down or :meth:`stop` is called.

        A KeyboardInterrupt is raised when the process is asked to shut down (see
        :class:`~giskardpy.middleware.ros2.graceful_shutdown.GracefulShutdownSignals`),
        whether that happens while idle or while a run is going on. Either way the robot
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
        Apply everything that happened outside of Giskard, then take part in a run its
        peers offered, if there is one.
        """
        if self.world.world_is_being_modified:
            return
        self.world_updates.apply_all()
        self.inputs.synchronize_and_announce()
        self.cycle_counter.tick()
        offered_run = self.take_next_offered_run(timeout=timedelta(0))
        if offered_run is None:
            return
        self.take_part(offered_run=offered_run)

    # %% running statecharts offered by peers

    def prepare(self, *, offer: StatechartRunOffer) -> None:
        """
        Compile the copy of the offered statechart, producing what the
        :class:`DebugOutput` of the offer asks for.

        :raises RequiredWorldUpdateNotReceivedError: If a change of the world the
            statechart builds on does not arrive within :attr:`world_update_timeout`.
        :raises RequiredWorldUpdateNotAppliedError: If an update of the world could not
            be applied.
        """
        self._start_motion(debug_output=DebugOutput.from_offer(offer=offer))
        for position in offer.required_positions:
            self.wait_for_required_world_updates(required_position=position)
        self.executor.compile(
            statechart=offer.read_statechart(
                context=self.executor.context, **self.reading_kwargs()
            ),
            starts_nodes=False,
        )
        self.statechart_synchronizer.record_applied(position=offer.statechart_position)

    def run(self, *, interruption: RunInterruption) -> None:
        self.control_loop.run(interruption=interruption)

    def end_run(self) -> list[StreamPosition]:
        self.stop_motion()
        if self._debug_output.plots_trajectory:
            self.write_trajectory_plot()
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

    def _start_motion(self, *, debug_output: DebugOutput) -> None:
        """
        Forget the motion statechart of the previous run, count only what is recorded
        and published from now on as part of the next one, and produce what
        `debug_output` asks for.
        """
        self.run_number += 1
        self._debug_output = debug_output
        self.executor.statechart = None
        self.trajectory_recording.start_trajectory(executor=self.executor)
        self.outgoing_world_updates.start_goal()
        self.debug_expression_publishing.publishes_markers = (
            debug_output.publishes_expression_markers
        )
        self.trajectory_recording.appends_every_tick = debug_output.plots_trajectory

    def wait_for_required_world_updates(
        self, *, required_position: StreamPosition
    ) -> None:
        """
        Wait until the world contains a change the offered statechart was built on.

        :raises RequiredWorldUpdateNotReceivedError: If that change does not arrive
            within :attr:`world_update_timeout`.
        :raises RequiredWorldUpdateNotAppliedError: If an update of its publisher could
            not be applied to the world.
        """
        deadline = time.monotonic() + self.world_update_timeout
        while True:
            self.world_updates.apply_all()
            if self.world_updates.has_caught_up_with(position=required_position):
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
            if time.monotonic() >= deadline:
                raise RequiredWorldUpdateNotReceivedError(
                    current_sequence_number=self.outgoing_world_updates.world_synchronizer.published_sequence_number,
                    publisher_name=required_position.origin.sender.node_name,
                    awaited_sequence_number=required_position.sequence_number,
                    timeout=self.world_update_timeout,
                )
            self.idle_pacer.sleep()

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

    def write_trajectory_plot(self) -> None:
        """
        Plot the trajectory the run recorded into :attr:`plot_directory`.

        A plot that fails is only reported as a warning, because it is debug output and
        does not change what the motion did.
        """
        plotter = self.trajectory_recording.plotter
        if not plotter.has_trajectory_to_plot:
            return
        file_name = self.plot_directory.goal_plot_path(
            plot_kind=GoalPlotKind.TRAJECTORY, goal_id=self.run_number
        )
        try:
            plotter.plot_trajectory(file_name=file_name)
        except Exception as exception:
            background_node.get_node().get_logger().warning(
                f"Could not plot the trajectory of run #{self.run_number}: {exception}"
            )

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
