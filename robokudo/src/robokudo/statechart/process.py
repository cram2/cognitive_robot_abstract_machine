"""
Manage a native RoboKudo perception process on a borrowed ROS node.
"""

from __future__ import annotations

# %% Imports

from contextlib import ExitStack
from dataclasses import dataclass, field
from threading import Event, Thread

import rclpy
from cramph.context import StatechartContext
from cramph.executor import RealTimePacer
from cramph.visualization import RvizVisualization
from rclpy.executors import SingleThreadedExecutor
from semantic_digital_twin.adapters.ros.node_registry import ROSNodeRegistry
from semantic_digital_twin.adapters.ros.world_fetcher import (
    find_world_fetcher_service,
    join_shared_world,
)
from semantic_digital_twin.adapters.ros.world_synchronizer import WorldSynchronizer
from semantic_digital_twin.world import World
from typing_extensions import TYPE_CHECKING

from robokudo.defs import PACKAGE_NAME
from robokudo.statechart.exceptions import (
    StatechartProcessAlreadyStarted,
    StatechartProcessRunUnavailable,
)
from robokudo.statechart.executor import PerceptionExecutor
from robokudo.statechart.executor_extensions import (
    ManualRestartExtension,
    ViewerExecutorExtension,
    VisualizationExecutorExtension,
)
from robokudo.statechart.perception_context import (
    PerceptionContext,
    PerceptionVisualizationContext,
)
from robokudo.vis.pipeline_view_manager import (
    PipelineViewManager,
    RosImageOutputs,
)

if TYPE_CHECKING:
    from cramph.data_types import LifeCycleValue
    from cramph.executor import ExecutorExtension
    from cramph.statechart import Statechart
    from rclpy.node import Node

    from robokudo.statechart.nodes import PerceptionPipeline
    from robokudo.statechart.analysis_engine import StatechartAnalysisEngine

# %% Process lifecycle


@dataclass(kw_only=True)
class StatechartRoboKudo:
    """
    Serve a ROS node and run a statechart analysis engine on a world.

    Start, run, and close on the main thread when desktop viewers are enabled.
    """

    node: Node
    """
    Application-owned ROS node borrowed while the process is active.
    """

    analysis_engine: StatechartAnalysisEngine
    """
    Descriptor that registers cameras and builds a fresh entry pipeline.
    """

    world_discovery_timeout: float = 2.0
    """
    Seconds to wait for a server before creating a local world.
    """

    world_fetch_timeout: float = 300.0
    """
    Seconds to allow a discovered server to send its world.
    """

    tick_rate: float = 5.0
    """
    Number of statechart ticks per second when paced.
    """

    include_gui: bool = True
    """
    Whether to show desktop viewers and handle local input.
    """

    publish_ros_images: bool = True
    """
    Publish selected and per-annotator images even when desktop viewers are disabled.
    """

    enable_open3d: bool = True
    """
    Whether to open an Open3D view alongside the image view.
    """

    continuous: bool = True
    """
    Whether a completed pass starts another automatically.
    """

    once: bool = False
    """
    Whether the process should finish when its first pass reaches an outcome, instead of
    starting another pass after each one.
    """

    world: World = field(init=False)
    """
    The perception world, available after a successful start.
    """

    _cleanup: ExitStack = field(default_factory=ExitStack, init=False, repr=False)
    """
    Resources that stay open from start until close.
    """

    _execution_cleanup: ExitStack | None = field(default=None, init=False, repr=False)
    """
    Executor cleanup owed until the run loop takes ownership of it.
    """

    _statechart_executor: PerceptionExecutor | None = field(
        default=None, init=False, repr=False
    )
    """
    Executor for the chart built during startup.
    """

    _entry_pipeline: PerceptionPipeline = field(init=False, repr=False)
    """
    Pipeline whose outcome is returned when the chart ends.
    """

    _view_manager: PipelineViewManager | None = field(
        default=None, init=False, repr=False
    )
    """
    Desktop and ROS image views for the active chart.
    """

    _stop: Event = field(default_factory=Event, init=False, repr=False)
    """
    Stop request that may arrive from a signal handler or another thread.
    """

    def start(self) -> Statechart:
        """
        Compile the engine, open its views, and return the chart for inspection.

        Startup rolls back any acquired resources if a later step fails.
        """
        if self._statechart_executor is not None:
            raise StatechartProcessAlreadyStarted()
        with ExitStack() as cleanup:
            self._serve_ros(cleanup=cleanup)
            viewer = ViewerExecutorExtension(
                view_manager=None, world_visualization=None
            )
            world = self._initialize_world(cleanup=cleanup, viewer=viewer)
            context = self._create_context(world=world, cleanup=cleanup)
            pipeline = self.analysis_engine.build(context=context)
            executor = self._create_executor(
                context=context, pipeline=pipeline, viewer=viewer, cleanup=cleanup
            )
            executor.compile_pipeline(
                pipeline=pipeline,
                once=self.once,
                continuous=self.continuous,
                stop_requested=self._should_stop,
            )
            execution_cleanup = cleanup.enter_context(ExitStack())
            execution_cleanup.callback(executor.finish_run)

            self.world = world
            self._view_manager = viewer.view_manager
            self._entry_pipeline = pipeline
            self._statechart_executor = executor
            self._execution_cleanup = execution_cleanup
            self._cleanup = cleanup.pop_all()
        return executor.statechart

    def _initialize_world(
        self, *, cleanup: ExitStack, viewer: ViewerExecutorExtension
    ) -> World:
        """
        Join an available shared world or create a local world with an RViz view.

        :param cleanup: Owns the synchronizer or local visualization until shutdown.
        :param viewer: Receives the RViz view for a locally owned world.
        :return: World shared by the analysis engine and executor.
        """
        service = find_world_fetcher_service(
            self.node,
            timeout_seconds=self.world_discovery_timeout,
        )
        if service is None:
            viewer.world_visualization = RvizVisualization(
                ros_node=self.node, frame_prefix=f"{PACKAGE_NAME}/"
            )
            cleanup.callback(viewer.world_visualization.stop)
            return World()
        world = join_shared_world(
            self.node,
            timeout_seconds=self.world_fetch_timeout,
        )
        synchronizer = WorldSynchronizer.from_world(world=world)
        cleanup.callback(synchronizer.close)
        return world

    def _create_context(self, *, world: World, cleanup: ExitStack) -> StatechartContext:
        """
        Prepare the session before the descriptor starts creating cameras.

        :param world: World to receive perception updates.
        :param cleanup: Releases registered cameras even if the descriptor fails.
        :return: Chart context with perception and visualization extensions.
        """
        context = StatechartContext(world=world, tick_duration=1 / self.tick_rate)
        perception = PerceptionContext()
        cleanup.callback(perception.close_cameras)
        context.add_extension(extension=perception)
        visualization = PerceptionVisualizationContext(
            publishes_snapshots=self.include_gui or self.publish_ros_images,
            capture_geometries=self.include_gui,
        )
        context.add_extension(extension=visualization)
        return context

    def _create_executor(
        self,
        *,
        context: StatechartContext,
        pipeline: PerceptionPipeline,
        viewer: ViewerExecutorExtension,
        cleanup: ExitStack,
    ) -> PerceptionExecutor:
        """
        Configure publication, desktop rendering and manual restart in tick order.

        :param context: Session holding the world, cameras and viewer data.
        :param pipeline: Entry pipeline eligible for manual restart.
        :param viewer: Tick extension for the session's local views.
        :param cleanup: Owns any desktop windows and image publishers.
        :return: Paced executor ready to compile the pipeline.
        """
        visualization = context.require_extension(
            extension_type=PerceptionVisualizationContext
        )
        manual = not self.once and not self.continuous
        if visualization.publishes_snapshots:
            viewer.view_manager = PipelineViewManager(
                visualization=visualization,
                ros_images=RosImageOutputs(node=self.node)
                if self.publish_ros_images
                else None,
                include_gui=self.include_gui,
                enable_open3d=self.enable_open3d,
                manual=manual,
            )
            cleanup.callback(viewer.view_manager.close)
        extensions: list[ExecutorExtension] = [
            VisualizationExecutorExtension(visualization=visualization),
            viewer,
        ]
        if manual:
            extensions.append(
                ManualRestartExtension(
                    pipeline=pipeline,
                    visualization=visualization,
                    stop_requested=self._should_stop,
                )
            )
        return PerceptionExecutor(
            context=context, extensions=extensions, pacer=RealTimePacer()
        )

    def _serve_ros(self, *, cleanup: ExitStack) -> None:
        """
        Serve the borrowed node and release it before clearing its registration.

        :param cleanup: Stops the ROS worker before unregistering the borrowed node.
        """
        registry = ROSNodeRegistry()
        registry.register(node=self.node)
        cleanup.callback(registry.clear, expected_node=self.node)
        ros_executor = SingleThreadedExecutor(context=self.node.context)
        worker = Thread(target=ros_executor.spin, daemon=True)

        cleanup.callback(self._stop_ros, executor=ros_executor, worker=worker)
        ros_executor.add_node(self.node)
        worker.start()

    @staticmethod
    def _stop_ros(*, executor: SingleThreadedExecutor, worker: Thread) -> None:
        """
        Finish pending ROS callbacks before returning the node to its owner.

        :param executor: Executor serving the borrowed node.
        :param worker: Spin thread, which may still be unstarted during rollback.
        """
        executor.shutdown()
        if worker.ident is not None:
            worker.join()

    def run(self) -> LifeCycleValue | None:
        """
        Run the started chart and return its entry outcome, or None on host shutdown.
        """
        executor = self._statechart_executor
        execution_cleanup = self._execution_cleanup
        if executor is None or execution_cleanup is None:
            raise StatechartProcessRunUnavailable()
        self._execution_cleanup = None
        execution_cleanup.pop_all()
        executor.execute()
        if self._should_stop():
            return None
        return self._entry_pipeline.life_cycle_state

    def request_stop(self) -> None:
        """
        Ask the active chart to stop at the next opportunity.
        """
        self._stop.set()

    def _should_stop(self) -> bool:
        """
        Check signal requests, ROS shutdown, and desktop exit.
        """
        return (
            self._stop.is_set()
            or not rclpy.ok(context=self.node.context)
            or (self._view_manager is not None and self._view_manager.stop_requested)
        )

    def close(self) -> None:
        """
        Release owned resources so the caller can still use its ROS node.
        """
        self._statechart_executor = None
        self._execution_cleanup = None
        self._view_manager = None
        self._cleanup.close()
        self._stop.clear()
