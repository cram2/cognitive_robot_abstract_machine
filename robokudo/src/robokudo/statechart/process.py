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
from robokudo.statechart.perception_context import PerceptionVisualizationContext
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
    Descriptor that builds a fresh engine for this process and world.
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
    Whether to show desktop viewers and publish annotator images.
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

        :raises WorldFetchCancelled: A stop request interrupted startup's world wait.
        """
        if self._statechart_executor is not None:
            raise StatechartProcessAlreadyStarted()
        with ExitStack() as cleanup:
            self._serve_ros(cleanup=cleanup)
            world_visualization = None
            if (
                find_world_fetcher_service(
                    self.node,
                    timeout_seconds=self.world_discovery_timeout,
                    stop_requested=self._should_stop,
                )
                is None
            ):
                world = World()
                world_visualization = RvizVisualization(
                    ros_node=self.node, frame_prefix=f"{PACKAGE_NAME}/"
                )
                cleanup.callback(world_visualization.stop)
            else:
                world = join_shared_world(
                    self.node,
                    timeout_seconds=self.world_fetch_timeout,
                    stop_requested=self._should_stop,
                )
                synchronizer = WorldSynchronizer.from_world(world=world)
                cleanup.callback(synchronizer.close)

            visualization = PerceptionVisualizationContext(
                publishes_snapshots=self.include_gui
            )
            view_manager = None
            if self.include_gui:
                view_manager = PipelineViewManager(
                    visualization=visualization,
                    ros_images=RosImageOutputs(node=self.node),
                    enable_open3d=self.enable_open3d,
                    manual=not self.once and not self.continuous,
                )
                cleanup.callback(view_manager.close)
            viewer_extension = ViewerExecutorExtension(
                view_manager=view_manager, world_visualization=world_visualization
            )
            engine = self.analysis_engine.build(world=world)
            for camera in engine.cameras.values():
                cleanup.callback(camera.close)
            context = StatechartContext(world=world, tick_duration=1 / self.tick_rate)
            context.add_extension(extension=visualization)
            extensions: list[ExecutorExtension] = [
                VisualizationExecutorExtension(visualization=visualization),
                viewer_extension,
            ]
            if not self.once and not self.continuous:
                extensions.append(
                    ManualRestartExtension(
                        pipeline=engine.pipeline,
                        visualization=visualization,
                        stop_requested=self._should_stop,
                    )
                )
            executor = PerceptionExecutor(
                context=context,
                cameras=engine.cameras,
                extensions=extensions,
                pacer=RealTimePacer(),
            )
            executor.compile(
                statechart=engine.create_statechart(
                    context=executor.context,
                    once=self.once,
                    continuous=self.continuous,
                    stop_requested=self._should_stop,
                )
            )
            execution_cleanup = cleanup.enter_context(ExitStack())
            execution_cleanup.callback(executor.finish_run)

            self.world = world
            self._view_manager = view_manager
            self._entry_pipeline = engine.pipeline
            self._statechart_executor = executor
            self._execution_cleanup = execution_cleanup
            self._cleanup = cleanup.pop_all()
        return executor.statechart

    def _serve_ros(self, *, cleanup: ExitStack) -> None:
        """
        Serve the borrowed node and release it before clearing its registration.
        """
        registry = ROSNodeRegistry()
        registry.register(node=self.node)
        cleanup.callback(registry.clear, expected_node=self.node)
        ros_executor = SingleThreadedExecutor(context=self.node.context)
        worker = Thread(target=ros_executor.spin, daemon=True)

        def stop_serving_ros() -> None:
            """
            Stop serving callbacks and wait for the spin thread to exit.
            """
            ros_executor.shutdown()
            if worker.ident is not None:
                worker.join()

        cleanup.callback(stop_serving_ros)
        ros_executor.add_node(self.node)
        worker.start()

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
