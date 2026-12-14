"""
Manage a native RoboKudo perception process on a borrowed ROS node.
"""

from __future__ import annotations

# %% Imports

from contextlib import ExitStack
from dataclasses import dataclass, field
from sys import maxsize
from threading import Event, Thread

import rclpy
from cramph.executor import TickingExecutorExtension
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
from robokudo.statechart.runner import compile_perception_engine
from robokudo.statechart.visualization import PerceptionVisualizationContext
from robokudo.vis.statechart_viewers import RosImageOutputs, StatechartViewers

if TYPE_CHECKING:
    from cramph.data_types import LifeCycleValue
    from cramph.executor import StatechartExecutor
    from cramph.statechart import Statechart
    from rclpy.node import Node

    from robokudo.statechart.nodes import PerceptionPipeline
    from robokudo.statechart.runner import StatechartAnalysisEngine

# %% Viewer integration


@dataclass(kw_only=True)
class ViewerExecutorExtension(TickingExecutorExtension):
    """
    Pump the desktop on the executor thread after perception publishes its output.
    """

    viewers: StatechartViewers | None
    """
    Desktop and ROS image viewers, when enabled.
    """

    world_visualization: RvizVisualization | None
    """
    RViz view for a world local to this process.
    """

    def after_tick(self, *, executor: StatechartExecutor) -> None:
        """
        Update the local views at :meth:`TickingExecutorExtension.after_tick`.
        """
        world = executor.context.world
        if (
            self.world_visualization is not None
            and world.root is not None
            and not self.world_visualization.is_rendering
        ):
            self.world_visualization.start(world=world)
        if self.viewers is not None:
            self.viewers.pump()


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
    Whether to start another pass automatically.
    """

    once: bool = False
    """
    Whether the process should finish when its first pass reaches an outcome.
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

    _statechart_executor: StatechartExecutor | None = field(
        default=None, init=False, repr=False
    )
    """
    Executor for the chart built during startup.
    """

    _entry_pipeline: PerceptionPipeline = field(init=False, repr=False)
    """
    Pipeline whose outcome is returned when the chart ends.
    """

    _viewers: StatechartViewers | None = field(default=None, init=False, repr=False)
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
            viewers = None
            if self.include_gui:
                viewers = StatechartViewers(
                    visualization=visualization,
                    ros_images=RosImageOutputs(node=self.node),
                    enable_open3d=self.enable_open3d,
                )
                cleanup.callback(viewers.close)
            viewer_extension = ViewerExecutorExtension(
                viewers=viewers, world_visualization=world_visualization
            )
            engine = self.analysis_engine.build(world=world)
            for camera in engine.cameras.values():
                cleanup.callback(camera.close)
            executor = compile_perception_engine(
                world=world,
                engine=engine,
                visualization=visualization,
                tick_rate=self.tick_rate,
                continuous=self.continuous,
                once=self.once,
                stop_requested=self._should_stop,
                extensions=(viewer_extension,),
            )
            execution_cleanup = cleanup.enter_context(ExitStack())
            execution_cleanup.callback(executor.finish_run)
            viewer_extension.after_tick(executor=executor)

            self.world = world
            self._viewers = viewers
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
        with execution_cleanup:
            if not executor.statechart.is_ended() and not self._should_stop():
                # The executor's run loop finishes its chart even if a tick raises.
                execution_cleanup.pop_all()
                executor.tick_until_end(timeout=maxsize)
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
            or (self._viewers is not None and self._viewers.stop_requested)
        )

    def close(self) -> None:
        """
        Release owned resources so the caller can still use its ROS node.
        """
        self._statechart_executor = None
        self._execution_cleanup = None
        self._viewers = None
        self._cleanup.close()
        self._stop.clear()
