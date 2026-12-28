"""
Executor extensions that show what a perception statechart does while it runs.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field

from cramph.executor import TickingExecutorExtension
from typing_extensions import TYPE_CHECKING

from robokudo.statechart.nodes import AnnotatorNode, PerceptionPipeline

if TYPE_CHECKING:
    from collections.abc import Callable

    from cramph.executor import Executor, StatechartExecutor
    from cramph.visualization import RvizVisualization
    from semantic_digital_twin.world import World

    from robokudo.statechart.perception_context import PerceptionVisualizationContext
    from robokudo.vis.pipeline_view_manager import PipelineViewManager

# %% Annotator visualization


@dataclass(kw_only=True)
class VisualizationExecutorExtension(TickingExecutorExtension):
    """
    Connects the viewers to a running perception chart.

    Registration at compile time lets windows open before the first frame arrives. The
    extension delivers input before each tick and publishes requested redraws after it
    settles.
    """

    visualization: PerceptionVisualizationContext
    """
    The context shared by the runner, stages and viewers.
    """

    def after_compile(self, *, executor: Executor) -> None:
        """
        Register compiled output targets after
        :meth:`~cramph.executor.ExecutorExtension.after_compile`.

        :param executor: Executor whose compiled graph defines the active pipeline views.
        """
        self.visualization.sync_pipelines(
            pipelines=executor.statechart.get_nodes_by_type(
                node_type=PerceptionPipeline
            ),
            annotators=executor.statechart.get_nodes_by_type(node_type=AnnotatorNode),
        )

    def before_tick(self, *, executor: StatechartExecutor) -> None:
        """
        Deliver queued input at
        :meth:`~cramph.executor.TickingExecutorExtension.before_tick`.

        :param executor: Executor about to advance the perception chart.
        """
        self.visualization.deliver_inputs()

    def after_tick(self, *, executor: StatechartExecutor) -> None:
        """
        Publish pending redraws at
        :meth:`~cramph.executor.TickingExecutorExtension.after_tick`.

        :param executor: Executor whose latest tick has settled.
        """
        self.visualization.publish_pending()


# %% Manual restart


@dataclass(kw_only=True)
class ManualRestartExtension(TickingExecutorExtension):
    """
    Restart the entry pipeline once it ends and the viewer requests another pass.
    """

    pipeline: PerceptionPipeline
    """
    Entry pipeline eligible for repetition.
    """

    visualization: PerceptionVisualizationContext
    """
    Source of requests to process another frame.
    """

    stop_requested: Callable[[], bool] | None = None
    """
    Whether the host has asked to shut down.
    """

    _restart_requested: bool = field(default=False, init=False)
    """
    Whether a trigger is waiting for the current pass to finish.
    """

    def before_tick(self, *, executor: StatechartExecutor) -> None:
        """
        Apply a pending manual restart at :meth:`TickingExecutorExtension.before_tick`.

        :param executor: Executor about to advance the perception chart.
        """
        if self.stop_requested is not None and self.stop_requested():
            return
        self._restart_requested |= bool(self.visualization.take_triggers())
        if self._restart_requested and self.pipeline.life_cycle_state.is_terminal:
            executor.statechart.request_reset(node=self.pipeline)
            self._restart_requested = False


# %% Viewer integration


@dataclass(kw_only=True)
class ViewerExecutorExtension(TickingExecutorExtension):
    """
    Open the desktop views once the pipeline registry is ready.

    Register this extension after :class:`VisualizationExecutorExtension` so each update
    sees the latest published results.
    """

    view_manager: PipelineViewManager | None
    """
    Manager for the desktop windows and ROS image publishing, when enabled.
    """

    world_visualization: RvizVisualization | None
    """
    RViz view for a world local to this process.
    """

    def after_compile(self, *, executor: Executor) -> None:
        """
        Open waiting views before the first tick at
        :meth:`ExecutorExtension.after_compile`.

        :param executor: Executor whose pipelines have just been registered.
        """
        self._update_views(world=executor.context.world)

    def after_recompile(self, *, executor: StatechartExecutor) -> None:
        """
        Defer rendering to the next settled tick when the graph changes.
        :meth:`TickingExecutorExtension.after_recompile` normally repeats startup.

        :param executor: Executor updating the active graph.
        """

    def after_tick(self, *, executor: StatechartExecutor) -> None:
        """
        Refresh local views at :meth:`TickingExecutorExtension.after_tick`.

        :param executor: Executor whose latest tick has settled.
        """
        self._update_views(world=executor.context.world)

    def _update_views(self, *, world: World) -> None:
        """
        Start RViz once the world has a root and process desktop events.

        :param world: Perception world to render when local visualization is enabled.
        """
        if (
            self.world_visualization is not None
            and world.root is not None
            and not self.world_visualization.is_rendering
        ):
            self.world_visualization.start(world=world)
        if self.view_manager is not None:
            self.view_manager.pump()
