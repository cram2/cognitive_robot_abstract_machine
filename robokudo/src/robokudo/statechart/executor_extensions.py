"""
Executor extensions that show what a perception statechart does while it runs.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from cramph.executor import TickingExecutorExtension
from typing_extensions import TYPE_CHECKING

from robokudo.statechart.nodes import AnnotatorNode, PerceptionPipeline
from robokudo.statechart.visualization import PerceptionVisualizationContext

if TYPE_CHECKING:
    from cramph.executor import Executor, StatechartExecutor
    from cramph.visualization import RvizVisualization

    from robokudo.vis.statechart_viewers import StatechartViewers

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
        """
        self.visualization.deliver_inputs()

    def after_tick(self, *, executor: StatechartExecutor) -> None:
        """
        Publish pending redraws at
        :meth:`~cramph.executor.TickingExecutorExtension.after_tick`.
        """
        self.visualization.publish_pending()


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
