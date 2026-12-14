"""
Compile and step one native RoboKudo analysis engine.
"""

from __future__ import annotations

# %% Imports

from abc import ABC, abstractmethod
from contextlib import ExitStack
from dataclasses import dataclass, field

from cramph.context import StatechartContext
from cramph.data_types import ObservationStateValue
from cramph.executor import RealTimePacer, StatechartExecutor, TickingExecutorExtension
from cramph.node import EndedByOwner, EndStatechart, StatechartNode
from cramph.statechart import Statechart
from krrood.symbolic_math.symbolic_math import logic_or
from typing_extensions import TYPE_CHECKING

from robokudo.statechart.nodes import AnnotatorNode, PerceptionPipeline
from robokudo.statechart.perception_context import PerceptionContext
from robokudo.statechart.visualization import PerceptionVisualizationContext

if TYPE_CHECKING:
    from collections.abc import Callable

    from cramph.executor import Executor, ExecutorExtension
    from semantic_digital_twin.world import World

    from robokudo.io.camera_interface import CameraInterface

# %% Analysis engine contract


@dataclass(kw_only=True)
class StatechartEngine:
    """
    The entry pipeline and the cameras it and its nested pipelines may read.
    """

    pipeline: PerceptionPipeline
    """
    The root of one run, which may contain nested pipelines.
    """

    cameras: dict[str, CameraInterface]
    """
    Cameras exposed under the names used by pipelines.
    """


@dataclass(kw_only=True)
class StatechartAnalysisEngine(ABC):
    """
    An analysis engine loadable by the native RoboKudo command.
    """

    @abstractmethod
    def build(self, *, world: World) -> StatechartEngine:
        """
        Create fresh pipeline nodes and configure their camera interfaces.
        """


# %% Tick integration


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


# %% Entry pipeline lifecycle


@dataclass(kw_only=True)
class PipelineRestartExtension(TickingExecutorExtension):
    """
    Request another entry pass once the current one reaches an outcome.
    """

    pipeline: PerceptionPipeline
    """
    Entry pipeline eligible for repetition.
    """

    visualization: PerceptionVisualizationContext
    """
    Source of requests to run another pass.
    """

    continuous: bool
    """
    Whether a terminal pass starts another without an explicit request.
    """

    stop_requested: Callable[[], bool] | None = None
    """
    Whether the host has requested shutdown before the next pass.
    """

    _restart_requested: bool = field(default=False, init=False)
    """
    A trigger waiting for the current entry run to finish.
    """

    def before_tick(self, *, executor: StatechartExecutor) -> None:
        """
        Use :meth:`TickingExecutorExtension.before_tick` to schedule a reset.
        """
        if self.stop_requested is not None and self.stop_requested():
            return
        self._restart_requested |= bool(self.visualization.take_triggers())
        if self.pipeline.life_cycle_state.is_terminal and (
            self._restart_requested or self.continuous
        ):
            executor.statechart.request_reset(node=self.pipeline)
            self._restart_requested = False


@dataclass(kw_only=True, eq=False, repr=False)
class StopRequestMonitor(EndedByOwner, StatechartNode):
    """
    Observe when the host requests shutdown of the chart.
    """

    stop_requested: Callable[[], bool]
    """
    Whether ROS, a signal, or the desktop asked the chart to stop.
    """

    def on_tick(self) -> ObservationStateValue:
        """
        Report a host stop request at :meth:`StatechartNode.on_tick`.
        """
        if self.stop_requested():
            return ObservationStateValue.TRUE
        return ObservationStateValue.FALSE


def compile_perception_engine(
    *,
    world: World,
    engine: StatechartEngine,
    visualization: PerceptionVisualizationContext,
    tick_rate: float = 5.0,
    continuous: bool = True,
    once: bool = False,
    stop_requested: Callable[[], bool] | None = None,
    extensions: tuple[ExecutorExtension, ...] = (),
) -> StatechartExecutor:
    """
    Compile an engine with the camera, visualization, and entry-run policies.

    A host shutdown can end any chart. A single-pass chart also ends when its entry
    reaches an outcome. The caller owns cleanup if it drives ticks individually.
    """
    context = StatechartContext(world=world, tick_duration=1 / tick_rate)
    context.add_extension(extension=PerceptionContext(camera_interfaces=engine.cameras))
    context.add_extension(extension=visualization)
    statechart = Statechart(context=context)
    policy_extensions: list[ExecutorExtension] = []
    pipeline = engine.pipeline
    if stop_requested is not None:
        stop = StopRequestMonitor(stop_requested=stop_requested)
        pipeline.interrupt_condition = logic_or(
            pipeline.interrupt_condition, stop.observes_true
        )
        statechart.add_node(node=stop)
        statechart.add_node(node=EndStatechart.when_true(node=stop))
    if once:
        end = EndStatechart()
        end.start_condition = pipeline.is_terminated
        statechart.add_node(node=end)
    else:
        policy_extensions.append(
            PipelineRestartExtension(
                pipeline=pipeline,
                visualization=visualization,
                continuous=continuous,
                stop_requested=stop_requested,
            )
        )
    statechart.add_node(node=pipeline)
    executor = StatechartExecutor(
        context=context,
        extensions=[
            *policy_extensions,
            VisualizationExecutorExtension(visualization=visualization),
            *extensions,
        ],
        pacer=RealTimePacer(),
    )
    executor.compile(statechart=statechart)
    with ExitStack() as cleanup:
        cleanup.callback(executor.finish_run)
        visualization.publish_pending()
        cleanup.pop_all()
    return executor
