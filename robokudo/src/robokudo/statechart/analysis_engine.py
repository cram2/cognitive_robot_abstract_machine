"""
The analysis engines the native RoboKudo command loads and runs.
"""

from __future__ import annotations

# %% Imports

from abc import ABC, abstractmethod
from dataclasses import dataclass

from cramph.data_types import ObservationStateValue
from cramph.node import EndedByOwner, EndStatechart, StatechartNode
from cramph.statechart import Statechart
from krrood.symbolic_math.symbolic_math import logic_and, logic_not, logic_or
from typing_extensions import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    from cramph.context import StatechartContext
    from semantic_digital_twin.world import World

    from robokudo.io.camera_interface import CameraInterface
    from robokudo.statechart.nodes import PerceptionPipeline

# %% Chart shutdown


@dataclass(kw_only=True, eq=False, repr=False)
class StopRequestMonitor(EndedByOwner, StatechartNode):
    """
    Expose the host's stop request as a statechart observation.
    """

    stop_requested: Callable[[], bool]
    """
    Whether ROS, a signal, or the desktop asked the chart to stop.
    """

    def on_tick(self) -> ObservationStateValue:
        """
        Report whether shutdown was requested at :meth:`StatechartNode.on_tick`.
        """
        if self.stop_requested():
            return ObservationStateValue.TRUE
        return ObservationStateValue.FALSE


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

    def create_statechart(
        self,
        *,
        context: StatechartContext,
        once: bool,
        continuous: bool = True,
        stop_requested: Callable[[], bool] | None = None,
    ) -> Statechart:
        """
        Create a statechart in `context` with the selected entry pipeline run policy.
        Engine-defined reset triggers stay available while the chart is active.

        :param once: Whether the statechart ends after the first run.
        :param continuous: Whether a completed pass starts another automatically.
        :param stop_requested: Whether the host asked to interrupt the pipeline and end
            the chart.
        """
        statechart = Statechart(context=context)
        stop = None
        if stop_requested is not None:
            stop = StopRequestMonitor(stop_requested=stop_requested)
            statechart.add_node(node=stop)
            statechart.add_node(node=EndStatechart.when_true(node=stop))
        statechart.add_node(node=self.pipeline)
        restart = self.pipeline.reset_condition
        if not once and continuous:
            restart = logic_or(restart, self.pipeline.is_terminated)
        if stop is not None:
            self.pipeline.interrupt_condition = logic_or(
                self.pipeline.interrupt_condition, stop.observes_true
            )
            restart = logic_and(restart, logic_not(stop.observes_true))
        self.pipeline.reset_condition = restart
        if not once:
            return statechart
        end = EndStatechart()
        statechart.add_node(node=end)
        end.start_condition = self.pipeline.is_terminated
        return statechart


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
