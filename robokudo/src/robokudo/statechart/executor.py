"""
The executor that ticks a RoboKudo perception statechart.
"""

from __future__ import annotations

# %% Imports

from contextlib import ExitStack
from dataclasses import dataclass
from sys import maxsize

from cramph.executor import StatechartExecutor
from cramph.data_types import ObservationStateValue
from cramph.node import EndedByOwner, EndStatechart, StatechartNode
from cramph.statechart import Statechart
from krrood.symbolic_math.symbolic_math import logic_and, logic_not, logic_or
from typing_extensions import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable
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


# %% Perception executor


@dataclass(kw_only=True)
class PerceptionExecutor(StatechartExecutor):
    """
    Compile and run perception pipelines against the cameras in the chart context.
    """

    def compile_pipeline(
        self,
        *,
        pipeline: PerceptionPipeline,
        once: bool,
        continuous: bool = True,
        stop_requested: Callable[[], bool] | None = None,
    ) -> None:
        """
        Compile a fresh pipeline with the selected restart and shutdown policy.

        Engine- defined reset triggers stay available while the chart is active.

        :param pipeline: Entry pipeline whose termination controls the chart.
        :param once: Whether the statechart ends after the first run.
        :param continuous: Whether a completed pass starts another automatically.
        :param stop_requested: Whether the host asked to interrupt the pipeline and end
            the chart.
        """
        statechart = Statechart(context=self.context)
        stop = None
        if stop_requested is not None:
            stop = StopRequestMonitor(stop_requested=stop_requested)
            statechart.add_node(node=stop)
            statechart.add_node(node=EndStatechart.when_true(node=stop))
        statechart.add_node(node=pipeline)
        restart = pipeline.reset_condition
        if not once and continuous:
            restart = logic_or(restart, pipeline.is_terminated)
        if stop is not None:
            pipeline.interrupt_condition = logic_or(
                pipeline.interrupt_condition, stop.observes_true
            )
            restart = logic_and(restart, logic_not(stop.observes_true))
        pipeline.reset_condition = restart
        if once:
            end = EndStatechart()
            statechart.add_node(node=end)
            end.start_condition = pipeline.is_terminated
        self.compile(statechart=statechart)

    def compile(self, *, statechart: Statechart) -> None:
        """
        Differs from :meth:`~cramph.executor.StatechartExecutor.compile` in telling the
        ticking extensions that the tick it runs happened, as after any other tick.

        :param statechart: Chart whose initial tick may already produce viewer data.
        """
        super().compile(statechart=statechart)
        with ExitStack() as failed_compilation:
            failed_compilation.callback(self.finish_run)
            for extension in self.ticking_extensions:
                extension.after_tick(executor=self)
            failed_compilation.pop_all()

    def execute(self) -> None:
        """
        Differs from :meth:`~cramph.executor.StatechartExecutor.execute` in ticking
        without a tick limit.
        """
        if self.statechart.is_ended():
            self.finish_run()
            return
        self.tick_until_end(timeout=maxsize)
