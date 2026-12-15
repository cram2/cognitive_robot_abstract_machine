"""
The analysis engines the native RoboKudo command loads and runs.
"""

from __future__ import annotations

# %% Imports

from abc import ABC, abstractmethod
from dataclasses import dataclass

from cramph.node import EndStatechart
from cramph.statechart import Statechart
from typing_extensions import TYPE_CHECKING

if TYPE_CHECKING:
    from cramph.context import StatechartContext
    from semantic_digital_twin.world import World

    from robokudo.io.camera_interface import CameraInterface
    from robokudo.statechart.nodes import PerceptionPipeline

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
        self, *, context: StatechartContext, once: bool
    ) -> Statechart:
        """
        Create a statechart in `context` that starts :attr:`pipeline` again after each
        of its runs, whatever the outcome.

        :param once: Whether the statechart instead ends after the first run.
        """
        statechart = Statechart(context=context)
        statechart.add_node(node=self.pipeline)
        if not once:
            self.pipeline.reset_condition = self.pipeline.is_terminated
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
