"""
The analysis engines the native RoboKudo command loads and runs.
"""

from __future__ import annotations

# %% Imports

from abc import ABC, abstractmethod
from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

if TYPE_CHECKING:
    from cramph.context import StatechartContext
    from robokudo.statechart.nodes import PerceptionPipeline

# %% Analysis engine contract


@dataclass(kw_only=True)
class StatechartAnalysisEngine(ABC):
    """
    Build the perception pipeline for a new RoboKudo session.
    """

    @abstractmethod
    def build(self, *, context: StatechartContext) -> PerceptionPipeline:
        """
        Register the session's cameras and construct fresh perception nodes.

        :param context: Chart context with the world and perception extensions.
        :return: Entry pipeline for the executor to compile.
        """
