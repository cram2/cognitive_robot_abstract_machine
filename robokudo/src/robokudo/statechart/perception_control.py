"""
The executor extension that lets an executor run RoboKudo's perception nodes.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from cramph.context import StatechartContext
from cramph.executor import ExecutorExtension

from robokudo.statechart.perception_frame_context import PerceptionFrameContext

# %% perception control


@dataclass(kw_only=True)
class PerceptionControl(ExecutorExtension):
    """
    Gives the context of its executor the :class:`.PerceptionFrameContext` that every
    perception node works on.
    """

    def extend_context(self, *, context: StatechartContext) -> None:
        """
        Add an empty :class:`.PerceptionFrameContext` to `context`, see
        :meth:`~cramph.executor.ExecutorExtension.extend_context`.

        :raises ~cramph.exceptions.DuplicateContextExtensionError: If `context` already
        holds one.
        """
        context.add_extension(extension=PerceptionFrameContext())
