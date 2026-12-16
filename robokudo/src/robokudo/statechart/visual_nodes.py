"""
Statechart controls for publishing a perception preview.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from cramph.data_types import ObservationStateValue
from cramph.node import SucceedsOnObservingTrue
from krrood.patterns.classproperty import classproperty
from typing_extensions import TYPE_CHECKING

from robokudo.statechart.nodes import PerceptionStatechartNode
from robokudo.statechart.perception_context import PerceptionVisualizationContext

if TYPE_CHECKING:
    from cramph.context import ContextExtension

# %% Explicit redraws


@dataclass(eq=False, repr=False, kw_only=True)
class RequestRedraw(SucceedsOnObservingTrue, PerceptionStatechartNode):
    """
    Publish the surrounding pipeline's current output when this tick settles.
    """

    @classproperty
    def required_context_extensions(cls) -> tuple[type[ContextExtension], ...]:
        """
        Extend :meth:`PerceptionStatechartNode.required_context_extensions`.
        """
        return super().required_context_extensions + (PerceptionVisualizationContext,)

    def on_tick(self) -> ObservationStateValue:
        """
        Request a publication even if more stages are still to run.
        """
        visualization = self.context.require_extension(
            extension_type=PerceptionVisualizationContext
        )
        visualization.pipelines[self.find_perception_pipeline()].redraw_requested = True
        return ObservationStateValue.TRUE
