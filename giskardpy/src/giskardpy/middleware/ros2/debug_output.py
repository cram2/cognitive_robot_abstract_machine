"""
What Giskard produces, besides the motion, to debug one run.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from cramph.data_types import Framework
from cramph.statechart_run import FrameworkRunOptions, StatechartRunOffer
from krrood.adapters.json_serializer import from_json, to_json

# %% debugging a run


@dataclass(frozen=True, kw_only=True)
class DebugOutput:
    """
    What Giskard produces, besides the motion, to debug one run, as the offer of the run
    asks for it.
    """

    publishes_expression_markers: bool = False
    """
    Whether Giskard publishes the spatial debug expressions of the running nodes as RViz
    markers while the run goes on.
    """

    plots_trajectory: bool = False
    """
    Whether Giskard records the trajectory of the run and plots it to a pdf once the
    robot stopped; the end of the run arrives only once the plot is drawn.
    """

    def to_run_options(self) -> FrameworkRunOptions:
        """
        :return: The run options asking Giskard for this debug output, for an offer.
        """
        return FrameworkRunOptions(
            framework=Framework.GISKARDPY, document=json.dumps(to_json(self))
        )

    @classmethod
    def from_offer(cls, *, offer: StatechartRunOffer) -> DebugOutput:
        """
        :return: The debug output `offer` asks Giskard for, none if it asks for none.
        """
        document = offer.run_options_document(framework=Framework.GISKARDPY)
        if document is None:
            return cls()
        return from_json(json.loads(document))
