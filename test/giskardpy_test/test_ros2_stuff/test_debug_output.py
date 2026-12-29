"""
The debug output an offer asks Giskard for.
"""

from __future__ import annotations

import pytest

from cramph.data_types import Framework
from cramph.statechart_run import FrameworkRunOptions
from giskardpy.middleware.ros2.debug_output import DebugOutput
from krrood_synchronization.messages import Sender

from ...cramph_test.dataset.statechart_run_mimics import offer_of

# %% reading the debug output from an offer


@pytest.mark.parametrize(
    "debug_output",
    [
        DebugOutput(publishes_expression_markers=True),
        DebugOutput(plots_trajectory=True),
        DebugOutput(publishes_expression_markers=True, plots_trajectory=True),
    ],
)
def test_giskard_reads_the_debug_output_an_offer_asks_for(
    debug_output: DebugOutput,
) -> None:
    offer = offer_of(sender=Sender(node_name="plan", process_id=1))
    offer.run_options = [debug_output.to_run_options()]

    assert DebugOutput.from_offer(offer=offer) == debug_output


def test_an_offer_without_run_options_for_giskard_asks_for_no_debug_output() -> None:
    offer = offer_of(sender=Sender(node_name="plan", process_id=1))
    offer.run_options = [
        FrameworkRunOptions(framework=Framework.ROBOKUDO, document='{"a": 1}')
    ]

    assert DebugOutput.from_offer(offer=offer) == DebugOutput()
