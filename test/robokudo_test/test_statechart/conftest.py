"""
Fixtures of the tests of RoboKudo's statechart nodes: an executor running perception
nodes and the perception frame context it added.
"""

from __future__ import annotations

# %% Imports

import pytest
from cramph.context import StatechartContext
from cramph.executor import StatechartExecutor
from semantic_digital_twin.world import World

from robokudo.statechart.perception_control import PerceptionControl
from robokudo.statechart.perception_frame_context import PerceptionFrameContext

# %% executor and perception frame context


@pytest.fixture()
def statechart_executor() -> StatechartExecutor:
    """
    :return: An executor with :class:`.PerceptionControl`, ticking statecharts in a
        context on an empty world.
    """
    return StatechartExecutor(
        context=StatechartContext(world=World()), extensions=[PerceptionControl()]
    )


@pytest.fixture()
def perception_frame_context(
    statechart_executor: StatechartExecutor,
) -> PerceptionFrameContext:
    """
    :return: The perception frame context of :func:`statechart_executor`'s context.
    """
    return statechart_executor.context.require_extension(
        extension_type=PerceptionFrameContext
    )
