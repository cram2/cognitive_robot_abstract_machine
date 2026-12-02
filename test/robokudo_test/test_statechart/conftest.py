"""
Fixtures of the tests of RoboKudo's statechart nodes: an executor running perception
nodes and the perception frame context its context holds.
"""

from __future__ import annotations

# %% Imports

import pytest
from cramph.context import StatechartContext
from cramph.executor import StatechartExecutor
from semantic_digital_twin.world import World

from robokudo.statechart.perception_frame_context import PerceptionFrameContext

# %% executor and perception frame context


@pytest.fixture()
def statechart_executor() -> StatechartExecutor:
    """
    :return: An executor ticking statecharts in a context on an empty world that holds
        a :class:`.PerceptionFrameContext`.
    """
    context = StatechartContext(world=World())
    context.add_extension(extension=PerceptionFrameContext())
    return StatechartExecutor(context=context)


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
