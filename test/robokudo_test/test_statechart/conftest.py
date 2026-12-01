"""
Fixtures of the tests of RoboKudo's statechart nodes: an executor running perception
nodes, and the perception frame context and the camera its context holds.
"""

from __future__ import annotations

# %% Imports

import pytest
from cramph.context import StatechartContext
from cramph.executor import StatechartExecutor
from semantic_digital_twin.world import World

from robokudo.statechart.camera_context import CameraContext
from robokudo.statechart.perception_frame_context import PerceptionFrameContext

from ._camera_mimics import CameraDeliveringFramesOfTheTest, CameraName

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


# %% cameras


@pytest.fixture()
def camera_of_the_test(
    statechart_executor: StatechartExecutor,
) -> CameraDeliveringFramesOfTheTest:
    """
    :return: A camera that :func:`statechart_executor`'s context holds in a
        :class:`.CameraContext` under :attr:`.CameraName.CAMERA_OF_THE_TEST`.
    """
    camera = CameraDeliveringFramesOfTheTest()
    statechart_executor.context.add_extension(
        extension=CameraContext(
            camera_interfaces={CameraName.CAMERA_OF_THE_TEST: camera}
        )
    )
    return camera
