"""
Fixtures of the tests of RoboKudo's statechart nodes: two cameras whose frames the test
delivers, and an executor running perception nodes with the perception frame context its
context holds.
"""

from __future__ import annotations

# %% Imports

import pytest
from cramph.context import StatechartContext
from cramph.executor import StatechartExecutor
from semantic_digital_twin.world import World

from robokudo.statechart.perception_frame_context import PerceptionFrameContext

from ..dataset.camera_mimics import CameraDeliveringFramesOfTheTest, CameraName

# %% cameras


@pytest.fixture()
def camera_of_the_test() -> CameraDeliveringFramesOfTheTest:
    """
    :return: A camera without an unread frame, which :func:`statechart_executor`'s
        context holds under :attr:`.CameraName.CAMERA_OF_THE_TEST`.
    """
    return CameraDeliveringFramesOfTheTest()


@pytest.fixture()
def second_camera_of_the_test() -> CameraDeliveringFramesOfTheTest:
    """
    :return: A camera without an unread frame, which :func:`statechart_executor`'s
        context holds under :attr:`.CameraName.SECOND_CAMERA_OF_THE_TEST`.
    """
    return CameraDeliveringFramesOfTheTest()


# %% executor and perception frame context


@pytest.fixture()
def statechart_executor(
    camera_of_the_test: CameraDeliveringFramesOfTheTest,
    second_camera_of_the_test: CameraDeliveringFramesOfTheTest,
) -> StatechartExecutor:
    """
    :return: An executor ticking statecharts in a context on an empty world that holds
        a :class:`.PerceptionFrameContext` with :func:`camera_of_the_test` and
        :func:`second_camera_of_the_test` and no perception frame.
    """
    context = StatechartContext(world=World())
    context.add_extension(
        extension=PerceptionFrameContext(
            camera_interfaces={
                CameraName.CAMERA_OF_THE_TEST: camera_of_the_test,
                CameraName.SECOND_CAMERA_OF_THE_TEST: second_camera_of_the_test,
            }
        )
    )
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
