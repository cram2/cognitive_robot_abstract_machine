"""
Fixtures of the tests of RoboKudo's statechart nodes: a camera whose frames the test
delivers, and an executor running perception nodes with the perception frame context its
context holds.
"""

from __future__ import annotations

# %% Imports

import pytest
from cramph.context import StatechartContext
from cramph.executor import StatechartExecutor
from semantic_digital_twin.world import World

from robokudo.cas import CAS
from robokudo.statechart.perception_frame_context import PerceptionFrameContext

from ._camera_mimics import CameraDeliveringFramesOfTheTest, CameraName

# %% camera


@pytest.fixture()
def camera_of_the_test() -> CameraDeliveringFramesOfTheTest:
    """
    :return: A camera without an unread frame, which :func:`statechart_executor`'s
        context holds under :attr:`.CameraName.CAMERA_OF_THE_TEST`.
    """
    return CameraDeliveringFramesOfTheTest()


# %% executor and perception frame context


@pytest.fixture()
def statechart_executor(
    camera_of_the_test: CameraDeliveringFramesOfTheTest,
) -> StatechartExecutor:
    """
    :return: An executor ticking statecharts in a context on an empty world that holds
        a :class:`.PerceptionFrameContext` with :func:`camera_of_the_test` and a
        perception frame captured before any statechart runs.
    """
    perception_frame_context = PerceptionFrameContext(
        camera_interfaces={CameraName.CAMERA_OF_THE_TEST: camera_of_the_test}
    )
    perception_frame_context.replace_perception_frame(cas=CAS())
    context = StatechartContext(world=World())
    context.add_extension(extension=perception_frame_context)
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
