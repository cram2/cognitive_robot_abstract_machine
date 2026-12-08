"""
Driving the PR2 between its stands at the bench, in simulation with collision avoidance.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from cramera_bridge.laboratory.mobility import DriveAction
from cramera_bridge.laboratory.transfer import VesselTransferDemo
from cramera_bridge.performing import PlanPerformance
from krrood_spatial_math.spatial_types import Pose3Dimensional

STAND = (-0.22, -0.72, math.pi / 2)
"""
A stand at the bench's front edge, in front of the centrifuge.
"""


@pytest.fixture(scope="module")
def driven(laboratory_bundle):
    """
    :return: The context after the PR2 drove from its start to :data:`STAND`, and the
        temporary collision rules in force before.
    """
    demo = VesselTransferDemo.at_the_bench(laboratory_bundle)
    context = demo.build_context(demo.build_world())
    x, y, heading = STAND
    target = Pose3Dimensional.from_xyz_rpy(
        x=x, y=y, yaw=heading, reference_frame=context.world.root
    )
    before = list(context.world.collision_manager.temporary_rules)
    PlanPerformance(collision_avoidance=True).perform(
        DriveAction(target=target), context
    )
    return context, target, before


def test_the_base_reaches_its_stand_at_the_bench_edge(driven):
    context, target, _ = driven
    np.testing.assert_allclose(
        context.robot.root.global_pose.to_np(), target.to_np(), atol=0.003
    )


def test_the_base_may_touch_the_furniture_only_while_it_drives(driven):
    context, _, before = driven
    assert context.world.collision_manager.temporary_rules == before
