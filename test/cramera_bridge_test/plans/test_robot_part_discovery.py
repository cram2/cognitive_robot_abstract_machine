"""
Discovering a robot's parts with the krrood the CRAM workspace ships.
"""

from __future__ import annotations

from cramera_bridge.plans.arms import Arms
from cramera_bridge.plans.workspace import RobotAnnotation
from cramera_bridge.names import ENUM_NAMES
from semantic_digital_twin.robots.pr2 import PR2

# %% arm choices


def test_the_arm_choices_of_a_two_armed_robot_are_read_from_its_parts():
    assert RobotAnnotation(PR2).arms() == [
        ENUM_NAMES.member_identifier(Arms, arm) for arm in Arms
    ]
