"""
The grippers of the current world a drawn grasp chooses among.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .plan_steps import Gripper

# %% grippers of the current world


@dataclass(kw_only=True)
class GripperRack:
    """
    The grippers of the current world: one mounted low and one mounted high.
    """

    low_gripper: Gripper = field(
        default_factory=lambda: Gripper(mount_height=0.5, serial_number=1)
    )
    """
    The gripper mounted below every gripper of the training plans.
    """

    high_gripper: Gripper = field(
        default_factory=lambda: Gripper(mount_height=1.5, serial_number=2)
    )
    """
    The gripper mounted as high as the grippers of the training plans.
    """

    @property
    def grippers(self) -> list[Gripper]:
        """
        Every gripper of the rack.
        """
        return [self.low_gripper, self.high_gripper]


@dataclass(kw_only=True)
class TwinGripperRack:
    """
    Two grippers of the current world mounted at the same height, which their features
    cannot tell apart.
    """

    first_gripper: Gripper = field(
        default_factory=lambda: Gripper(mount_height=1.5, serial_number=1)
    )
    """
    One of the grippers.
    """

    second_gripper: Gripper = field(
        default_factory=lambda: Gripper(mount_height=1.5, serial_number=2)
    )
    """
    The other gripper.
    """

    @property
    def grippers(self) -> list[Gripper]:
        """
        Every gripper of the rack.
        """
        return [self.first_gripper, self.second_gripper]
