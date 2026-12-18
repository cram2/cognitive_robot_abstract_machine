"""
Grippers extended by a derived association and by a role, whose fields a query reads off
a gripper as if the gripper declared them.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import Self

from krrood.patterns.dataclass_association_with_delegation import DerivedAssociation
from krrood.patterns.role import Role

# %% what is extended


@dataclass(kw_only=True, eq=False)
class Gripper:
    """
    A gripper mounted at some height.
    """

    mount_height: float
    """
    How high the gripper is mounted, in meters.
    """


@dataclass(kw_only=True, eq=False)
class SuctionGripper(Gripper):
    """
    A gripper that holds objects by suction, which has no extension of its own.
    """


@dataclass(kw_only=True, eq=False)
class GraspStep:
    """
    A step of a plan that grasps with a gripper.
    """

    gripper: Gripper
    """
    The gripper the step grasps with.
    """


# %% a derived association


@dataclass(kw_only=True, eq=False)
class GripperFeatures(DerivedAssociation[Gripper]):
    """
    What tells grippers apart besides their own fields.
    """

    described_gripper: Gripper
    """
    The gripper the features describe.
    """

    is_mounted_high: bool
    """
    Whether the gripper is mounted higher than a meter.
    """

    @classmethod
    def associated_object_field_name(cls) -> str:
        return "described_gripper"

    @classmethod
    def from_instance(cls, *, instance: Gripper) -> Self:
        return cls(
            described_gripper=instance, is_mounted_high=instance.mount_height > 1
        )


# %% a role


@dataclass(kw_only=True, eq=False)
class RackSlotOccupant(Role[Gripper]):
    """
    A gripper kept in a slot of a rack.
    """

    slot_number: int
    """
    The number of the slot the gripper is kept in.
    """


# %% two unrelated extensions declaring one field


@dataclass(kw_only=True, eq=False)
class Tray:
    """
    A tray whose load two unrelated extensions declare.
    """

    weight: float
    """
    The weight of the tray, in kilograms.
    """


@dataclass(kw_only=True, eq=False)
class TrayFeatures(DerivedAssociation[Tray]):
    """
    The load of a tray, derived from its weight.
    """

    described_tray: Tray
    """
    The tray the features describe.
    """

    load: float
    """
    The weight the tray carries.
    """

    @classmethod
    def associated_object_field_name(cls) -> str:
        return "described_tray"

    @classmethod
    def from_instance(cls, *, instance: Tray) -> Self:
        return cls(described_tray=instance, load=instance.weight)


@dataclass(kw_only=True, eq=False)
class LoadedTray(Role[Tray]):
    """
    A tray carrying a load.
    """

    load: float
    """
    The weight the tray carries.
    """
