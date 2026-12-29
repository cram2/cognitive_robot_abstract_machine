"""
Grippers whose feature definition adds what a model should learn of them besides their
own fields and leaves out what it should not learn.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import Self

from krrood.entity_query_language.core.mapped_variable import Attribute
from krrood.parametrization.feature_extraction.feature_definition import (
    FeatureDefinition,
)

# %% what is described


@dataclass(kw_only=True, eq=False)
class SerialNumberedGripper:
    """
    A gripper mounted at some height, identified by a serial number.
    """

    mount_height: float
    """
    How high the gripper is mounted, in meters.
    """

    serial_number: int
    """
    The number the manufacturer identifies the gripper by.
    """


@dataclass(kw_only=True, eq=False)
class SerialNumberedGraspStep:
    """
    A step of a plan that grasps with a gripper.
    """

    gripper: SerialNumberedGripper
    """
    The gripper the step grasps with.
    """


# %% the feature definition


@dataclass(kw_only=True, eq=False)
class SerialNumberedGripperFeatures(FeatureDefinition[SerialNumberedGripper]):
    """
    Whether a gripper is mounted high, learned instead of its serial number.
    """

    is_mounted_high: bool
    """
    Whether the gripper is mounted higher than a meter.
    """

    @classmethod
    def from_instance(cls, *, instance: SerialNumberedGripper) -> Self:
        return cls(
            associated_object=instance, is_mounted_high=instance.mount_height > 1
        )

    @classmethod
    def excluded_features(cls) -> list[Attribute]:
        return [cls.symbolic_object.serial_number]


# %% a definition that excludes what is not a field


@dataclass(kw_only=True, eq=False)
class LabelledTool:
    """
    A tool with a label.
    """

    label: str
    """
    The text printed on the tool.
    """


@dataclass(kw_only=True, eq=False)
class LabelledToolFeatures(FeatureDefinition[LabelledTool]):
    """
    A definition that excludes an attribute the tool does not have.
    """

    @classmethod
    def excluded_features(cls) -> list[Attribute]:
        return [cls.symbolic_object.colour]
