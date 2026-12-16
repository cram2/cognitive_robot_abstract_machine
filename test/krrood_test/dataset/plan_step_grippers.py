"""
What a model learns of the grippers plan steps grasp with, and the grippers of the
current world a drawn grasp chooses among.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from typing_extensions import Any

from krrood.parametrization.entity_candidates import EntityCandidates
from krrood.parametrization.feature_extraction.entity_features import (
    EntityFeature,
    EntityFeatures,
)
from krrood.patterns.classproperty import classproperty

from .plan_steps import Gripper

# %% grippers as entities


@dataclass(kw_only=True)
class GripperFeatures(EntityFeatures[Gripper]):
    """
    A gripper is told apart by how high it is mounted.
    """

    @classproperty
    def features(cls) -> tuple[EntityFeature, ...]:
        return (EntityFeature(attribute_names=("mount_height",), value_type=float),)


@dataclass(kw_only=True)
class GripperRack(EntityCandidates):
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

    def candidates_of(self, *, entity_class: type) -> list[Any]:
        return [self.low_gripper, self.high_gripper]


@dataclass(kw_only=True)
class TwinGripperRack(EntityCandidates):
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

    def candidates_of(self, *, entity_class: type) -> list[Any]:
        return [self.first_gripper, self.second_gripper]
