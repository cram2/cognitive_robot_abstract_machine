"""
Why SRDF files do not check a pair of links for collisions.
"""

from __future__ import annotations

from enum import StrEnum

from typing_extensions import Self


class DisableCollisionReason(StrEnum):
    """
    Why a pair of links is not checked for collisions, by its name in SRDF files.
    """

    Unknown = "Unknown"
    """
    No reason is given, or none of the others.
    """

    Never = "Never"
    """
    The links are never in contact.
    """

    Adjacent = "Adjacent"
    """
    The links are parent and child, or only connected by joints that cannot move.
    """

    Default = "Default"
    """
    The links are in contact in the default state of the robot.
    """

    AlmostAlways = "AlmostAlways"
    """
    The links are almost always in contact.
    """

    @classmethod
    def _missing_(cls, value: object) -> Self:
        """
        :param value: A value that belongs to no member, such as a missing reason.
        :return: The member that stands for all such values.
        """
        return cls.Unknown
