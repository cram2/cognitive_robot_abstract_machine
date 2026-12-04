"""
Pairs of normals a tool motion keeps aligned.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood_spatial_math.spatial_types import Vector3Dimensional


@dataclass(kw_only=True)
class AlignmentPair:
    """
    A pair of normals that should be aligned during a tool motion: the normal of the
    tool tip and the normal of the target it acts on.
    """

    tip_normal: Vector3Dimensional
    """
    The normal of the tool tip, expressed in the tool's frame.
    """

    reference_normal: Vector3Dimensional
    """
    The normal of the target, expressed in the target's frame.
    """
