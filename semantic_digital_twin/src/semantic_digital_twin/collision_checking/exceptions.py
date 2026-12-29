"""
Exceptions raised only within collision checking.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.exceptions import DataclassException


# %% fitting spheres
@dataclass(kw_only=True)
class InvalidSphereFitGoal(DataclassException):
    """
    The distances of a fit cannot be compared with those of its goal.
    """

    uncovered_depth: float
    """
    How far the surface of the body may reach out of the spheres, in meters.
    """

    protrusion: float
    """
    How far the spheres may reach out of the body, in meters.
    """

    def error_message(self) -> str:
        return (
            f"Cannot compare fits with a goal of {self.uncovered_depth} m uncovered and "
            f"{self.protrusion} m sticking out."
        )

    def suggest_correction(self) -> str:
        return "Use distances above zero."
