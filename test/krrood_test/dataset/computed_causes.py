"""
Mimics of an action whose outcome depends on values its target computes rather than
stores: a carton lifted at some speed, whose mass follows from its size and density.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

# %% a carton and its lift


@dataclass(kw_only=True)
class Carton:
    """
    A carton whose mass is computed from its size and density.
    """

    volume: float
    """
    The space the carton fills, in m³.
    """

    density: float
    """
    The mass density of what fills it, in kg/m³.
    """

    @property
    def mass(self) -> float:
        """
        :return: The carton's mass, its volume times its density.
        """
        return self.volume * self.density


@dataclass(kw_only=True)
class CartonLift:
    """
    Lifting a carton at a speed.
    """

    carton: Carton
    """
    The carton lifted.
    """

    speed: float
    """
    How fast it is lifted, in m/s.
    """


class CartonLiftOutcome(StrEnum):
    """
    The outcomes of lifting a carton.
    """

    CARTON_STAYED_HELD = "carton_stayed_held"
    """
    The carton was still held once the lift ended.
    """
