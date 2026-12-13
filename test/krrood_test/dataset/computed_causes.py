"""
Mimics of an action whose outcome depends on values its target computes rather than
stores: a carton lifted at some speed, whose mass follows from its size and density.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from krrood.class_diagrams.class_diagram import ClassDiagram
from krrood.entity_query_language.factories import variable
from krrood.parametrization.causal_relation import CausalRelation
from krrood.patterns.classproperty import classproperty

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
class CartonWithWall(Carton):
    """
    A carton whose wall adds to the mass of what fills it.
    """

    wall_mass: float
    """
    The mass of the carton's wall, in kg.
    """

    @property
    def mass(self) -> float:
        """
        :return: The mass of what fills the carton plus the mass of its wall.
        """
        return super().mass + self.wall_mass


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


@dataclass(kw_only=True)
class CartonLiftWithKnownCauses(CartonLift):
    """
    Lifting a carton, declaring with an entity query what decides whether it stays held.
    """

    @classproperty
    def causal_relations(cls) -> list[CausalRelation]:
        """
        :return: That the mass of the lifted carton decides whether it stays held.
        """
        return [
            CausalRelation.between(
                class_diagram=ClassDiagram(classes=[cls, Carton]),
                cause=variable(cls, []).carton.mass,
                effect=CartonLiftOutcome.CARTON_STAYED_HELD,
            )
        ]
