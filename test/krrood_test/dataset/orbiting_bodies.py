"""
Moons and the planets they orbit, with a relation a class diagram infers from the
association of a moon with its planet.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.class_diagrams.class_diagram import (
    ClassDiagram,
    ClassRelation,
    InfersRelations,
)

# %% the orbiting bodies


@dataclass(kw_only=True, eq=False)
class Planet:
    """
    A body that moons orbit.
    """


@dataclass(kw_only=True, eq=False)
class Moon:
    """
    A body that orbits a planet.
    """

    planet: Planet
    """
    The planet the moon orbits.
    """


# %% the inferred relation


@dataclass(kw_only=True)
class IsOrbitedBy(ClassRelation, InfersRelations):
    """
    The relation from the class of a planet to the class of the moons that orbit it, the
    inverse of the association of a moon with its planet.
    """

    @classmethod
    def add_inferred_relations(cls, *, class_diagram: ClassDiagram) -> None:
        for association in class_diagram.associations:
            if association.source.clazz is Moon:
                class_diagram.add_relation(
                    relation=cls(source=association.target, target=association.source)
                )
