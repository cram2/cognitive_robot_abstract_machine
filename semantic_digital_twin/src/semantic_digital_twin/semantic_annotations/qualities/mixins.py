"""
Mixins for each kind of quality an annotation can have, such as the ripeness of a fruit
or the mass density of its flesh.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field

from krrood.patterns.mixin import Mixin
from typing_extensions import TYPE_CHECKING
from semantic_digital_twin.semantic_annotations.qualities.relationship_marker import (
    IsQualityRelationship,
)
from semantic_digital_twin.semantic_annotations.qualities.quality import (
    MassDensity,
    MaterialElasticity,
    Ripeness,
    PhysicalThickness,
)
from semantic_digital_twin.semantic_annotations.qualities.relationship import (
    HasQualities,
)
from semantic_digital_twin.world_description.inertial_properties import Inertial

if TYPE_CHECKING:
    from semantic_digital_twin.world_description.shape_collection import (
        ShapeCollection,
    )

# %% Qualities of food


@dataclass(eq=False, kw_only=True)
class HasRipeness(HasQualities, Mixin):
    """
    A mixin class for semantic annotations that ripen.
    """

    ripeness: Ripeness | None = field(
        default=None,
        hash=False,
        metadata=IsQualityRelationship().as_dict(),
    )
    """
    How far the semantic annotation has ripened, or ``None`` when that is unknown.
    """


# %% Material qualities


@dataclass(eq=False, kw_only=True)
class HasMassDensity(HasQualities, Mixin):
    """
    A mixin class for semantic annotations made of a material with a mass density.
    """

    mass_density: MassDensity | None = field(
        default=None,
        hash=False,
        metadata=IsQualityRelationship().as_dict(),
    )
    """
    The mass density of the semantic annotation's material, or ``None`` when that is unknown.
    """

    def inertial_when_filling(self, *, shapes: ShapeCollection) -> Inertial | None:
        """
        :param shapes: Shapes in the frame of a body.
        :return: The inertial of the shapes filled with this annotation's material at the
            middle of its :attr:`mass_density`; ``None`` if that is unknown.
        """
        if self.mass_density is None:
            return None
        return Inertial.from_uniform_density(
            density=self.mass_density.value.center(), shapes=shapes
        )

    def mass_when_filling(self, *, shapes: ShapeCollection) -> float | None:
        """
        :param shapes: Shapes in the frame of a body.
        :return: The mass of the shapes filled with this annotation's material at the
            middle of its :attr:`mass_density`, from their volume alone; ``None`` if
            that is unknown.
        """
        if self.mass_density is None:
            return None
        return self.mass_density.value.center() * sum(shape.volume for shape in shapes)


@dataclass(eq=False, kw_only=True)
class HasMaterialElasticity(HasMassDensity, Mixin):
    """
    A mixin class for semantic annotations made of an elastic material, which, being
    matter, also has a mass density.
    """

    material_elasticity: MaterialElasticity | None = field(
        default=None,
        hash=False,
        metadata=IsQualityRelationship().as_dict(),
    )
    """
    The elasticity of the semantic annotation's material, or ``None`` when that is
    unknown.
    """


# %% Qualities of outer coverings


@dataclass(eq=False, kw_only=True)
class HasPhysicalThickness(HasQualities, Mixin):
    """
    A mixin class for semantic annotations that are the outer covering of an object,
    such as the peel of a fruit or the shell of an egg.
    """

    physical_thickness: PhysicalThickness | None = field(
        default=None,
        hash=False,
        metadata=IsQualityRelationship().as_dict(),
    )
    """
    How thick the semantic annotation is, or ``None`` when that is unknown.
    """
