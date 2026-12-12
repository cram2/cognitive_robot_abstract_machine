"""
Mixins for the parts of an airplane, such as its wings, its rear wing, its landing gear,
its wheels and the under shell of its hull.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field

from typing_extensions import TYPE_CHECKING

from krrood.patterns.mixin import Mixin
from semantic_digital_twin.semantic_annotations.part_whole.relationship_marker import (
    IsPartWholeRelationship,
)
from semantic_digital_twin.semantic_annotations.part_whole.relationship import (
    HasParts,
)

if TYPE_CHECKING:
    from semantic_digital_twin.semantic_annotations.semantic_annotations import (
        CockpitWindow,
        LandingGear,
        MotorGrill,
        Propeller,
        RearWing,
        UnderBody,
        Wheel,
        Wing,
    )

# %% Parts of airplanes


@dataclass(eq=False, kw_only=True)
class HasWings(HasParts, Mixin):
    """
    A mixin class for semantic annotations that are lifted by wings.
    """

    wings: list[Wing] = field(
        default_factory=list,
        hash=False,
        metadata=IsPartWholeRelationship().as_dict(),
    )
    """
    The wings attached to the semantic annotation, at whichever height each of them sits.
    """


@dataclass(eq=False, kw_only=True)
class HasRearWings(HasParts, Mixin):
    """
    A mixin class for semantic annotations that are kept stable by rear wings.
    """

    rear_wings: list[RearWing] = field(
        default_factory=list,
        hash=False,
        metadata=IsPartWholeRelationship().as_dict(),
    )
    """
    The tail pieces attached to the semantic annotation.
    """


@dataclass(eq=False, kw_only=True)
class HasMotorGrills(HasParts, Mixin):
    """
    A mixin class for semantic annotations that have grills in front of their motor.
    """

    motor_grills: list[MotorGrill] = field(
        default_factory=list,
        hash=False,
        metadata=IsPartWholeRelationship().as_dict(),
    )
    """
    The motor grills attached to the semantic annotation.
    """


@dataclass(eq=False, kw_only=True)
class HasLandingGear(HasParts, Mixin):
    """
    A mixin class for semantic annotations that stand on a landing gear.
    """

    landing_gear: LandingGear | None = field(
        default=None,
        hash=False,
        metadata=IsPartWholeRelationship().as_dict(),
    )
    """
    The landing gear, once it is attached.
    """


@dataclass(eq=False, kw_only=True)
class HasUnderBody(HasParts, Mixin):
    """
    A mixin class for semantic annotations whose hull has an under shell.
    """

    under_body: UnderBody | None = field(
        default=None,
        hash=False,
        metadata=IsPartWholeRelationship().as_dict(),
    )
    """
    The under shell of the hull, once it is attached.
    """


@dataclass(eq=False, kw_only=True)
class HasCockpitWindows(HasParts, Mixin):
    """
    A mixin class for semantic annotations whose cockpits are covered by windows.
    """

    cockpit_windows: list[CockpitWindow] = field(
        default_factory=list,
        hash=False,
        metadata=IsPartWholeRelationship().as_dict(),
    )
    """
    The cockpit windows attached to the semantic annotation.
    """


@dataclass(eq=False, kw_only=True)
class HasWheels(HasParts, Mixin):
    """
    A mixin class for semantic annotations that roll on wheels.
    """

    wheels: list[Wheel] = field(
        default_factory=list,
        hash=False,
        metadata=IsPartWholeRelationship().as_dict(),
    )
    """
    The wheels attached to the semantic annotation, wherever each of them sits.
    """


@dataclass(eq=False, kw_only=True)
class HasPropellers(HasParts, Mixin):
    """
    A mixin class for semantic annotations that are driven by propellers.
    """

    propellers: list[Propeller] = field(
        default_factory=list,
        hash=False,
        metadata=IsPartWholeRelationship().as_dict(),
    )
    """
    The propellers attached to the semantic annotation.
    """
