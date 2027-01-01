"""Degrees of freedom of a world, their state variables and their limits."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from enum import IntEnum, StrEnum

from typing_extensions import Any, ClassVar, Generic, Self, TypeVar

import krrood.symbolic_math.symbolic_math as sm
from krrood.adapters.json_serializer import SubclassJSONSerializer
from semantic_digital_twin.adapters.world_entity_kwargs_tracker import (
    WorldEntityReference,
)
from semantic_digital_twin.world_description.world_entity import WorldEntityWithID
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.exceptions import (
    InvalidConnectionLimits,
    MimicDofLimitOverwriteError,
)
from semantic_digital_twin.world_description.derivatives import (
    Derivatives,
    DerivativeMap,
)


class DegreeOfFreedomVariableJSONKey(StrEnum):
    """
    The keys of the JSON a degree of freedom variable is serialized to.
    """

    DEGREE_OF_FREEDOM = "dof"
    """
    The reference to the degree of freedom the variable belongs to.
    """


@dataclass(eq=False, init=False, kw_only=True)
class DegreeOfFreedomVariable(sm.FloatVariable):
    """
    A variable standing for one derivative of a degree of freedom.

    It is serialized as a reference to its degree of freedom, so it is read back as the
    variable of the degree of freedom with that id in the reading world.
    """

    derivative: ClassVar[Derivatives]
    """
    The derivative of the degree of freedom this variable stands for.
    """

    dof: DegreeOfFreedom = field(kw_only=True)
    """
    Backreference.
    """

    def __init__(self, name: str, dof: DegreeOfFreedom):
        super().__init__(name)
        self.dof = dof

    def resolve(self) -> float:
        return self.dof._world.state[self.dof.id][self.derivative]

    def _value_to_json(self, **kwargs) -> dict[str, Any]:
        result = {}
        WorldEntityReference(
            subject=DegreeOfFreedomVariableJSONKey.DEGREE_OF_FREEDOM
        ).write(data=result, identified_object=self.dof)
        return result

    @classmethod
    def _from_json(cls, *, data: dict[str, Any], **kwargs) -> Self:
        dof = WorldEntityReference(
            subject=DegreeOfFreedomVariableJSONKey.DEGREE_OF_FREEDOM
        ).resolve(data=data, **kwargs)
        return dof.variables[cls.derivative]


@dataclass(eq=False, init=False, kw_only=True)
class PositionVariable(DegreeOfFreedomVariable):
    """
    Describes the position of a degree of freedom.
    """

    derivative = Derivatives.position


@dataclass(eq=False, init=False, kw_only=True)
class VelocityVariable(DegreeOfFreedomVariable):
    """
    Describes the velocity of a degree of freedom.
    """

    derivative = Derivatives.velocity


@dataclass(eq=False, init=False, kw_only=True)
class AccelerationVariable(DegreeOfFreedomVariable):
    """
    Describes the acceleration of a degree of freedom.
    """

    derivative = Derivatives.acceleration


@dataclass(eq=False, init=False, kw_only=True)
class JerkVariable(DegreeOfFreedomVariable):
    """
    Describes the jerk of a degree of freedom.
    """

    derivative = Derivatives.jerk


T = TypeVar("T")


class PositionLimitSide(IntEnum):
    """
    Which of the two position limits of a degree of freedom is meant, valued by the
    direction of motion that crosses it.
    """

    LOWER = -1
    """
    The lower position limit, crossed by moving in the negative direction.
    """

    UPPER = 1
    """
    The upper position limit, crossed by moving in the positive direction.
    """


@dataclass(kw_only=True)
class DegreeOfFreedomLimits(Generic[T]):
    """
    A class representing the limits of a degree of freedom.
    """

    lower: DerivativeMap[T] = field(default=None)
    """
    Lower limits of the degree of freedom.
    """

    upper: DerivativeMap[T] = field(default=None)
    """
    Upper limits of the degree of freedom.
    """

    def __post_init__(self):
        self.lower = self.lower or DerivativeMap()
        self.upper = self.upper or DerivativeMap()

    @classmethod
    def from_position_range_and_speed(
        cls,
        *,
        lower_position: T | None = None,
        upper_position: T | None = None,
        maximum_speed: T | None = None,
    ) -> Self:
        """
        Create limits that keep the position between the two bounds and the velocity within
        the maximum speed in either direction.

        :param lower_position: The lowest position allowed, or ``None`` for no lower
            bound.
        :param upper_position: The highest position allowed, or ``None`` for no upper
            bound.
        :param maximum_speed: The largest absolute velocity allowed, which bounds the
            velocity in both directions, or ``None`` for no velocity bound.
        :return: The limits with every other derivative left unbounded.
        """
        return cls(
            lower=DerivativeMap(
                position=lower_position,
                velocity=None if maximum_speed is None else -maximum_speed,
            ),
            upper=DerivativeMap(position=upper_position, velocity=maximum_speed),
        )

    def reached_position_limits(
        self, *, position: float, range_fraction: float
    ) -> list[PositionLimitSide]:
        """
        :param position: A position of the degree of freedom these limits bound.
        :param range_fraction: How close to a position limit ``position`` counts as at
            that limit, as a fraction of the range between the two position limits.
        :return: Every position limit ``position`` lies at, none if one is missing.
        """
        lower = self.lower.position
        upper = self.upper.position
        if lower is None or upper is None:
            return []
        tolerance = range_fraction * (upper - lower)
        return [
            side
            for side, reached in (
                (PositionLimitSide.LOWER, position <= lower + tolerance),
                (PositionLimitSide.UPPER, position >= upper - tolerance),
            )
            if reached
        ]

    def closest_position_within(self, *, position: float) -> float:
        """
        :param position: A position, which may lie beyond the position limits.
        :return: The position closest to it that the limits allow.
        """
        if self.lower.position is not None:
            position = max(position, self.lower.position)
        if self.upper.position is not None:
            position = min(position, self.upper.position)
        return position

    def __deepcopy__(self, memo):
        return DegreeOfFreedomLimits(
            lower=deepcopy(self.lower), upper=deepcopy(self.upper)
        )


@dataclass(eq=False, kw_only=True)
class DegreeOfFreedom(WorldEntityWithID, SubclassJSONSerializer):
    """
    A class representing a degree of freedom in a world model with associated
    derivatives and limits.

    This class manages a variable that can freely change within specified limits,
    tracking its position, velocity, acceleration, and jerk. It maintains symbolic
    representations for each derivative order and provides methods to get and set limits
    for these derivatives.
    """

    limits: DegreeOfFreedomLimits[float] = field(default=None)
    """
    Lower and upper bounds for each derivative.
    """

    variables: DerivativeMap[sm.FloatVariable] = field(
        default_factory=DerivativeMap, init=False
    )
    """
    Symbolic representations for each derivative.
    """

    has_hardware_interface: bool = False
    """
    Whether this DOF is linked to a controller and can therefore respond to control
    commands.

    E.g. the caster wheels of a PR2 have dofs, but they are not directly controlled.
    Instead a the omni drive connection is directly controlled and a low level
    controller translates these commands to commands for the caster wheels. A door
    hinge also has a dof that cannot be controlled.

    .. warning:: In a world, change it only through
        :meth:`World.set_dofs_has_hardware_interface`: a direct assignment is not
        recorded, published or rolled back, and a block holding only it changes nothing.
    """

    def __post_init__(self):
        """
        Gives the degree of freedom default limits when it has none.

        :raises InvalidConnectionLimits: If the lower position limit lies above the upper one.
        """
        self.limits = self.limits or DegreeOfFreedomLimits()
        lower = self.limits.lower.position
        upper = self.limits.upper.position
        if lower is not None and upper is not None and lower > upper:
            raise InvalidConnectionLimits(name=self.name, limits=self.limits)

    def create_variables(self):
        """
        Creates a variable for each derivative, that refer to the corresponding values
        of this dof.
        """
        assert self._world is not None
        self.variables.position = PositionVariable(
            name=str(PrefixedName(name="position", prefix=str(self.name))), dof=self
        )
        self.variables.velocity = VelocityVariable(
            name=str(PrefixedName(name="velocity", prefix=str(self.name))), dof=self
        )
        self.variables.acceleration = AccelerationVariable(
            name=str(PrefixedName(name="acceleration", prefix=str(self.name))), dof=self
        )
        self.variables.jerk = JerkVariable(
            name=str(PrefixedName(name="jerk", prefix=str(self.name))), dof=self
        )

    def has_position_limits(self) -> bool:
        try:
            lower_limit = self.limits.lower.position
            upper_limit = self.limits.upper.position
            return lower_limit is not None or upper_limit is not None
        except KeyError:
            return False

    def __deepcopy__(self, memo):
        result = DegreeOfFreedom(
            limits=DegreeOfFreedomLimits(
                lower=deepcopy(self.limits.lower), upper=deepcopy(self.limits.upper)
            ),
            name=deepcopy(self.name),
            has_hardware_interface=self.has_hardware_interface,
            id=self.id,
        )
        result._world = self._world
        # there can't be two symbols with the same name anyway
        result.variables = self.variables
        return result

    def _overwrite_dof_limits(
        self,
        *,
        new_lower_limits: DerivativeMap[float],
        new_upper_limits: DerivativeMap[float],
    ):
        """
        Overwrites the degree-of-freedom (DOF) limits for a range of derivatives.

        This updates lower and upper limits based on the given new limits. For each
        derivative, if the new limit is provided and it is more restrictive than the
        original limit, the limit will be updated accordingly.

        :param new_lower_limits: A mapping of new lower limits for the specified
            derivatives. If a new lower limit is None, no change is applied for that
            derivative.
        :param new_upper_limits: A mapping of new upper limits for the specified
            derivatives. If a new upper limit is None, no change is applied for that
            derivative.
        """
        if not isinstance(self.variables.position, sm.FloatVariable):
            raise MimicDofLimitOverwriteError(dof_name=self.name)
        for derivative in Derivatives.range(
            start=Derivatives.position, stop=Derivatives.jerk
        ):
            if new_lower_limits[derivative] is not None:
                if self.limits.lower[derivative] is None:
                    self.limits.lower[derivative] = new_lower_limits[derivative]
                else:
                    self.limits.lower[derivative] = max(
                        new_lower_limits[derivative],
                        self.limits.lower[derivative],
                    )
            if new_upper_limits[derivative] is not None:
                if self.limits.upper[derivative] is None:
                    self.limits.upper[derivative] = new_upper_limits[derivative]
                else:
                    self.limits.upper[derivative] = min(
                        new_upper_limits[derivative],
                        self.limits.upper[derivative],
                    )
