"""
Per-degree-of-freedom decision-variable limits, weights, and the MPC-based velocity
profiles that keep each degree of freedom within its position limits across the
prediction horizon.
"""

from __future__ import annotations

import enum
from copy import copy
from dataclasses import dataclass, field
from datetime import timedelta
from uuid import UUID

import numpy as np

import krrood.symbolic_math.symbolic_math as sm
from giskardpy.qp.exceptions import (
    DegreeOfFreedomBrakingExceedsHorizonError,
    MismatchedLimitLengthsError,
)
from giskardpy.qp.jerk_limited_braking import JerkLimitedBraking
from giskardpy.qp.qp_controller_config import QPControllerConfig
from giskardpy.qp.pos_in_vel_limits import BrakingProfile, SlowdownProfile
from krrood.symbolic_math.symbolic_math import Scalar, FloatVariable
from semantic_digital_twin.world_description.derivatives import (
    Derivatives,
    DerivativeMap,
)
from semantic_digital_twin.world_description.degree_of_freedom import DegreeOfFreedom
from semantic_digital_twin.world_description.degree_of_freedom import (
    DegreeOfFreedomLimits,
)


@dataclass(kw_only=True)
class VelocityBoundProfiles:
    """
    Per-step velocity bounds of a degree of freedom across the prediction horizon,
    together with the goal velocity profile and the flag marking when the first step is
    already at rest against a position limit.
    """

    lower_bound: sm.Vector
    """
    Lower velocity bound at each step of the prediction horizon.
    """

    upper_bound: sm.Vector
    """
    Upper velocity bound at each step of the prediction horizon.
    """

    goal_profile: sm.Vector
    """
    Goal velocity profile derived from the lower and upper bounds.
    """

    skip_first: sm.Scalar
    """
    Flag marking that the first step is already at rest against a position limit.
    """

    first_step_out_of_reach: sm.Scalar
    """
    Flag marking that the degree of freedom is past a position limit and cannot meet the
    first step's bound under the jerk limit.
    """

    @classmethod
    def unconstrained(
        cls, *, velocity_limit: float, prediction_horizon: int
    ) -> VelocityBoundProfiles:
        """
        Creates flat bounds at the velocity limit for a degree of freedom without
        position limits.

        :param velocity_limit: Velocity limit applied at every horizon step.
        :param prediction_horizon: Number of steps in the prediction horizon.
        :return: Bounds at plus and minus the velocity limit, with a goal profile at
            rest.
        """
        upper_bound = sm.Vector.ones(size=prediction_horizon) * velocity_limit
        return cls(
            lower_bound=-upper_bound,
            upper_bound=upper_bound,
            goal_profile=sm.Vector.zeros(size=prediction_horizon),
            skip_first=sm.Scalar.const_false(),
            first_step_out_of_reach=sm.Scalar.const_false(),
        )

    def is_violated_by(
        self, *, velocity_profile: sm.Vector, epsilon: float
    ) -> sm.Scalar:
        """
        Returns whether a velocity profile leaves these bounds or fails to come to rest
        by the end of the horizon, or whether the first step is out of reach past a
        position limit, however small the shortfall.

        :param velocity_profile: Velocity at each step of the prediction horizon.
        :param epsilon: Tolerance below which a violation is ignored.
        :return: Symbolic flag that is true when the velocity profile violates the
            bounds.
        """
        leaves_bounds = sm.logic_or(
            sm.logic_any(velocity_profile < self.lower_bound - epsilon),
            sm.logic_any(velocity_profile > self.upper_bound + epsilon),
        )
        return sm.logic_or(
            leaves_bounds,
            sm.abs(velocity_profile[-1]) >= epsilon,
            self.first_step_out_of_reach,
        )


class BoundDirection(enum.Enum):
    """
    Selects whether a velocity bound brakes the degree of freedom against its lower or
    upper position limit.
    """

    LOWER = -1
    """
    Bound that brakes against the lower position limit.
    """

    UPPER = 1
    """
    Bound that brakes against the upper position limit.
    """

    @property
    def sign(self) -> int:
        """
        Returns the sign that mirrors the upper-bound computation onto the lower bound.
        """
        return self.value


@dataclass(kw_only=True)
class DirectLimits:
    """
    Represents weights and limits of decision variables in a QP.

    All fields must have the same length.
    """

    lower_bounds: sm.Vector
    """
    Lower box limit of each decision variable.
    """

    upper_bounds: sm.Vector
    """
    Upper box limit of each decision variable.
    """

    quadratic_weights: sm.Vector
    """
    Quadratic objective weight of each decision variable.
    """

    linear_weights: sm.Vector
    """
    Linear objective weight of each decision variable.
    """

    names: list[str]
    """
    Human readable name of each decision variable, used for debugging.
    """

    def __post_init__(self):
        """
        Ensures all bound, weight, and name fields describe the same number of decision
        variables.
        """
        lengths = {
            "lower_bounds": self.lower_bounds.shape[0],
            "upper_bounds": self.upper_bounds.shape[0],
            "quadratic_weights": self.quadratic_weights.shape[0],
            "linear_weights": self.linear_weights.shape[0],
            "names": len(self.names),
        }
        if len(set(lengths.values())) > 1:
            raise MismatchedLimitLengthsError(field_lengths=lengths)

    @classmethod
    def empty(cls) -> DirectLimits:
        """
        Creates a DirectLimits without any decision variables.
        """
        return cls(
            lower_bounds=sm.Vector([]),
            upper_bounds=sm.Vector([]),
            quadratic_weights=sm.Vector([]),
            linear_weights=sm.Vector([]),
            names=[],
        )


@dataclass(kw_only=True)
class DegreeOfFreedomLimitProfiler:
    """
    Computes the per-degree-of-freedom velocity, acceleration, and jerk bounds across
    the prediction horizon, including the MPC-based position-aware slowdown profiles.
    """

    qp_controller_config: QPControllerConfig
    """
    Controller configuration providing horizon length, time step, and solver.
    """

    returning_jerk_fraction: float = 0.5
    """
    Share of the jerk limit that a degree of freedom past a position limit is asked to
    use on its first step back; the remaining share leaves the QP room on that step.
    """

    @property
    def time_step(self) -> timedelta:
        """
        Duration of a single step of the prediction horizon.
        """
        return self.qp_controller_config.control_time_step

    @property
    def prediction_horizon(self) -> int:
        """
        Number of steps in the prediction horizon.
        """
        return self.qp_controller_config.prediction_horizon

    @property
    def number_of_jerk_relaxed_steps(self) -> int:
        """
        Number of initial horizon steps whose jerk limit may be relaxed to keep the
        position goal reachable.

        One step is needed to bring each derivative from velocity up to
        :attr:`QPControllerConfig.max_derivative` to zero: three when it is jerk, two
        when it is acceleration.
        """
        return self.qp_controller_config.max_derivative - Derivatives.position

    def _compute_position_constrained_velocity_bounds(
        self,
        *,
        degree_of_freedom_symbols: DerivativeMap[FloatVariable],
        limits: DegreeOfFreedomLimits[float],
    ) -> VelocityBoundProfiles:
        """
        Computes per-step velocity bounds that keep the degree of freedom within its
        position limits, slowing it down early enough to stop before a limit is reached.

        :param degree_of_freedom_symbols: Symbolic current state of the degree of
            freedom.
        :param limits: Resolved limits of the degree of freedom.
        :return: Velocity bounds across the prediction horizon.
        """
        time_step = self.time_step
        lower_limits, upper_limits = limits.lower, limits.upper
        velocity_limit = upper_limits.velocity
        if lower_limits.position is None:
            return VelocityBoundProfiles.unconstrained(
                velocity_limit=velocity_limit,
                prediction_horizon=self.prediction_horizon,
            )

        jerk_limit = upper_limits.jerk
        position_range = upper_limits.position - lower_limits.position
        velocity_limit = (
            min(velocity_limit * time_step.total_seconds(), position_range / 2)
            / time_step.total_seconds()
        )
        braking_profile = BrakingProfile.fastest(
            braking=JerkLimitedBraking(
                velocity_limit=velocity_limit,
                jerk_limit=jerk_limit,
                time_step=time_step,
            ),
            prediction_horizon=self.prediction_horizon,
        )
        coasting_velocity = (
            degree_of_freedom_symbols.velocity
            + degree_of_freedom_symbols.acceleration * time_step.total_seconds()
        )
        velocity_lower_bound = self._directional_velocity_bound(
            braking_profile=braking_profile,
            position_error=lower_limits.position - degree_of_freedom_symbols.position,
            coasting_velocity=coasting_velocity,
            jerk_limit=jerk_limit,
            velocity_limit=velocity_limit,
            direction=BoundDirection.LOWER,
        )
        velocity_upper_bound = self._directional_velocity_bound(
            braking_profile=braking_profile,
            position_error=upper_limits.position - degree_of_freedom_symbols.position,
            coasting_velocity=coasting_velocity,
            jerk_limit=jerk_limit,
            velocity_limit=velocity_limit,
            direction=BoundDirection.UPPER,
        )
        goal_profile = sm.max(velocity_lower_bound, 0) + sm.min(velocity_upper_bound, 0)
        skip_first = sm.logic_or(
            velocity_lower_bound[0] >= 0, velocity_upper_bound[0] <= 0
        )
        one_step_change = jerk_limit * time_step.total_seconds() ** 2
        first_step_out_of_reach = sm.logic_or(
            sm.logic_and(
                degree_of_freedom_symbols.position < lower_limits.position,
                coasting_velocity + one_step_change < velocity_lower_bound[0],
            ),
            sm.logic_and(
                degree_of_freedom_symbols.position > upper_limits.position,
                coasting_velocity - one_step_change > velocity_upper_bound[0],
            ),
        )
        return VelocityBoundProfiles(
            lower_bound=velocity_lower_bound,
            upper_bound=velocity_upper_bound,
            goal_profile=goal_profile,
            skip_first=skip_first,
            first_step_out_of_reach=first_step_out_of_reach,
        )

    def _directional_velocity_bound(
        self,
        *,
        braking_profile: BrakingProfile,
        position_error: sm.Scalar,
        coasting_velocity: sm.Scalar,
        jerk_limit: float,
        velocity_limit: float,
        direction: BoundDirection,
    ) -> sm.Vector:
        """
        Computes the velocity bound that brakes the degree of freedom against one
        position limit, shifting the nominal braking profile by the remaining distance
        to that limit. Past the limit, the first step moves back by at most
        :attr:`returning_jerk_fraction` of a jerk-limited change from the current state.

        :param braking_profile: Fastest braking from the velocity limit to rest.
        :param position_error: Remaining distance to the position limit being braked
            against.
        :param coasting_velocity: Velocity the degree of freedom reaches on the first
            step if its acceleration stays unchanged.
        :param jerk_limit: Jerk limit used to size the first step change.
        :param velocity_limit: Velocity limit clamping the first step change.
        :param direction: Whether the bound brakes against the lower or upper position
            limit.
        :return: Velocity bound at each step of the prediction horizon.
        """
        sign = direction.sign
        time_step = self.time_step.total_seconds()
        velocity_bound = (
            braking_profile.shifted_by(distance=sign * position_error) * sign
        )
        returning_change = self.returning_jerk_fraction * jerk_limit * time_step**2
        returning_velocity = (
            sm.min(
                sm.max(
                    sign * position_error / time_step,
                    sign * coasting_velocity - returning_change,
                ),
                0.0,
            )
            * sign
        )
        returning_velocity = sm.limit(
            returning_velocity, -velocity_limit, velocity_limit
        )
        velocity_bound[0] = sm.if_less(
            sign * position_error,
            0,
            returning_velocity,
            copy(velocity_bound[0]),
        )
        return velocity_bound

    def compute_horizon_bounds(
        self,
        *,
        degree_of_freedom_symbols: DerivativeMap[FloatVariable],
        limits: DegreeOfFreedomLimits[float],
        epsilon: float = 0.00001,
    ) -> DegreeOfFreedomLimits[sm.Vector]:
        """
        Computes the velocity and jerk bounds for one degree of freedom across the whole
        prediction horizon, relaxing the jerk limit on the first steps when the position
        goal would otherwise be unreachable.

        :param degree_of_freedom_symbols: Symbolic current state of the degree of
            freedom.
        :param limits: Resolved limits of the degree of freedom.
        :param epsilon: Tolerance below which a velocity bound violation is ignored.
        :return: Velocity and jerk bounds at each step of the prediction horizon.
        """
        jerk_limit = limits.upper.jerk

        velocity_bounds = self._compute_position_constrained_velocity_bounds(
            degree_of_freedom_symbols=degree_of_freedom_symbols, limits=limits
        )
        velocity_lower_bound = velocity_bounds.lower_bound
        velocity_upper_bound = velocity_bounds.upper_bound

        jerk_profile = sm.Vector.ones(size=velocity_upper_bound.shape[0]) * jerk_limit

        projected_velocity_profile, projected_jerk_profile_violated = (
            self._project_velocity_profiles(
                degree_of_freedom_symbols=degree_of_freedom_symbols,
                goal_profile=velocity_bounds.goal_profile,
                jerk_limit=jerk_limit,
                skip_first=velocity_bounds.skip_first,
            )
        )
        needs_relaxed_jerk_limits = velocity_bounds.is_violated_by(
            velocity_profile=projected_velocity_profile, epsilon=epsilon
        )
        self._relax_jerk_on_initial_steps(
            jerk_profile=jerk_profile,
            projected_jerk_profile_violated=projected_jerk_profile_violated,
            needs_relaxed_jerk_limits=needs_relaxed_jerk_limits,
            jerk_limit=jerk_limit,
        )
        return self._assemble_degree_of_freedom_limits(
            velocity_lower_bound=velocity_lower_bound,
            velocity_upper_bound=velocity_upper_bound,
            jerk_profile=jerk_profile,
        )

    def _project_velocity_profiles(
        self,
        *,
        degree_of_freedom_symbols: DerivativeMap[FloatVariable],
        goal_profile: sm.Vector,
        jerk_limit: float,
        skip_first: sm.Scalar,
    ) -> tuple[sm.Vector, sm.Vector]:
        """
        Projects the slow-down-as-fast-as-possible velocity profile under the real jerk
        limit and the jerk profile that would be required without a jerk limit.

        :param degree_of_freedom_symbols: Symbolic current state of the degree of
            freedom.
        :param goal_profile: Goal velocity profile the projection drives towards.
        :param jerk_limit: Jerk limit applied while projecting the velocity profile.
        :param skip_first: Flag marking that the first step is already at rest against a
            limit.
        :return: The projected velocity profile and the jerk profile required without a
            jerk limit.
        """
        projected_velocity_profile = SlowdownProfile.immediate(
            current_velocity=degree_of_freedom_symbols.velocity,
            current_acceleration=degree_of_freedom_symbols.acceleration,
            target_velocity_profile=goal_profile,
            jerk_limit=Scalar(jerk_limit),
            time_step=Scalar(self.time_step.total_seconds()),
            prediction_horizon=self.prediction_horizon,
            skip_first=skip_first,
        ).velocity
        projected_jerk_profile_violated = SlowdownProfile.immediate(
            current_velocity=degree_of_freedom_symbols.velocity,
            current_acceleration=degree_of_freedom_symbols.acceleration,
            target_velocity_profile=goal_profile,
            jerk_limit=Scalar(np.inf),
            time_step=Scalar(self.time_step.total_seconds()),
            prediction_horizon=self.prediction_horizon,
            skip_first=skip_first,
        ).jerk
        return projected_velocity_profile, projected_jerk_profile_violated

    def _relax_jerk_on_initial_steps(
        self,
        *,
        jerk_profile: sm.Vector,
        projected_jerk_profile_violated: sm.Vector,
        needs_relaxed_jerk_limits: sm.Scalar,
        jerk_limit: float,
    ) -> None:
        """
        Raises the jerk limit on the first horizon steps to the magnitude required to
        reach the position goal, but only when normal braking would otherwise be
        insufficient.

        :param jerk_profile: Per-step jerk profile that is modified in place.
        :param projected_jerk_profile_violated: Jerk magnitudes required without a jerk
            limit.
        :param needs_relaxed_jerk_limits: Flag marking that the jerk limit must be
            relaxed.
        :param jerk_limit: Nominal jerk limit used when no relaxation is needed.
        """
        for step in range(self.number_of_jerk_relaxed_steps):
            jerk_profile[step] = sm.if_else(
                needs_relaxed_jerk_limits,
                sm.max(
                    Scalar(jerk_limit), sm.abs(projected_jerk_profile_violated[step])
                ),
                sm.Scalar(jerk_limit),
            )

    def _assemble_degree_of_freedom_limits(
        self,
        *,
        velocity_lower_bound: sm.Vector,
        velocity_upper_bound: sm.Vector,
        jerk_profile: sm.Vector,
    ) -> DegreeOfFreedomLimits[sm.Vector]:
        """
        Combines the velocity and jerk profiles into the horizon limits, ensuring the
        lower bound never exceeds the upper bound.

        :param velocity_lower_bound: Per-step lower velocity bound.
        :param velocity_upper_bound: Per-step upper velocity bound.
        :param jerk_profile: Per-step jerk magnitude.
        :return: Velocity and jerk bounds at each step of the prediction horizon.
        """
        time_step = self.time_step.total_seconds()
        velocity_lower_bound = sm.min(velocity_lower_bound, velocity_upper_bound)
        velocity_upper_bound = sm.max(velocity_lower_bound, velocity_upper_bound)
        jerk_lower_bounds = sm.min(jerk_profile, -jerk_profile) * time_step**2
        jerk_upper_bounds = sm.max(jerk_profile, -jerk_profile) * time_step**2
        return DegreeOfFreedomLimits[sm.Vector](
            lower=DerivativeMap(velocity=velocity_lower_bound, jerk=jerk_lower_bounds),
            upper=DerivativeMap(velocity=velocity_upper_bound, jerk=jerk_upper_bounds),
        )

    def resolve_limits(
        self, *, degree_of_freedom: DegreeOfFreedom
    ) -> DegreeOfFreedomLimits[float]:
        """
        Returns the limits the horizon bounds of a degree of freedom are built from:
        its position limits, and the upper velocity, acceleration, and jerk limits, with
        an unbounded acceleration limit when none is declared and the jerk limit of its
        :meth:`_braking`.

        .. note:: The horizon bounds are symmetric, so the lower velocity, acceleration,
            and jerk limits of the degree of freedom are not used.

        :param degree_of_freedom: Degree of freedom whose limits are resolved.
        :return: Limits the horizon bounds of the degree of freedom are built from.
        """
        declared = degree_of_freedom.limits
        acceleration_limit = declared.upper.acceleration
        if acceleration_limit is None:
            acceleration_limit = np.inf
        lower_position = upper_position = None
        if degree_of_freedom.has_position_limits():
            lower_position = declared.lower.position
            upper_position = declared.upper.position
        return DegreeOfFreedomLimits(
            lower=DerivativeMap(position=lower_position),
            upper=DerivativeMap(
                position=upper_position,
                velocity=declared.upper.velocity,
                acceleration=acceleration_limit,
                jerk=self._braking(degree_of_freedom=degree_of_freedom).jerk_limit,
            ),
        )

    def _braking(self, *, degree_of_freedom: DegreeOfFreedom) -> JerkLimitedBraking:
        """
        Returns the braking of a degree of freedom from its velocity limit, with its
        declared jerk limit or, without one, the jerk limit of the configured braking
        time, lowered to keep a declared acceleration limit.

        .. warning:: Relaxing the jerk limit near a position limit can exceed the
            acceleration limit as well.

        :param degree_of_freedom: Degree of freedom that brakes.
        :return: Braking of the degree of freedom from its velocity limit to rest.
        """
        velocity_limit = degree_of_freedom.limits.upper.velocity
        time_step = self.time_step
        if degree_of_freedom.limits.upper.jerk is None:
            braking = JerkLimitedBraking.from_braking_time(
                velocity_limit=velocity_limit,
                braking_time=self.qp_controller_config.braking_time,
                time_step=time_step,
            )
        else:
            braking = JerkLimitedBraking(
                velocity_limit=velocity_limit,
                jerk_limit=degree_of_freedom.limits.upper.jerk,
                time_step=time_step,
            )
        acceleration_limit = degree_of_freedom.limits.upper.acceleration
        if acceleration_limit is None:
            return braking
        return braking.limited_to_acceleration(acceleration_limit=acceleration_limit)

    def compute(
        self,
        *,
        degree_of_freedom: DegreeOfFreedom,
    ) -> DegreeOfFreedomLimits[sm.Vector]:
        """
        Computes the horizon bounds for a single degree of freedom, filling in missing
        acceleration and jerk limits.

        :param degree_of_freedom: Degree of freedom whose horizon bounds are computed.
        :raises DegreeOfFreedomBrakingExceedsHorizonError: If the degree of freedom
            cannot brake from its velocity limit to rest within the prediction horizon.
        """
        self._raise_if_braking_exceeds_horizon(degree_of_freedom=degree_of_freedom)
        return self.compute_horizon_bounds(
            degree_of_freedom_symbols=degree_of_freedom.variables,
            limits=self.resolve_limits(degree_of_freedom=degree_of_freedom),
        )

    def _raise_if_braking_exceeds_horizon(
        self, *, degree_of_freedom: DegreeOfFreedom
    ) -> None:
        """
        Raises when the degree of freedom needs more steps to brake from its velocity
        limit to rest than the prediction horizon leaves before its resting steps.

        :param degree_of_freedom: Degree of freedom whose braking is checked.
        """
        qp_controller_config = self.qp_controller_config
        braking = self._braking(degree_of_freedom=degree_of_freedom)
        if braking.number_of_steps <= qp_controller_config.control_horizon:
            return
        raise DegreeOfFreedomBrakingExceedsHorizonError(
            prediction_horizon=qp_controller_config.prediction_horizon,
            minimum_prediction_horizon=braking.number_of_steps
            + qp_controller_config.number_of_resting_steps,
            degree_of_freedom_name=str(degree_of_freedom.name),
            velocity_limit=braking.velocity_limit,
            jerk_limit=braking.jerk_limit,
        )


@dataclass(kw_only=True)
class DecisionVariableSlot:
    """
    One decision variable of the QP: a derivative of a degree of freedom at one step of
    the prediction horizon.
    """

    derivative: Derivatives
    """
    Derivative the decision variable holds.
    """

    step: int
    """
    Step of the prediction horizon the decision variable belongs to.
    """

    degree_of_freedom: DegreeOfFreedom
    """
    Degree of freedom the decision variable belongs to.
    """

    def __str__(self) -> str:
        """
        Name of the decision variable in the QP.
        """
        short_label = {Derivatives.velocity: "vel", Derivatives.jerk: "jerk"}
        return f"{self.degree_of_freedom.name}_{short_label[self.derivative]}_k_{self.step}"


@dataclass(kw_only=True)
class DegreeOfFreedomDecisionVariables:
    """
    The velocity and jerk decision variables of the robot's degrees of freedom across
    the prediction horizon, with their bounds and objective weights.
    """

    degrees_of_freedom: list[DegreeOfFreedom]
    """
    Degrees of freedom contributing decision variables.
    """

    qp_controller_config: QPControllerConfig
    """
    Controller configuration providing horizon, derivatives, and weights.
    """

    profiler: DegreeOfFreedomLimitProfiler = field(init=False)
    """
    Profiler resolving the limits and horizon bounds of each degree of freedom.
    """

    def __post_init__(self):
        self.profiler = DegreeOfFreedomLimitProfiler(
            qp_controller_config=self.qp_controller_config
        )

    def direct_limits(self) -> DirectLimits:
        """
        Returns the bounds, weights, and names of the decision variables.

        :return: Bounds, weights, and names of every decision variable.
        """
        lower_bounds, upper_bounds = self.free_variable_bounds()
        quadratic_weights, linear_weights = self.init_weights()
        return DirectLimits(
            lower_bounds=lower_bounds,
            upper_bounds=upper_bounds,
            quadratic_weights=quadratic_weights,
            linear_weights=linear_weights,
            names=[str(slot) for slot in self.slots],
        )

    def number_of_steps(self, *, derivative: Derivatives) -> int:
        """
        Returns the number of prediction horizon steps that have a decision variable for
        ``derivative``.

        :param derivative: Derivative whose decision variables are counted.
        :return: Number of steps with a decision variable for ``derivative``.
        """
        return self.qp_controller_config.prediction_horizon - (
            self.qp_controller_config.max_derivative - derivative
        )

    @property
    def slots(self) -> list[DecisionVariableSlot]:
        """
        Every decision variable, in the order shared by bounds, weights, and names.
        """
        return [
            DecisionVariableSlot(
                derivative=derivative, step=step, degree_of_freedom=degree_of_freedom
            )
            for derivative in (Derivatives.velocity, Derivatives.jerk)
            for step in range(self.number_of_steps(derivative=derivative))
            for degree_of_freedom in self.degrees_of_freedom
        ]

    def free_variable_bounds(self) -> tuple[sm.Vector, sm.Vector]:
        """
        Computes the lower and upper box limits of every decision variable.

        :return: Lower and upper bound of every decision variable.
        """
        horizon_bounds: dict[UUID, DegreeOfFreedomLimits[sm.Vector]] = {
            degree_of_freedom.id: self.profiler.compute(
                degree_of_freedom=degree_of_freedom
            )
            for degree_of_freedom in self.degrees_of_freedom
        }
        lower_bounds = []
        upper_bounds = []
        for slot in self.slots:
            bounds = horizon_bounds[slot.degree_of_freedom.id]
            lower_bounds.append(bounds.lower[slot.derivative][slot.step])
            upper_bounds.append(bounds.upper[slot.derivative][slot.step])
        return sm.Vector(lower_bounds), sm.Vector(upper_bounds)

    def init_weights(self) -> tuple[sm.Vector, sm.Vector]:
        """
        Computes the quadratic and linear objective weights of every decision variable.

        The weights ramp up to their full value at the last step with a velocity
        decision variable.
        :return: Quadratic and linear objective weight of every decision variable.
        """
        qp_controller_config = self.qp_controller_config
        decision_variable_limits = {
            degree_of_freedom.id: self._decision_variable_limits(
                upper_limits=self.profiler.resolve_limits(
                    degree_of_freedom=degree_of_freedom
                ).upper,
                time_step=qp_controller_config.control_time_step,
            )
            for degree_of_freedom in self.degrees_of_freedom
        }
        quadratic_weights = []
        for slot in self.slots:
            normalized_weight = self.normalize_degree_of_freedom_weight(
                variable_limit=decision_variable_limits[slot.degree_of_freedom.id][
                    slot.derivative
                ],
                base_weight=qp_controller_config.get_degree_of_freedom_weight(
                    dof_name=slot.degree_of_freedom.name, derivative=slot.derivative
                ),
                horizon_weight_scale=qp_controller_config.horizon_weight_scale(
                    step=slot.step
                ),
            )
            quadratic_weights.append(normalized_weight)
        return sm.Vector(quadratic_weights), sm.Vector.zeros(
            size=len(quadratic_weights)
        )

    def _decision_variable_limits(
        self, *, upper_limits: DerivativeMap[float], time_step: timedelta
    ) -> DerivativeMap[float]:
        """
        Returns the bound of each kind of decision variable of a degree of freedom.

        Jerk decision variables hold jerk times the squared time step, so their bound is
        the jerk limit scaled the same way.

        :param upper_limits: Resolved upper limits of the degree of freedom.
        :param time_step: Duration of a single horizon step.
        :return: Bound of the velocity and of the jerk decision variables.
        """
        return DerivativeMap(
            velocity=upper_limits.velocity,
            jerk=upper_limits.jerk * time_step.total_seconds() ** 2,
        )

    def normalize_degree_of_freedom_weight(
        self,
        *,
        variable_limit: float | None,
        base_weight: float | None,
        horizon_weight_scale: float,
    ) -> sm.Scalar:
        """
        Scales a free variable weight by its limit so derivatives become comparable, and
        by its step's place in the horizon so later time steps are penalized more.

        :param variable_limit: Limit of the free variable used to normalize the weight.
        :param base_weight: Base objective weight before normalization and ramping,
            ``None`` if the free variable is not weighted.
        :param horizon_weight_scale: The fraction of the weight applied at the free
            variable's step, see :meth:`QPControllerConfig.horizon_weight_scale`.
        :return: Normalized and ramped weight, ``0`` if the free variable is not limited
            or not weighted.
        """
        if variable_limit is None or base_weight is None:
            return 0.0
        return base_weight * horizon_weight_scale * (1 / variable_limit) ** 2
