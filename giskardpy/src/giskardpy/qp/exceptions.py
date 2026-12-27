"""
Exceptions raised while building and solving the quadratic program.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta

from typing_extensions import TYPE_CHECKING

from giskardpy.exceptions import (
    GiskardException,
    SetupException,
)

if TYPE_CHECKING:
    from giskardpy.qp.constraint import GiskardConstraint
    from giskardpy.qp.qp_data import QPData
    from semantic_digital_twin.world_description.derivatives import Derivatives


@dataclass(kw_only=True)
class QPSolverException(GiskardException):
    """
    Base class for errors raised by the QP solvers.
    """


@dataclass(kw_only=True)
class SolverReturnedFailureError(QPSolverException):
    """
    Raised when a QP solver returns a non-optimal status.
    """

    solver_status: str
    """
    The solver-specific status describing the failure.
    """

    def error_message(self) -> str:
        return f"QP solver failed with status: {self.solver_status}"

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class InfeasibleException(QPSolverException):
    """
    Raised when the QP has no feasible solution.
    """

    solver_status: str = ""
    """
    The solver-specific status describing the infeasibility.
    """

    def error_message(self) -> str:
        return f"QP is infeasible. Solver status: {self.solver_status}"

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class QuadraticObjectiveUnsupportedError(QPSolverException):
    """
    Raised when a linear program solver is given a problem with a quadratic objective.
    """

    solver_name: str
    """
    The name of the solver that only accepts linear objectives.
    """

    def error_message(self) -> str:
        return f"{self.solver_name} only solves linear programs, but the problem has non-zero quadratic weights."

    def suggest_correction(self) -> str:
        return "Use a quadratic program solver for this problem."


@dataclass(kw_only=True)
class PredictionHorizonTooShortError(SetupException):
    """
    Raised when the prediction horizon of the QP controller is shorter than the
    configuration requires.
    """

    prediction_horizon: int
    """
    The prediction horizon of the QP controller.
    """

    minimum_prediction_horizon: int
    """
    The shortest prediction horizon the configuration allows.
    """


@dataclass(kw_only=True)
class PredictionWindowWithinControlHorizonError(SetupException):
    """
    Raised when a terminal-state prediction window does not reach past the control
    horizon, so the velocities of its last blocks would not affect the prediction.
    """

    prediction_steps: int
    """
    Number of state steps the prediction window spans.
    """

    control_horizon: int
    """
    Number of velocity blocks of the controller.
    """

    def error_message(self) -> str:
        return (
            f"The prediction window spans {self.prediction_steps} steps, but it has to "
            f"be longer than the control horizon of {self.control_horizon} steps."
        )

    def suggest_correction(self) -> str:
        return "Lengthen the prediction duration or shorten the prediction horizon."


@dataclass(kw_only=True)
class PredictionHorizonTooShortForDerivativeError(PredictionHorizonTooShortError):
    """
    Raised when the explicitly set prediction horizon has too few steps to integrate the
    highest derivative the QP optimizes.
    """

    max_derivative: Derivatives
    """
    The highest derivative the QP optimizes.
    """

    def error_message(self) -> str:
        return (
            f"Optimizing up to {self.max_derivative.name} needs a prediction horizon of "
            f"at least {self.minimum_prediction_horizon}, but it is "
            f"{self.prediction_horizon}."
        )

    def suggest_correction(self) -> str:
        return (
            f"Raise prediction_horizon to at least {self.minimum_prediction_horizon}, "
            f"or leave it unset so it is derived from braking_time."
        )


@dataclass(kw_only=True)
class BrakingExceedsHorizonError(PredictionHorizonTooShortError):
    """
    Raised when a braking from the velocity limit to rest does not fit into the
    prediction horizon, which every plan must end at rest within.
    """

    def suggest_correction(self) -> str:
        return (
            f"Raise prediction_horizon to at least {self.minimum_prediction_horizon}, "
            f"or leave it unset so it is derived from braking_time."
        )


@dataclass(kw_only=True)
class BrakingTimeExceedsHorizonError(BrakingExceedsHorizonError):
    """
    Raised when the configured braking time needs more steps than the explicitly set
    prediction horizon provides.
    """

    braking_time: timedelta
    """
    The configured braking time.
    """

    time_step: timedelta
    """
    The duration of one step of the prediction horizon.
    """

    def error_message(self) -> str:
        return (
            f"A braking time of {self.braking_time.total_seconds()} s at a time step of "
            f"{self.time_step.total_seconds()} s "
            f"needs a prediction horizon of at least {self.minimum_prediction_horizon}, "
            f"but it is {self.prediction_horizon}."
        )


@dataclass(kw_only=True)
class DegreeOfFreedomBrakingExceedsHorizonError(BrakingExceedsHorizonError):
    """
    Raised when the jerk limit of a degree of freedom is too low to brake from its
    velocity limit to rest within the prediction horizon.
    """

    degree_of_freedom_name: str
    """
    The name of the degree of freedom whose braking does not fit.
    """

    velocity_limit: float
    """
    The velocity limit the degree of freedom brakes from.
    """

    jerk_limit: float
    """
    The jerk limit the degree of freedom brakes with.
    """

    def error_message(self) -> str:
        return (
            f'Degree of freedom "{self.degree_of_freedom_name}" cannot brake from its '
            f"velocity limit {self.velocity_limit} with jerk limit {self.jerk_limit} "
            f"within a prediction horizon of {self.prediction_horizon}; it needs at "
            f"least {self.minimum_prediction_horizon}."
        )

    def suggest_correction(self) -> str:
        return (
            f"Set prediction_horizon to at least {self.minimum_prediction_horizon}, or "
            f"raise the jerk or acceleration limit of the degree of freedom."
        )


@dataclass(kw_only=True)
class EmptyProblemException(InfeasibleException):
    """
    Raised when the QP problem has no free variables.
    """

    print_stack_trace: bool = field(default=False, kw_only=True)

    def error_message(self) -> str:
        return "Empty QP problem."


@dataclass(kw_only=True)
class MismatchedLimitLengthsError(GiskardException):
    """
    Raised when the bounds, weights, and names of a DirectLimits do not all share the
    same length.
    """

    field_lengths: dict[str, int]
    """
    The length of each DirectLimits field, keyed by field name.
    """

    def error_message(self) -> str:
        return f"All DirectLimits fields must have the same length, got {self.field_lengths}."

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class MissingCruiseVelocityError(QPSolverException):
    """
    Raised when a constraint on the position of its expression has no cruise velocity to
    derive the change it may demand within the control horizon from.
    """

    constraint_name: str
    """
    The name of the constraint without a cruise velocity.
    """

    def error_message(self) -> str:
        return f"Constraint {self.constraint_name!r} has no cruise velocity."

    def suggest_correction(self) -> str:
        return (
            "Set the cruise velocity of every constraint on the position of its "
            "expression."
        )


@dataclass(kw_only=True)
class ConstraintTypeMismatchError(QPSolverException):
    """
    Raised when an enforcement strategy receives a constraint of the wrong type for the
    requested bounds.
    """

    strategy_name: str
    """
    The name of the enforcement strategy that received the constraint.
    """

    expected_type: type[GiskardConstraint]
    """
    The constraint type the strategy expected.
    """

    actual_type: type[GiskardConstraint]
    """
    The constraint type that was actually received.
    """

    constraint_name: str
    """
    The name of the offending constraint.
    """

    def error_message(self) -> str:
        return (
            f"{self.strategy_name} expected constraints of type {self.expected_type.__name__}, "
            f"but got {self.actual_type.__name__} for constraint {self.constraint_name!r}."
        )

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class NoFactoryForQPDataTypeError(QPSolverException):
    """
    Raised when no registered factory handles the requested QPData type.
    """

    qp_data_type: type[QPData]
    """
    The QPData type for which no factory is registered.
    """

    def error_message(self) -> str:
        return (
            f"No QPDataFactory registered for QPData type {self.qp_data_type.__name__}."
        )

    def suggest_correction(self) -> str:
        return ""
