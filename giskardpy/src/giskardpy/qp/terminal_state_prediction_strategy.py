r"""
Terminal-state prediction constraint and its enforcement strategy for linearized MPC.

Each constraint becomes one equality row that drives the value a scalar state
:math:`\dot{x} = f(x, q)` is predicted to reach at the end of a prediction window toward
a goal, linear in the joint velocities.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

from typing_extensions import TYPE_CHECKING

import krrood.symbolic_math.symbolic_math as sm
from krrood.symbolic_math.symbolic_math import FloatVariable, Matrix, Scalar, Vector

from giskardpy.qp.constraint import GiskardEqualityConstraint, LargeNumber
from giskardpy.qp.dof_limits import DirectLimits
from giskardpy.qp.enforcement_strategy import IntegralStrategy, normalize_slack_weight

if TYPE_CHECKING:
    from giskardpy.qp.qp_controller_config import QPControllerConfig


@dataclass(kw_only=True)
class LinearizedScalarStateModel:
    r"""
    A QP row must be linear in the joint velocities, but the state's rate
    :math:`f(x, q)` is not; so :math:`f` is linearized at the current state each control
    cycle and stepped forward in time like the QP steps the joints (forward Euler):

    .. math::

        x_{k+1} = \lambda x_k + c + \Delta t \, a \, \delta u_k, \qquad
        \lambda = 1 + \Delta t \, \frac{\partial f}{\partial x}, \quad
        c = \Delta t \Bigl(f_0 - \frac{\partial f}{\partial x} x_0\Bigr), \quad
        a = \frac{\partial f}{\partial q}

    The joints move during the control horizon only and rest for the remaining steps.
    """

    state_value: Scalar
    r"""
    Current state value :math:`x_0` (passive DOF position).
    """

    state_velocity: Scalar
    r"""Current ODE rate :math:`f_0 = f(x_0, q_0)`."""

    state_sensitivity: Scalar
    r"""
    Partial derivative :math:`\partial f / \partial x` at the operating point.
    """

    time_step: float
    """
    MPC discretization step dt in seconds.
    """

    control_horizon: int
    """
    Number of velocity decision steps M over which commands are applied.
    """

    prediction_steps: int
    """
    Number of state steps N the terminal state is predicted over.
    """

    @property
    def decay(self) -> Scalar:
        r"""
        How much of a change of the state is left after one step, :math:`\lambda = 1 +
        \Delta t \, \partial f / \partial x`. It lets the prediction slow down as the
        state changes, such as a cup pouring slower as it empties, instead of
        extrapolating the current rate.
        """
        return sm.Scalar(1.0) + sm.Scalar(self.time_step) * self.state_sensitivity

    def free_response(self) -> Scalar:
        r"""
        What the state reaches if the robot stopped now: the recursion with the joints
        held, in closed form :math:`\lambda^N x_0 + c \sum_{k<N} \lambda^k`. The row
        asks the joints to close the gap between this and the goal.

        :return: The predicted terminal state with the joints held.
        """
        decay_to_horizon = self.decay**self.prediction_steps
        series = self._decay_series(highest_power=self.prediction_steps - 1)
        return decay_to_horizon * self.state_value + series * sm.Scalar(
            self.time_step
        ) * (self.state_velocity - self.state_sensitivity * self.state_value)

    def lookahead_weights(self) -> list[Scalar]:
        r"""
        A velocity in block ``i`` moves the joint for every later step, and each step's
        effect on the terminal state shrinks by :math:`\lambda` per step left, hence a
        geometric series :math:`G_{N-2-i} = \sum_{k=0}^{N-2-i} \lambda^k`.

        :return: The weight of each velocity block, earliest first.
        """
        return [
            self._decay_series(highest_power=self.prediction_steps - 2 - block)
            for block in range(self.control_horizon)
        ]

    def normalized_lookahead_weights(self) -> list[Scalar]:
        """
        :return: The :meth:`lookahead_weights`, rescaled to the prediction window by
            :meth:`window_normalized_weights`.
        """
        return self.window_normalized_weights(
            weights=self.lookahead_weights(), prediction_steps=self.prediction_steps
        )

    @staticmethod
    def window_normalized_weights(
        *,
        weights: list[Scalar],
        prediction_steps: int,
        minimum_weight_sum: float = 1e-9,
    ) -> list[Scalar]:
        """
        Rescale lookahead weights so their sum has the magnitude ``prediction_steps``,
        keeping each weight's sign. Summing to the control horizon instead would ask a
        short horizon to close the whole error within it and drive the joints into their
        limits; summing to the window makes the row's gain follow the prediction window.

        :param weights: Lookahead weights from :meth:`lookahead_weights`.
        :param prediction_steps: Number of predicted state steps the sum's magnitude is
            scaled to.
        :param minimum_weight_sum: Smallest magnitude of the weight sum that is still
            rescaled; weights summing to less are kept as they are.
        :return: The rescaled weights.
        """
        total = sm.Scalar(0.0)
        for weight in weights:
            total = total + weight
        window = sm.Scalar(float(prediction_steps))
        magnitude = abs(total)
        return [
            sm.if_less(
                magnitude,
                sm.Scalar(minimum_weight_sum),
                weight,
                weight * window / magnitude,
            )
            for weight in weights
        ]

    def _decay_series(self, *, highest_power: int) -> Scalar:
        r"""
        Summed term by term rather than as :math:`(1 - \lambda^{n+1}) / (1 - \lambda)`,
        which divides by zero at :math:`\lambda = 1`, where the rate does not depend on
        the state.

        :param highest_power: Highest power of the decay, inclusive; a negative value
            gives the empty sum zero.
        :return: Symbolic :math:`1 + \lambda + \lambda^2 + \dots + \lambda^n`, with
            :math:`n` the ``highest_power``.
        """
        power = sm.Scalar(1.0)
        total = sm.Scalar(0.0)
        for _ in range(highest_power + 1):
            total = total + power
            power = power * self.decay
        return total


@dataclass(kw_only=True)
class CoupledState:
    """
    A passive state the predicted state's rate depends on, evolving by its own rate
    while the joints are held.
    """

    variable: FloatVariable
    """
    Symbolic current value of the coupled state (passive DOF position variable).
    """

    velocity: Scalar
    """
    Symbolic rate of the coupled state.
    """


@dataclass(kw_only=True)
class LinearizedCoupledFreeResponse:
    r"""
    Held-joint terminal value of a state together with the passive states its rate depends
    on, from their joint ODE linearized at the current operating point:

    .. math::

        x_{k+1} = (I + \Delta t \, J) \, x_k + \Delta t \, (f_0 - J x_0)

    with :math:`J` the jacobian of the rates with respect to the states.
    """

    state_variables: list[FloatVariable]
    """
    Current values; the predicted state first, then its coupled states.
    """

    state_velocities: list[Scalar]
    """
    Rates, in the order of :attr:`state_variables`.
    """

    time_step: float
    """
    MPC discretization step dt in seconds.
    """

    prediction_steps: int
    """
    Number of state steps the terminal value is predicted over.
    """

    def terminal_value(self) -> Scalar:
        """
        :return: The predicted state's value after :attr:`prediction_steps` held-joint
            steps.
        """
        jacobian = sm.Vector(self.state_velocities).jacobian(
            variables=self.state_variables
        )
        current = sm.Vector(self.state_variables)
        transition = (
            sm.Matrix.eye(size=len(self.state_variables)) + jacobian * self.time_step
        )
        offset = (
            sm.Vector(self.state_velocities) - jacobian @ current
        ) * self.time_step
        state = current
        for _ in range(self.prediction_steps):
            state = transition @ state + offset
        return state[0]


@dataclass(kw_only=True)
class TerminalStatePredictionConstraint(GiskardEqualityConstraint):
    r"""
    Equality constraint on the value a scalar state is predicted to reach at the end of
    a prediction window.

    Its ``expression`` is the state rate :math:`f(x_0, q_0)` the
    :class:`TerminalStatePredictionStrategy` linearizes.
    """

    state_variable: FloatVariable
    r"""
    Symbolic current state :math:`x_0`, the position variable of a passive degree of
    freedom; the rate is differentiated with respect to it.
    """

    goal_value: float
    """
    Target state value at the end of the prediction window.
    """

    prediction_duration: float | None = None
    """
    Length of the prediction window in seconds; ``None`` predicts to the end of the
    control horizon.
    """

    coupled_states: list[CoupledState] = field(default_factory=list)
    """
    Passive states the rate depends on that keep evolving while the joints are held;
    empty holds every other state at its current value over the window.
    """

    bound: Scalar = field(default_factory=lambda: sm.Scalar(0.0))
    r"""
    Unused inherited equality bound; the strategy computes the terminal bound
    :math:`x_\mathrm{goal} - x_\mathrm{free}` instead.
    """

    def prediction_steps(self, *, config: QPControllerConfig) -> int:
        """
        :param config: The controller the constraint runs in.
        :return: Number of state steps the prediction window spans, at least one; the
            control horizon when the constraint names no window.
        """
        if self.prediction_duration is None:
            return config.control_horizon
        return max(
            1,
            round(self.prediction_duration / config.control_time_step.total_seconds()),
        )

    def state_model(self, *, config: QPControllerConfig) -> LinearizedScalarStateModel:
        """
        :param config: The controller the constraint runs in.
        :return: The state's own ODE linearized at the current operating point.
        """
        return LinearizedScalarStateModel(
            state_value=self.state_variable,
            state_velocity=self.expression,
            state_sensitivity=self.expression.jacobian(variables=[self.state_variable])[
                0, 0
            ],
            time_step=config.control_time_step.total_seconds(),
            control_horizon=config.control_horizon,
            prediction_steps=self.prediction_steps(config=config),
        )

    def predicted_value(self, *, config: QPControllerConfig) -> Scalar:
        """
        :param config: The controller the constraint runs in.
        :return: The state's value at the end of the prediction window with the joints
            held, its coupled states evolving with it.
        """
        if not self.coupled_states:
            return self.state_model(config=config).free_response()
        return LinearizedCoupledFreeResponse(
            state_variables=[self.state_variable]
            + [state.variable for state in self.coupled_states],
            state_velocities=[self.expression]
            + [state.velocity for state in self.coupled_states],
            time_step=config.control_time_step.total_seconds(),
            prediction_steps=self.prediction_steps(config=config),
        ).terminal_value()


@dataclass(kw_only=True)
class TerminalStatePredictionRow:
    """
    The QP row of one terminal-state constraint in one controller.
    """

    constraint: TerminalStatePredictionConstraint
    """
    The constraint the row enforces.
    """

    config: QPControllerConfig
    """
    The controller the row is built for.
    """

    @cached_property
    def prediction_steps(self) -> int:
        """
        Number of state steps the constraint's prediction window spans.
        """
        return self.constraint.prediction_steps(config=self.config)

    @cached_property
    def state_model(self) -> LinearizedScalarStateModel:
        """
        The constraint's ODE linearized at the current operating point.
        """
        return self.constraint.state_model(config=self.config)

    @property
    def window_duration(self) -> float:
        """
        Length of the prediction window in seconds.
        """
        return self.config.control_time_step.total_seconds() * self.prediction_steps

    def matrix(self, *, position_variables: Vector, jerk_columns: int) -> Matrix:
        r"""
        :param position_variables: The joint position variables of the velocity columns.
        :param jerk_columns: Number of jerk columns, padded with zeros.
        :return: The row: :math:`\Delta t \, \partial f / \partial q` per velocity
            block, scaled by the block's
            :meth:`LinearizedScalarStateModel.normalized_lookahead_weights` lookahead
            weight.
        """
        jacobian = (
            sm.Vector([self.constraint.expression]).jacobian(
                variables=position_variables
            )
            * self.config.control_time_step.total_seconds()
        )
        weights = self.state_model.normalized_lookahead_weights()
        return sm.Matrix.hstack(
            list_of_matrices=[jacobian * weight for weight in weights]
            + [sm.Matrix.zeros(rows=jacobian.shape[0], columns=jerk_columns)]
        )

    def bound(self) -> Scalar:
        r"""
        :return: The terminal prediction error :math:`x_\mathrm{goal} -
            x_\mathrm{free}`, capped to what the cruise velocity reaches within the
            window.
        """
        error = sm.Scalar(self.constraint.goal_value) - self.constraint.predicted_value(
            config=self.config
        )
        reach = sm.Scalar(self.constraint.cruise_velocity * self.window_duration)
        return sm.limit(error, -reach, reach)

    def slack_weight(self) -> Scalar:
        """
        :return: The quadratic slack weight, normalized over the prediction window like
            the bound.
        """
        return normalize_slack_weight(
            self.constraint.quadratic_weight,
            self.constraint.velocity_scale,
            self.prediction_steps,
        )


@dataclass(kw_only=True)
class TerminalStatePredictionStrategy(IntegralStrategy):
    r"""
    Enforces each terminal-state constraint of its block by its own
    :class:`TerminalStatePredictionRow`.

    Where the control sensitivity :math:`\partial f / \partial q` vanishes the row
    vanishes and the state evolves on its own.
    """

    @cached_property
    def _rows(self) -> list[TerminalStatePredictionRow]:
        """
        The row of each constraint, in constraint order.

        :raises ConstraintTypeMismatchError: If a constraint is not a terminal-state
            constraint.
        """
        self._require_constraint_type(expected=TerminalStatePredictionConstraint)
        return [
            TerminalStatePredictionRow(
                constraint=constraint, config=self.qp_controller_config
            )
            for constraint in self.constraints
        ]

    def create_matrix(self) -> Matrix:
        """
        :return: One row per constraint over the velocity and jerk columns.
        """
        return sm.Matrix.vstack(
            list_of_matrices=[
                row.matrix(
                    position_variables=self.position_variables,
                    jerk_columns=self.number_of_jerk_columns,
                )
                for row in self._rows
            ]
        )

    def create_equality_bounds(self) -> Vector:
        """
        :return: The capped terminal prediction error of each constraint.
        """
        return sm.Vector([row.bound() for row in self._rows])

    def create_slack_variables(self) -> DirectLimits:
        """
        :return: One unbounded slack per constraint, weighted over its prediction window.
        """
        return DirectLimits(
            lower_bounds=Vector([-LargeNumber for _ in self._rows]),
            upper_bounds=Vector([LargeNumber for _ in self._rows]),
            quadratic_weights=Vector([row.slack_weight() for row in self._rows]),
            linear_weights=Vector([sm.Scalar(0.0) for _ in self._rows]),
            names=[row.constraint.name for row in self._rows],
        )
