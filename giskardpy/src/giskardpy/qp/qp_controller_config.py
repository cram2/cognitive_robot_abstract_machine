"""
The configuration of the QP controller.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import timedelta
from functools import cached_property
from typing_extensions import TYPE_CHECKING


from giskardpy.qp.exceptions import (
    BrakingTimeExceedsHorizonError,
    PredictionHorizonTooShortForDerivativeError,
)
from giskardpy.qp.jerk_limited_braking import JerkLimitedBraking
from giskardpy.qp.solvers.qp_solver_piqp import QPSolverPIQP
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.world_description.derivatives import DerivativeMap
from semantic_digital_twin.world_description.derivatives import Derivatives

if TYPE_CHECKING:
    from giskardpy.qp.solvers.qp_solver import QPSolver

logger = logging.getLogger(__name__)


@dataclass(kw_only=True)
class QPControllerConfig:
    """
    Configuration for the QPController.

    .. warning:: Giskard relies on the robot tracking velocity commands well. Make sure it does!
    .. note::
    Tuning works the following way:
        1. Look at the frequency you get feedback from the robot and choose a frequency slightly below it.
            e.g. joint_states publishes at 100hz -> start with 90hz for the controller.
        2. Leave the prediction horizon unset, so it is derived from the braking time.
        3. If the robot is NOT moving smoothly, increase the braking time until it does.
        4. If Giskard cannot keep up with the frequency, reduce hz and go back to step 2.
    """

    target_frequency: float
    """
    Target frequency of the control loop in Hz.

    A higher value will result in a more responsive and thus smoother control signal, but the QP will have to be solved more
    often per second. If the value is too low, the QP might start running into
    infeasiblity issues.

    .. note::
    On a real robot:
        Pick a value equal to or below the frequency at which we get feedback.
        Computing control commands at a higher frequency than the robot can provide feedback can result in instability.
        If you cannot match the frequency due to hardware limitations, pick one that is as close to it as possible.

    .. note::
    In simulation:
        Pick 20. It is high enough to be stable and low enough for quick simulations.
    """

    braking_time: timedelta = field(default=timedelta(seconds=0.3))
    """
    Time a degree of freedom without a jerk limit of its own takes to brake from its
    velocity limit to rest.

    It sets that degree of freedom's jerk limit to ``4 * velocity_limit /
    braking_time**2``, independent of the control frequency. Increasing it makes the
    motion smoother and less aggressive, and lengthens the derived prediction horizon.
    """

    prediction_horizon: int | None = field(default=None)
    """
    The prediction horizon in time steps used for the QP formulation.

    Each step will have a length of 1/hz, meaning the prediction horizon in seconds is
    prediction_horizon / hz. Every plan must come to rest within it, so it has to cover
    the braking time. ``None`` derives the shortest horizon that does.

    .. note:: Larger values increase the computational cost of the controller and slow
        down tracking of moving goals.
    .. warning:: Minimum value is :attr:`minimum_prediction_horizon`.
    """

    dof_weights: dict[PrefixedName, DerivativeMap[float]] = field(
        default_factory=lambda: defaultdict(
            lambda: DerivativeMap(
                position=None, velocity=0.01, acceleration=None, jerk=None
            )
        )
    )
    """
    Weights for the derivatives of the DOFs.

    A lower weight for a dof will make it cheaper for Giskard to use it.
    If you think Giskard is using a certain DOF too much, you can increase its weight here.
    .. warning:: If you increase the weights too much, Giskard might prefer violating goals over moving Dofs.
    """

    horizon_weight_gain_scalar: float = 0.1
    """
    Fraction of the dof_weights applied at the first step of the prediction horizon.

    The weights grow linearly from this fraction to the full weight at the end of the
    horizon, so the controller prefers using the early steps, whose commands are the
    ones that get executed.

    .. warning:: Only change if you really know what you are doing.
    """

    max_derivative: Derivatives = field(default=Derivatives.jerk)
    """
    The highest derivative that will be considered in the QP formulation.

    ..warning:: Only change if you really know what you are doing.
    """

    verbose: bool = field(default=True)
    """
    If True, prints config.
    """

    qp_solver_class: type[QPSolver] = field(default=QPSolverPIQP)
    """
    Reference to the resolved QP solver class.
    """

    def __post_init__(self):
        if self.target_frequency < 20:
            logging.warning(
                f"Hertz ({self.target_frequency}) is below 20Hz. This might cause instability."
            )

        braking_prediction_horizon = (
            self.number_of_braking_steps + self.number_of_resting_steps
        )
        if self.prediction_horizon is None:
            self.prediction_horizon = max(
                braking_prediction_horizon, self.minimum_prediction_horizon
            )
        if self.prediction_horizon < self.minimum_prediction_horizon:
            raise PredictionHorizonTooShortForDerivativeError(
                prediction_horizon=self.prediction_horizon,
                minimum_prediction_horizon=self.minimum_prediction_horizon,
                max_derivative=self.max_derivative,
            )
        if self.prediction_horizon < braking_prediction_horizon:
            raise BrakingTimeExceedsHorizonError(
                prediction_horizon=self.prediction_horizon,
                minimum_prediction_horizon=braking_prediction_horizon,
                braking_time=self.braking_time,
                time_step=self.control_time_step,
            )

    @cached_property
    def control_time_step(self) -> timedelta:
        """
        Time step of the control loop, which the QP also predicts with.

        .. warning:: The robot has to execute each command for exactly this long. Longer
            makes the motion overshoot; shorter makes it outrun the prediction, and the
            QP can become infeasible.
        """
        return timedelta(seconds=1 / self.target_frequency)

    @property
    def number_of_braking_steps(self) -> int:
        """
        Number of time steps a degree of freedom without a jerk limit of its own needs
        to brake from its velocity limit to rest.
        """
        return JerkLimitedBraking.number_of_steps_for_braking_time(
            braking_time=self.braking_time, time_step=self.control_time_step
        )

    @property
    def number_of_resting_steps(self) -> int:
        """
        Number of final prediction horizon steps whose velocity is fixed at zero, so
        that every plan ends at rest.

        One step is needed per derivative above velocity that the QP optimizes: two when
        :attr:`max_derivative` is jerk, one when it is acceleration.
        """
        return self.max_derivative - Derivatives.velocity

    @property
    def minimum_prediction_horizon(self) -> int:
        """
        Shortest prediction horizon, in time steps, that can integrate
        :attr:`max_derivative` into the QP formulation: one step more than its order.
        """
        return self.max_derivative + 1

    @property
    def control_horizon(self) -> int:
        """
        Number of time steps over which commands are applied, fewer than the prediction
        horizon by the final steps that only bring the system to rest.
        """
        return self.prediction_horizon - self.number_of_resting_steps

    def horizon_weight_scale(self, *, step: int) -> float:
        """
        :param step: Index of a prediction horizon step.
        :return: The fraction of a dof weight applied at that step, growing linearly
            from :attr:`horizon_weight_gain_scalar` at the first step to 1 at the last
            step of the control horizon.
        """
        gain = self.horizon_weight_gain_scalar
        return gain + (1 - gain) * step / (self.control_horizon - 1)

    @property
    def executed_to_mean_velocity_ratio(self) -> float:
        """
        How much faster the executed first step of a plan moves than the plan's mean
        velocity over the control horizon, while no jerk limit binds.

        The cheaper early steps take a share of the motion inversely proportional to
        their :meth:`horizon_weight_scale`.
        """
        inverse_scales = [
            1 / self.horizon_weight_scale(step=step)
            for step in range(self.control_horizon)
        ]
        return inverse_scales[0] / (sum(inverse_scales) / self.control_horizon)

    @classmethod
    def create_with_simulation_defaults(cls):
        """
        Creates a configuration with the default values used for kinematic simulation.
        """
        return cls(target_frequency=20)

    @classmethod
    def create_with_fast_simulation_defaults(cls) -> QPControllerConfig:
        """
        Creates a silent configuration for kinematic simulation that brakes and
        accelerates in much less time than :meth:`create_with_simulation_defaults`.
        """
        return cls(
            target_frequency=20, braking_time=timedelta(seconds=0.1), verbose=False
        )

    @classmethod
    def create_with_physical_simulation_defaults(cls) -> QPControllerConfig:
        """
        Creates a silent configuration for a robot driven against a running physics,
        where each command becomes the servos' set point.

        The rate is higher than :meth:`create_with_fast_simulation_defaults` picks,
        since the wall clock of such a run is spent stepping the physics rather than
        solving the controller, and finer set points reach a goal in less simulated
        time.
        """
        return cls(
            target_frequency=100, braking_time=timedelta(seconds=0.1), verbose=False
        )

    def set_dof_weight(
        self, *, dof_name: PrefixedName, derivative: Derivatives, weight: float
    ):
        """
        Sets the objective weight of a single degree-of-freedom derivative.
        """
        self.dof_weights[dof_name][derivative] = weight

    def set_dof_weights(
        self, *, dof_name: PrefixedName, weight_map: DerivativeMap[float]
    ):
        """
        Sets the objective weights of all derivatives of a degree of freedom.
        """
        self.dof_weights[dof_name] = weight_map

    def get_degree_of_freedom_weight(
        self, *, dof_name: PrefixedName, derivative: Derivatives
    ) -> float:
        """
        Returns the objective weight of a single degree-of-freedom derivative.
        """
        return self.dof_weights[dof_name][derivative]
