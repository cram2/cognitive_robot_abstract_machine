"""
Tests of the terminal-state prediction constraint, the row its strategy builds and the
linearized state model behind that row.
"""

from __future__ import annotations

from dataclasses import dataclass

import krrood.symbolic_math.symbolic_math as sm
import numpy as np
import pytest
from giskardpy.qp.constraint import GiskardEqualityConstraint
from giskardpy.qp.qp_controller_config import QPControllerConfig
from giskardpy.qp.terminal_state_prediction_strategy import (
    CoupledState,
    LinearizedScalarStateModel,
    TerminalStatePredictionConstraint,
    TerminalStatePredictionStrategy,
)
from krrood_spatial_math.spatial_types import Vector3Dimensional
from semantic_digital_twin.datastructures.joint_state import JointState
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.physics.equations.pouring_equations import (
    PouringEquation,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import ScrewAxisConnection
from semantic_digital_twin.world_description.degree_of_freedom import DegreeOfFreedom
from semantic_digital_twin.world_description.world_entity import Body

# %% a linear state rate over a joint and a passive state


def _prismatic_connection(*, world: World, name: str) -> ScrewAxisConnection:
    """
    :return: A new prismatic connection below the world's root.
    """
    with world.modify_world():
        body = Body(name=PrefixedName(name=name))
        world.add_body(body=body)
        connection = ScrewAxisConnection.create_with_dofs(
            world=world,
            parent=world.root,
            child=body,
            screw_axis=ScrewAxisConnection.create_prismatic_screw_axis(
                axis=Vector3Dimensional.X()
            ),
        )
        world.add_connection(connection=connection)
    return connection


@dataclass(kw_only=True)
class LinearStateRateSetup:
    """
    A world with one controlled joint and one passive state, whose state rate is
    ``f = df/dq·q + df/dx·x`` at the given operating point.
    """

    world: World
    """
    The world owning both degrees of freedom.
    """

    joint_degree_of_freedom: DegreeOfFreedom
    """
    The controlled joint the strategy optimizes.
    """

    state_degree_of_freedom: DegreeOfFreedom
    """
    The passive state whose terminal value is constrained.
    """

    config: QPControllerConfig
    """
    The controller the strategies are built for.
    """

    joint_position: float
    """
    Position of the controlled joint at the operating point.
    """

    state_position: float
    """
    Position of the passive state at the operating point.
    """

    joint_sensitivity: float
    """
    Constant ``df/dq`` of the state rate.
    """

    state_sensitivity: float
    """
    Constant ``df/dx`` of the state rate.
    """

    goal_value: float
    """
    Terminal state goal within the reachable cap.
    """

    prediction_duration: float
    """
    A prediction window in seconds longer than the control window.
    """

    @property
    def state_rate(self) -> sm.Scalar:
        """
        The linear state rate ``f``.
        """
        return self.joint_degree_of_freedom.variables.position * sm.Scalar(
            self.joint_sensitivity
        ) + self.state_degree_of_freedom.variables.position * sm.Scalar(
            self.state_sensitivity
        )

    def constraint(
        self,
        *,
        name: str = "fill_goal",
        goal_value: float | None = None,
        cruise_velocity: float = 1.0,
    ) -> TerminalStatePredictionConstraint:
        """
        :return: A terminal constraint on the state over :attr:`state_rate` and
            :attr:`prediction_duration`; on :attr:`goal_value` unless given otherwise.
        """
        return TerminalStatePredictionConstraint(
            name=name,
            expression=self.state_rate,
            quadratic_weight=1.0,
            cruise_velocity=cruise_velocity,
            velocity_scale=cruise_velocity,
            enforcement_strategy=TerminalStatePredictionStrategy,
            state_variable=self.state_degree_of_freedom.variables.position,
            goal_value=self.goal_value if goal_value is None else goal_value,
            prediction_duration=self.prediction_duration,
        )

    def strategy(
        self, *, constraints: list[GiskardEqualityConstraint]
    ) -> TerminalStatePredictionStrategy:
        """
        :return: The strategy under test over the given constraints and the joint.
        """
        return TerminalStatePredictionStrategy(
            degrees_of_freedom=[self.joint_degree_of_freedom],
            constraints=constraints,
            qp_controller_config=self.config,
        )

    def rollout(self, *, steps: int, joint_velocities: list[float]) -> float:
        """
        :param steps: Number of Euler steps.
        :param joint_velocities: The joint velocity of each of the first steps; the
            joint rests afterwards.
        :return: The state after the given Euler steps of its rate.
        """
        time_step = self.config.control_time_step.total_seconds()
        state, joint = self.state_position, self.joint_position
        for step in range(steps):
            state += time_step * (
                self.joint_sensitivity * joint + self.state_sensitivity * state
            )
            if step < len(joint_velocities):
                joint += time_step * joint_velocities[step]
        return state

    def reach(self, *, velocity: float, steps: int) -> float:
        """
        :return: How far a velocity moves the state within the given state steps.
        """
        return velocity * self.config.control_time_step.total_seconds() * steps


@pytest.fixture
def linear_state_rate_setup() -> LinearStateRateSetup:
    """
    A joint and a passive state at their operating point.
    """
    joint_position = 0.2
    state_position = 0.5
    world = World()
    with world.modify_world():
        world.add_body(body=Body(name=PrefixedName(name="map")))
    joint_connection = _prismatic_connection(world=world, name="joint_body")
    state_connection = _prismatic_connection(world=world, name="state_body")
    JointState.from_mapping(
        mapping={joint_connection: joint_position, state_connection: state_position}
    ).apply_to(world=world)
    return LinearStateRateSetup(
        world=world,
        joint_degree_of_freedom=joint_connection.dof,
        state_degree_of_freedom=state_connection.dof,
        config=QPControllerConfig.create_with_simulation_defaults(),
        joint_position=joint_position,
        state_position=state_position,
        joint_sensitivity=0.1,
        state_sensitivity=-0.5,
        goal_value=0.6,
        prediction_duration=0.75,
    )


# %% the row of a single constraint


class TestTerminalStatePredictionRow:
    """
    The QP row the strategy builds from a linear state rate.
    """

    def test_row_predicts_the_terminal_state_of_a_rollout(
        self, *, linear_state_rate_setup: LinearStateRateSetup
    ) -> None:
        """
        For a linear rate, the free response plus the row times the joint velocities is
        the state a rollout with those velocities reaches at the end of the window.
        """
        setup = linear_state_rate_setup
        config = setup.config
        constraint = setup.constraint()
        joint_velocities = [
            0.3 * (block + 1) for block in range(config.control_horizon)
        ]

        matrix = np.array(
            setup.strategy(constraints=[constraint]).create_matrix().evaluate()
        ).flatten()
        free_response = constraint.predicted_value(config=config).evaluate()[0]

        steps = constraint.prediction_steps(config=config)
        assert matrix[config.control_horizon :] == pytest.approx(
            [0.0] * config.prediction_horizon
        )
        assert free_response + matrix[: config.control_horizon] @ np.array(
            joint_velocities
        ) == pytest.approx(
            setup.rollout(steps=steps, joint_velocities=joint_velocities)
        )

    def test_equality_bound_is_goal_minus_free_response(
        self, *, linear_state_rate_setup: LinearStateRateSetup
    ) -> None:
        """
        The bound is the terminal prediction error with the joint held.
        """
        setup = linear_state_rate_setup

        bound = (
            setup.strategy(constraints=[setup.constraint()])
            .create_equality_bounds()
            .evaluate()[0]
        )

        assert bound == pytest.approx(
            setup.goal_value
            - setup.rollout(
                steps=setup.constraint().prediction_steps(config=setup.config),
                joint_velocities=[],
            )
        )


# %% predicting beyond the control window


class TestPredictionWindow:
    """
    The row predicts the state over the constraint's prediction duration, not over the
    control horizon the velocities span.
    """

    def test_equality_bound_is_capped_to_the_prediction_window(
        self, *, linear_state_rate_setup: LinearStateRateSetup
    ) -> None:
        """
        The cap is what the state can change within the prediction window.
        """
        setup = linear_state_rate_setup
        constraint = setup.constraint(name="far_goal", goal_value=5.0)

        bound = (
            setup.strategy(constraints=[constraint])
            .create_equality_bounds()
            .evaluate()[0]
        )

        assert bound == pytest.approx(
            setup.reach(
                velocity=constraint.cruise_velocity,
                steps=constraint.prediction_steps(config=setup.config),
            )
        )


# %% linearized state model behind the row


@dataclass(kw_only=True)
class FlowingPourSetup:
    """
    A pouring container whose tilt and fill are degrees of freedom of a world, at an
    operating point at which liquid flows.
    """

    world: World
    """
    The world holding the tilt and the fill.
    """

    tilt_connection: ScrewAxisConnection
    """
    The joint tilting the container.
    """

    fill_connection: ScrewAxisConnection
    """
    The passive degree of freedom holding the fill level.
    """

    equation: PouringEquation
    """
    The drain of the pouring container.
    """

    lip_offset: float
    """
    Horizontal distance from the container's tilt axis to its lip, in metres.
    """

    config: QPControllerConfig
    """
    The controller the linearized model steps with.
    """

    prediction_steps: int
    """
    State steps of the far-looking model, more than its control horizon.
    """

    @property
    def fill_velocity(self) -> sm.Scalar:
        """
        The container's fill velocity over the tilt and fill of the world.
        """
        return self.equation.fill_velocity(
            tilt=self.tilt_connection.dof.variables.position,
            fill=self.fill_connection.dof.variables.position,
            lip_offset=self.lip_offset,
        )

    def model(self) -> LinearizedScalarStateModel:
        """
        :return: The fill velocity linearized at the world's current state.
        """
        return LinearizedScalarStateModel(
            state_value=self.fill_connection.dof.variables.position,
            state_velocity=self.fill_velocity,
            config=self.config,
            prediction_steps=self.prediction_steps,
        )

    def held_tilt_rollout(self, *, steps: int) -> float:
        """
        :return: The fill after a forward-Euler rollout of the nonlinear fill velocity
            with the tilt held; the world's state is left as it was.
        """
        start = self.fill_connection.position
        time_step = self.config.control_time_step.total_seconds()
        fill_velocity = self.fill_velocity
        for _ in range(steps):
            fill = (
                self.fill_connection.position + time_step * fill_velocity.evaluate()[0]
            )
            JointState.from_mapping(mapping={self.fill_connection: fill}).apply_to(
                world=self.world
            )
        JointState.from_mapping(mapping={self.fill_connection: start}).apply_to(
            world=self.world
        )
        return fill

    def expected_lookahead_weights(self, *, decay: float) -> list[float]:
        """
        :return: ``sum_{k=0}^{N-2-i} decay^k`` for every velocity block ``i``.
        """
        return [
            sum(decay**power for power in range(self.prediction_steps - 1 - block))
            for block in range(self.config.control_horizon)
        ]


@pytest.fixture
def flowing_pour_setup() -> FlowingPourSetup:
    """
    A container pouring at a tilt well above its onset.
    """
    world = World()
    with world.modify_world():
        world.add_body(body=Body(name=PrefixedName(name="map")))
    tilt_connection = _prismatic_connection(world=world, name="tilt_body")
    fill_connection = _prismatic_connection(world=world, name="fill_body")
    JointState.from_mapping(
        mapping={tilt_connection: 1.3, fill_connection: 0.8}
    ).apply_to(world=world)
    return FlowingPourSetup(
        world=world,
        tilt_connection=tilt_connection,
        fill_connection=fill_connection,
        equation=PouringEquation(container_height=0.2, outflow_rate_constant=1.0),
        lip_offset=0.04,
        config=QPControllerConfig.create_with_simulation_defaults(),
        prediction_steps=12,
    )


class TestPredictionBeyondTheControlWindow:
    """
    With more predicted state steps than control steps the model predicts the state
    after the joints have come to rest.
    """

    def test_free_response_matches_held_tilt_rollout_over_the_prediction_window(
        self, *, flowing_pour_setup: FlowingPourSetup
    ) -> None:
        """
        The free response follows the held-tilt rollout over the whole window, not only
        over the control window.
        """
        setup = flowing_pour_setup

        predicted = setup.model().free_response().evaluate()[0]

        assert predicted == pytest.approx(
            setup.held_tilt_rollout(steps=setup.prediction_steps), abs=1e-2
        )
        assert predicted != pytest.approx(
            setup.held_tilt_rollout(steps=setup.config.control_horizon), abs=1e-3
        )

    def test_lookahead_weights_count_the_state_steps_after_each_block(
        self, *, flowing_pour_setup: FlowingPourSetup
    ) -> None:
        """
        Every weight counts the predicted state steps after its block, so the last block
        is no longer weightless.
        """
        setup = flowing_pour_setup
        model = setup.model()
        decay = model.decay.evaluate()[0]

        weights = [weight.evaluate()[0] for weight in model.lookahead_weights()]

        assert weights == pytest.approx(setup.expected_lookahead_weights(decay=decay))
        assert weights[-1] > 0.0


# %% a source the predicted receiver feeds on


@dataclass(kw_only=True)
class FedReceiverSetup:
    """
    The linear setup's state as a receiver fed by a source that drains with the joint:
    ``ṡ = -k·q·s`` and ``ẋ = k·q·s``.
    """

    joint_and_receiver: LinearStateRateSetup
    """
    The joint and the receiver's state.
    """

    source_variable: sm.FloatVariable
    """
    The source's fill, a passive state the receiver's rate depends on.
    """

    source_position: float
    """
    Fill of the source at the operating point.
    """

    drain_constant: float
    """
    Share of the source draining per second and per unit of joint position.
    """

    @property
    def source_velocity(self) -> sm.Scalar:
        """
        The source's own fill rate ``-k·q·s``.
        """
        return (
            -sm.Scalar(self.drain_constant)
            * self.joint_and_receiver.joint_degree_of_freedom.variables.position
            * self.source_variable
        )

    @property
    def coupled_source(self) -> CoupledState:
        """
        The source as a state coupled to the receiver's prediction.
        """
        return CoupledState(
            variable=self.source_variable, velocity=self.source_velocity
        )

    def constraint(
        self, *, coupled_states: list[CoupledState], goal_value: float
    ) -> TerminalStatePredictionConstraint:
        """
        :return: A terminal constraint on the receiver over its rate ``k·q·s``.
        """
        return TerminalStatePredictionConstraint(
            name="receiver_goal",
            expression=-self.source_velocity,
            quadratic_weight=1.0,
            cruise_velocity=1.0,
            velocity_scale=1.0,
            enforcement_strategy=TerminalStatePredictionStrategy,
            state_variable=self.joint_and_receiver.state_degree_of_freedom.variables.position,
            goal_value=goal_value,
            prediction_duration=self.joint_and_receiver.prediction_duration,
            coupled_states=coupled_states,
        )

    def held_joint_recursion(self, *, steps: int) -> float:
        """
        :return: The receiver's fill after the given held-joint Euler steps, the
            source draining along.
        """
        setup = self.joint_and_receiver
        time_step = setup.config.control_time_step.total_seconds()
        source, receiver = self.source_position, setup.state_position
        rate = self.drain_constant * setup.joint_position
        for _ in range(steps):
            source, receiver = (
                source - time_step * rate * source,
                receiver + time_step * rate * source,
            )
        return receiver


@pytest.fixture
def fed_receiver_setup(
    linear_state_rate_setup: LinearStateRateSetup,
) -> FedReceiverSetup:
    """
    The linear setup's joint and state, with a source the state is fed from.
    """
    source_position = 0.8
    source_connection = _prismatic_connection(
        world=linear_state_rate_setup.world, name="source_body"
    )
    JointState.from_mapping(mapping={source_connection: source_position}).apply_to(
        world=linear_state_rate_setup.world
    )
    return FedReceiverSetup(
        joint_and_receiver=linear_state_rate_setup,
        source_variable=source_connection.dof.variables.position,
        source_position=source_position,
        drain_constant=2.0,
    )


class TestCoupledSourceInThePrediction:
    """
    A receiver's prediction lets the source it feeds on drain over the window instead of
    holding the source's current outflow.
    """

    def test_coupled_free_response_follows_both_states(
        self, *, fed_receiver_setup: FedReceiverSetup
    ) -> None:
        """
        The coupled system is linear in its states here, so the prediction equals the
        held-joint recursion of source and receiver together.
        """
        setup = fed_receiver_setup
        config = setup.joint_and_receiver.config
        constraint = setup.constraint(
            coupled_states=[setup.coupled_source],
            goal_value=setup.joint_and_receiver.goal_value,
        )

        predicted = constraint.predicted_value(config=config).evaluate()[0]

        assert predicted == pytest.approx(
            setup.held_joint_recursion(steps=constraint.prediction_steps(config=config))
        )
