"""
Tests for the MuJoCo actuator a position servo becomes, for a servoed joint being driven
rather than teleported, and for a joint without a servo being left to the physics.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

import mujoco
import pytest

from ...pytest_environment import runs_in_continuous_integration

from semantic_digital_twin.adapters.exceptions import (
    DegreeOfFreedomWithoutPositionServoError,
)
from semantic_digital_twin.adapters.multi_sim import (
    MujocoActuator,
    MujocoBuilder,
    MujocoSim,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Vector3Dimensional,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connection_properties import (
    ServoGains,
    VelocityServoGains,
)
from semantic_digital_twin.world_description.connections import (
    FixedConnection,
    ScrewAxisConnection,
)
from semantic_digital_twin.world_description.degree_of_freedom import (
    DegreeOfFreedom,
    DegreeOfFreedomLimits,
)
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import (
    Body,
    PositionServo,
    VelocityServo,
)

# %% the servo's actuator


def test_the_servo_actuator_is_a_pd_law_clamped_to_the_joints_range():
    gains = ServoGains(stiffness=100.0, damping=10.0, torque_limit=5.0)
    degree_of_freedom = DegreeOfFreedom(
        name=PrefixedName(name="hinge"),
        limits=DegreeOfFreedomLimits.from_position_range_and_speed(
            lower_position=-1.0, upper_position=1.0
        ),
    )
    servo = PositionServo(name=PrefixedName(name="hinge_servo"), gains=gains)
    servo.add_dof(dof=degree_of_freedom)

    actuator = MujocoActuator.create_servo(servo=servo)

    assert actuator.gain_type == mujoco.mjtGain.mjGAIN_FIXED
    assert actuator.gain_parameters[0] == gains.stiffness
    assert actuator.bias_type == mujoco.mjtBias.mjBIAS_AFFINE
    assert actuator.bias_parameters[:3] == [0.0, -gains.stiffness, -gains.damping]
    assert actuator.control_range == [-1.0, 1.0]
    assert actuator.force_range == [-gains.torque_limit, gains.torque_limit]


def test_the_velocity_servo_actuator_pushes_against_the_velocity_error():
    gains = VelocityServoGains(damping=10.0, torque_limit=5.0)
    servo = VelocityServo(name=PrefixedName(name="wheel_servo"), gains=gains)
    servo.add_dof(dof=DegreeOfFreedom(name=PrefixedName(name="wheel")))

    actuator = MujocoActuator.create_velocity_servo(servo=servo)

    assert actuator.gain_type == mujoco.mjtGain.mjGAIN_FIXED
    assert actuator.gain_parameters[0] == gains.damping
    assert actuator.bias_type == mujoco.mjtBias.mjBIAS_AFFINE
    assert actuator.bias_parameters[:3] == [0.0, 0.0, -gains.damping]
    assert actuator.control_limited == mujoco.mjtLimited.mjLIMITED_FALSE
    assert actuator.force_range == [-gains.torque_limit, gains.torque_limit]


# %% a servoed pendulum


@dataclass(kw_only=True)
class PendulumWorld:
    """
    A world with one hinge, and the handles a test needs.
    """

    world: World
    """
    The world itself.
    """

    hinge: ScrewAxisConnection
    """
    The hinge.
    """

    mirrored_hinge: ScrewAxisConnection
    """
    A second hinge following the first with a negative multiplier, sharing its degree of
    freedom.
    """


def _pendulum_world() -> PendulumWorld:
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName(name="root"))
        world.add_body(body=root)
        base = Body(name=PrefixedName(name="base"))
        world.add_connection(connection=FixedConnection(parent=root, child=base))
        arm = Body(name=PrefixedName(name="arm"))
        mirrored_arm = Body(name=PrefixedName(name="mirrored_arm"))
        # the two arms hang at different heights so they never touch each other
        for body, height in ((arm, 0.0), (mirrored_arm, 0.1)):
            body.collision = ShapeCollection(
                shapes=[
                    Box(
                        origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                            x=0.1, z=height, reference_frame=body
                        ),
                        scale=Scale(x=0.2, y=0.02, z=0.02),
                    )
                ],
                reference_frame=body,
            )
        degree_of_freedom = DegreeOfFreedom(
            name=PrefixedName(name="hinge"),
            limits=DegreeOfFreedomLimits.from_position_range_and_speed(
                lower_position=-1.0, upper_position=1.0
            ),
        )
        world.add_degree_of_freedom(dof=degree_of_freedom)
        hinge = ScrewAxisConnection(
            screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                axis=Vector3Dimensional.Z(reference_frame=arm)
            ),
            name=PrefixedName(name="hinge"),
            parent=base,
            child=arm,
            raw_dof=degree_of_freedom,
        )
        world.add_connection(connection=hinge)
        mirrored_hinge = ScrewAxisConnection(
            screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                axis=Vector3Dimensional.Z(reference_frame=mirrored_arm)
            ),
            name=PrefixedName(name="mirrored_hinge"),
            parent=base,
            child=mirrored_arm,
            raw_dof=degree_of_freedom,
            multiplier=-1.0,
        )
        world.add_connection(connection=mirrored_hinge)
    return PendulumWorld(world=world, hinge=hinge, mirrored_hinge=mirrored_hinge)


def _servoed_pendulum_world() -> PendulumWorld:
    pendulum = _pendulum_world()
    servo = PositionServo(
        name=PrefixedName(name="hinge_servo"),
        gains=ServoGains(stiffness=50.0, damping=5.0, torque_limit=2.0),
    )
    servo.add_dof(dof=pendulum.hinge.raw_dof)
    with pendulum.world.modify_world():
        pendulum.world.add_actuator(actuator=servo)
    return pendulum


def test_a_position_servo_becomes_a_servo_actuator_on_the_degree_of_freedoms_joint(
    tmp_path,
):
    pendulum = _servoed_pendulum_world()

    builder = MujocoBuilder()
    builder.build_world(world=pendulum.world, file_path=str(tmp_path / "scene.xml"))

    [servo] = builder.spec.actuators
    assert servo.name == "hinge_servo"
    assert servo.target == "hinge"
    assert servo.trntype == mujoco.mjtTrn.mjTRN_JOINT
    assert servo.gainprm[0] == 50.0
    assert list(servo.forcerange) == [-2.0, 2.0]


def test_the_servo_of_a_joint_without_position_limits_leaves_its_control_unclamped():
    degree_of_freedom = DegreeOfFreedom(name=PrefixedName(name="continuous_hinge"))
    servo = PositionServo(
        name=PrefixedName(name="continuous_hinge_servo"),
        gains=ServoGains(stiffness=100.0, damping=10.0, torque_limit=5.0),
    )
    servo.add_dof(dof=degree_of_freedom)

    actuator = MujocoActuator.create_servo(servo=servo)

    assert actuator.control_limited == mujoco.mjtLimited.mjLIMITED_FALSE


def test_a_degree_of_freedom_without_a_servo_gets_no_actuator(tmp_path):
    pendulum = _pendulum_world()

    builder = MujocoBuilder()
    builder.build_world(world=pendulum.world, file_path=str(tmp_path / "scene.xml"))

    assert builder.spec.actuators == []


@pytest.mark.skipif(
    not runs_in_continuous_integration(), reason="MuJoCo tests only run in CI"
)
def test_a_servoed_joint_is_driven_towards_the_world_state_not_teleported():
    """
    Writing a servoed joint's position into the world hands the servo a set point:

    the joint then moves there through the physics, and the world shows the position the
    physics has reached.
    """
    pendulum = _servoed_pendulum_world()
    world = pendulum.world
    set_point = 0.5

    simulation = MujocoSim(world=world, headless=True)
    simulation.start_stepped_simulation()
    try:
        simulator = simulation.simulator
        world.state[pendulum.hinge.raw_dof.id].position = set_point
        world.notify_state_change()
        simulation.step_simulation(duration=timedelta(seconds=simulator.step_size))
        after_one_step = simulator.get_joint_value(joint_name="hinge").result
        simulation.step_simulation(duration=timedelta(seconds=2))
        settled = simulator.get_joint_value(joint_name="hinge").result
    finally:
        simulation.stop_simulation()

    assert 0.0 < after_one_step < set_point
    assert settled == pytest.approx(set_point, abs=0.02)
    assert world.state[pendulum.hinge.raw_dof.id].position == settled


@pytest.mark.skipif(
    not runs_in_continuous_integration(), reason="MuJoCo tests only run in CI"
)
def test_starting_the_simulation_holds_a_servoed_joint_where_the_world_has_it():
    """
    A freshly reset simulation leaves every control input at zero, so a joint the world
    holds elsewhere would rush to zero the moment the physics starts.
    """
    pendulum = _servoed_pendulum_world()
    world = pendulum.world
    with world.modify_world():
        world.state[pendulum.hinge.raw_dof.id].position = 0.7
    world.notify_state_change()

    simulation = MujocoSim(world=world, headless=True)
    simulation.start_stepped_simulation()
    try:
        simulation.step_simulation(duration=timedelta(seconds=1))
        held = simulation.simulator.get_joint_value(joint_name="hinge").result
    finally:
        simulation.stop_simulation()

    assert held == pytest.approx(0.7, abs=0.02)


# %% a joint without a servo


@pytest.mark.skipif(
    not runs_in_continuous_integration(), reason="MuJoCo tests only run in CI"
)
def test_the_simulation_leaves_an_environment_joint_to_the_physics():
    """
    A position the world gives a joint without a servo outside the robots, such as a
    controller's prediction of a door hinge, does not move the joint, and the world
    reads back where the physics holds it.
    """
    pendulum = _pendulum_world()
    world = pendulum.world
    simulation = MujocoSim(world=world, headless=True)
    simulation.start_stepped_simulation()
    try:
        simulator = simulation.simulator
        start = simulator.get_joint_value(joint_name="hinge").result
        world.state[pendulum.hinge.raw_dof.id].position = 0.5
        world.notify_state_change()
        simulation.step_simulation(duration=timedelta(seconds=simulator.step_size))
        after_one_step = simulator.get_joint_value(joint_name="hinge").result
    finally:
        simulation.stop_simulation()

    assert after_one_step == pytest.approx(start)
    assert world.state[pendulum.hinge.raw_dof.id].position == after_one_step


# %% a servoed joint commanded like a controller does


@pytest.mark.skipif(
    not runs_in_continuous_integration(), reason="MuJoCo tests only run in CI"
)
def test_a_servoed_joint_stops_where_its_commands_stop():
    """
    A controller moves a joint by a velocity in every control period, from where the
    world shows it, and stops commanding once the world shows the joint at its target:

    the joint then stays there, rather than running on by the distance it trailed behind
    its set point.
    """
    pendulum = _servoed_pendulum_world()
    world = pendulum.world
    degree_of_freedom = pendulum.hinge.raw_dof
    control_period = timedelta(milliseconds=10)
    velocity = 0.5
    target = 0.5

    simulation = MujocoSim(world=world, headless=True)
    simulation.start_stepped_simulation()
    try:
        while world.state[degree_of_freedom.id].position < target:
            world.state[degree_of_freedom.id].velocity = velocity
            world.state[degree_of_freedom.id].position += (
                velocity * control_period.total_seconds()
            )
            world.notify_state_change()
            simulation.step_simulation(duration=control_period)
        world.state[degree_of_freedom.id].velocity = 0.0
        world.notify_state_change()
        simulation.step_simulation(duration=timedelta(seconds=1))
    finally:
        simulation.stop_simulation()

    assert world.state[degree_of_freedom.id].position == pytest.approx(target, abs=0.01)


# %% a servoed joint commanded to an absolute set point


@pytest.mark.skipif(
    not runs_in_continuous_integration(), reason="MuJoCo tests only run in CI"
)
def test_a_servo_commanded_to_a_set_point_takes_it_as_it_is_while_the_world_shows_the_joint():
    """
    Commanding a servo directly hands it the set point itself, however far the joint has
    trailed behind the previous one, and leaves the world showing where the physics has
    the joint.
    """
    pendulum = _servoed_pendulum_world()
    world = pendulum.world
    degree_of_freedom = pendulum.hinge.raw_dof
    first_set_point = 0.3
    second_set_point = 0.5

    simulation = MujocoSim(world=world, headless=True)
    simulation.start_stepped_simulation()
    try:
        simulation.synchronizer.command_position_servos(
            set_points={degree_of_freedom: first_set_point}
        )
        simulation.step_simulation(duration=timedelta(milliseconds=20))
        shown_while_moving = world.state[degree_of_freedom.id].position
        simulation.synchronizer.command_position_servos(
            set_points={degree_of_freedom: second_set_point}
        )
        simulation.step_simulation(duration=timedelta(seconds=2))
        settled = simulation.simulator.get_joint_value(joint_name="hinge").result
    finally:
        simulation.stop_simulation()

    assert 0.0 < shown_while_moving < first_set_point
    assert settled == pytest.approx(second_set_point, abs=0.02)
    assert world.state[degree_of_freedom.id].position == settled


@pytest.mark.skipif(
    not runs_in_continuous_integration(), reason="MuJoCo tests only run in CI"
)
def test_commanding_a_degree_of_freedom_without_a_position_servo_is_refused():
    pendulum = _pendulum_world()
    simulation = MujocoSim(world=pendulum.world, headless=True)

    with pytest.raises(DegreeOfFreedomWithoutPositionServoError):
        simulation.synchronizer.command_position_servos(
            set_points={pendulum.hinge.raw_dof: 0.5}
        )


# %% a servoed joint blocked by an obstacle


def _blocked_servoed_pendulum_world() -> PendulumWorld:
    """
    :return: A servoed pendulum with a post fixed in the way of its arm, which stops the
        arm at about 0.26 rad when it turns towards positive angles.
    """
    pendulum = _servoed_pendulum_world()
    world = pendulum.world
    base = pendulum.hinge.parent
    with world.modify_world():
        post = Body(name=PrefixedName(name="post"))
        post.collision = ShapeCollection(
            shapes=[Box(scale=Scale(x=0.02, y=0.02, z=0.04))], reference_frame=post
        )
        world.add_connection(
            connection=FixedConnection(
                parent=base,
                child=post,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=0.15, y=0.06, reference_frame=base
                ),
            )
        )
    return pendulum


@pytest.mark.skipif(
    not runs_in_continuous_integration(), reason="MuJoCo tests only run in CI"
)
def test_a_blocked_servoed_joint_shows_where_the_physics_stopped_it():
    """
    An obstacle in the way stops the joint short of its set point, and the world shows
    the joint where it is stuck, not where it was commanded to.
    """
    pendulum = _blocked_servoed_pendulum_world()
    world = pendulum.world
    set_point = 0.5

    simulation = MujocoSim(world=world, headless=True)
    simulation.start_stepped_simulation()
    try:
        world.state[pendulum.hinge.raw_dof.id].position = set_point
        world.notify_state_change()
        simulation.step_simulation(duration=timedelta(seconds=2))
        stuck = simulation.simulator.get_joint_value(joint_name="hinge").result
    finally:
        simulation.stop_simulation()

    assert stuck < set_point - 0.1
    assert world.state[pendulum.hinge.raw_dof.id].position == stuck


@pytest.mark.skipif(
    not runs_in_continuous_integration(), reason="MuJoCo tests only run in CI"
)
def test_a_blocked_servoed_joint_keeps_being_pushed_towards_its_set_point():
    """
    While the joint is stuck, a command moving it further from where the world shows it
    moves the servo's set point by the same amount, so the servo keeps pushing.
    """
    pendulum = _blocked_servoed_pendulum_world()
    world = pendulum.world
    degree_of_freedom = pendulum.hinge.raw_dof
    set_point = 0.5
    further = 0.1

    simulation = MujocoSim(world=world, headless=True)
    simulation.start_stepped_simulation()
    try:
        world.state[degree_of_freedom.id].position = set_point
        world.notify_state_change()
        simulation.step_simulation(duration=timedelta(seconds=1))
        world.state[degree_of_freedom.id].position += further
        world.notify_state_change()
        simulation.step_simulation(duration=timedelta(seconds=1))
        control = simulation.simulator.get_actuator(
            actuator_name="hinge_servo"
        ).result.ctrl[0]
    finally:
        simulation.stop_simulation()

    assert control == pytest.approx(set_point + further)
