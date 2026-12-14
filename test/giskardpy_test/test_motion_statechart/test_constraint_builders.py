from dataclasses import dataclass

import numpy as np
import pytest
from typing_extensions import Callable

from krrood_spatial_math.spatial_types import (
    AxisAngle,
    Point3Dimensional,
    RotationMatrix,
    Vector3Dimensional,
)

from giskardpy.motion_statechart.constraint_builders import GeometricConstraintBuilder
from giskardpy.motion_statechart.graph_node import MotionNodeArtifacts
from giskardpy.motion_statechart.weights import VelocityScale
from giskardpy.qp.constraint_collection import ConstraintCollection
from giskardpy.qp.enforcement_strategy import IntegralStrategy
from giskardpy.qp.qp_controller_config import QPControllerConfig

ROTATION_CRUISE_VELOCITY = 0.1
"""
Cruise velocity of the rotation goals built in these tests, in rad/s.
"""


def controller_config() -> QPControllerConfig:
    """
    The controller configuration the bounds in these tests are evaluated with.
    """
    return QPControllerConfig(target_frequency=20, prediction_horizon=10)


def capped_equality_bounds(
    collection: ConstraintCollection,
) -> tuple[np.ndarray, float]:
    """
    Evaluates the bounds an integral strategy enforces for the collection's equality
    constraints.

    :return: The capped bounds, and the reachable change of the first constraint.
    """
    strategy = IntegralStrategy(
        degrees_of_freedom=[],
        constraints=collection.equality_constraints,
        qp_controller_config=controller_config(),
    )
    reachable_change = (
        strategy.reachable_change_of_constraint(constraint=strategy.constraints[0])
        .to_np()
        .item()
    )
    return strategy.create_equality_bounds().to_np(), reachable_change


def test_point_goal_writes_three_equality_constraints():
    collection = ConstraintCollection()
    builder = GeometricConstraintBuilder(collection=collection)
    builder.add_point_goal_constraints(
        frame_P_current=Point3Dimensional(0.0, 0.0, 0.0),
        frame_P_goal=Point3Dimensional(1.0, 2.0, 3.0),
        cruise_velocity=0.1,
        quadratic_weight=1.0,
        name="goal",
    )
    assert len(collection.equality_constraints) == 3
    assert len(collection.inequality_constraints) == 0


def test_point_goal_caps_the_length_of_its_error_and_keeps_its_direction():
    error = np.array([1.0, 0.3, 0.0])
    collection = ConstraintCollection()
    GeometricConstraintBuilder(collection=collection).add_point_goal_constraints(
        frame_P_current=Point3Dimensional(0.0, 0.0, 0.0),
        frame_P_goal=Point3Dimensional(*error),
        cruise_velocity=0.1,
        quadratic_weight=1.0,
    )

    bounds, reachable_change = capped_equality_bounds(collection)

    assert np.linalg.norm(bounds) == pytest.approx(reachable_change)
    assert np.allclose(bounds / np.linalg.norm(bounds), error / np.linalg.norm(error))


def test_rotation_goal_writes_three_equality_constraints():
    collection = ConstraintCollection()
    builder = GeometricConstraintBuilder(collection=collection)
    builder.add_rotation_goal_constraints(
        frame_R_current=RotationMatrix(),
        frame_R_goal=RotationMatrix.from_axis_angle(
            axis_angle=AxisAngle(Vector3Dimensional.Z(), 0.5)
        ),
        cruise_velocity=0.1,
        quadratic_weight=1.0,
        name="goal",
    )
    assert len(collection.equality_constraints) == 3
    assert len(collection.inequality_constraints) == 0


def test_yaw_goal_writes_one_equality_constraint():
    collection = ConstraintCollection()
    builder = GeometricConstraintBuilder(collection=collection)
    builder.add_yaw_goal_constraint(
        frame_R_current=RotationMatrix(),
        frame_R_goal=RotationMatrix.from_rpy(roll=0.2, pitch=-0.1, yaw=0.5),
        cruise_velocity=0.1,
        quadratic_weight=1.0,
        name="goal",
    )
    assert len(collection.equality_constraints) == 1
    assert len(collection.inequality_constraints) == 0


def rotation_goal_bounds(
    add_rotation_goal: Callable[..., None], angle: float
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Builds a rotation goal about the z-axis and evaluates its bounds.

    :param add_rotation_goal: The method of :class:`GeometricConstraintBuilder` adding
        the goal's constraints.
    :param angle: How far the goal is rotated away from the current orientation.
    :return: The uncapped bounds, the capped bounds, and the reachable change.
    """
    collection = ConstraintCollection()
    add_rotation_goal(
        GeometricConstraintBuilder(collection=collection),
        frame_R_current=RotationMatrix(),
        frame_R_goal=RotationMatrix.from_axis_angle(
            axis_angle=AxisAngle(Vector3Dimensional.Z(), angle)
        ),
        cruise_velocity=ROTATION_CRUISE_VELOCITY,
        quadratic_weight=1.0,
    )
    uncapped = np.array(
        [c.bound.to_np().item() for c in collection.equality_constraints]
    )
    capped, reachable_change = capped_equality_bounds(collection)
    return uncapped, capped, reachable_change


def test_rotation_goal_caps_the_angle_it_demands():
    """
    The bounds are in units of the half angle, so the cap is applied to the angle:

    a far away goal demands a rotation of exactly twice the reachable change.
    """
    uncapped, capped, reachable_change = rotation_goal_bounds(
        GeometricConstraintBuilder.add_rotation_goal_constraints, np.pi / 2
    )
    half_angle = np.arcsin(np.linalg.norm(uncapped))

    remaining_half_angle = np.arcsin(np.linalg.norm(uncapped) - np.linalg.norm(capped))

    assert remaining_half_angle == pytest.approx(half_angle - reachable_change)


def test_rotation_goal_demands_the_angle_its_cruise_velocity_executes():
    """
    A far away goal demands the rotation that the robot executes at the reference
    velocity within the control horizon.
    """
    uncapped, capped, _ = rotation_goal_bounds(
        GeometricConstraintBuilder.add_rotation_goal_constraints, np.pi / 2
    )
    half_angle = np.arcsin(np.linalg.norm(uncapped))
    remaining_half_angle = np.arcsin(np.linalg.norm(uncapped) - np.linalg.norm(capped))
    config = controller_config()

    assert 2 * (half_angle - remaining_half_angle) == pytest.approx(
        ROTATION_CRUISE_VELOCITY
        * config.control_time_step.total_seconds()
        * config.control_horizon
        / config.executed_to_mean_velocity_ratio
    )


def test_rotation_goal_within_reach_is_not_capped():
    uncapped, capped, reachable_change = rotation_goal_bounds(
        GeometricConstraintBuilder.add_rotation_goal_constraints, 0.01
    )

    assert 0.01 < 2 * reachable_change
    assert np.allclose(capped, uncapped)


# %% yaw goal bounds


def test_yaw_goal_demands_the_angle_to_the_goal_the_shorter_way_round():
    """
    A goal three quarters of a turn away counterclockwise demands a quarter turn
    clockwise.
    """
    uncapped, _, _ = rotation_goal_bounds(
        GeometricConstraintBuilder.add_yaw_goal_constraint, 3 * np.pi / 2
    )

    assert uncapped == pytest.approx([-np.pi / 2])


def test_yaw_goal_caps_the_angle_it_demands_to_the_reachable_change():
    """
    A far away goal demands the angle that the robot turns at its cruise velocity within
    the control horizon, which is the reachable change of the constraint.
    """
    _, capped, reachable_change = rotation_goal_bounds(
        GeometricConstraintBuilder.add_yaw_goal_constraint, np.pi / 2
    )

    assert capped == pytest.approx([reachable_change])


def test_yaw_goal_half_a_turn_away_demands_as_much_as_a_closer_one():
    """
    A goal just short of half a turn away, where the shorter way round is about to
    change sides, demands the same capped angle as a quarter turn.
    """
    _, close, _ = rotation_goal_bounds(
        GeometricConstraintBuilder.add_yaw_goal_constraint, np.pi / 2
    )
    _, half_a_turn, _ = rotation_goal_bounds(
        GeometricConstraintBuilder.add_yaw_goal_constraint, np.pi - 0.001
    )

    assert half_a_turn == pytest.approx(close)


def test_yaw_goal_within_reach_is_not_capped():
    """
    A goal closer than the reachable change demands exactly the angle to it.
    """
    uncapped, capped, reachable_change = rotation_goal_bounds(
        GeometricConstraintBuilder.add_yaw_goal_constraint, 0.01
    )

    assert 0.01 < reachable_change
    assert np.allclose(capped, uncapped)


def test_yaw_goal_is_scaled_like_an_angle():
    """
    The error of a yaw goal is the angle itself, so its velocity scale is that of a
    rotation, not of a quaternion error.
    """
    collection = ConstraintCollection()
    GeometricConstraintBuilder(collection=collection).add_yaw_goal_constraint(
        frame_R_current=RotationMatrix(),
        frame_R_goal=RotationMatrix.from_rpy(yaw=0.5),
        cruise_velocity=ROTATION_CRUISE_VELOCITY,
        quadratic_weight=1.0,
    )

    assert collection.equality_constraints[0].velocity_scale == pytest.approx(
        VelocityScale.ROTATION
    )


def test_node_artifacts_geometry_writes_into_its_constraints():
    artifacts = MotionNodeArtifacts()
    artifacts.geometry.add_point_goal_constraints(
        frame_P_current=Point3Dimensional(0.0, 0.0, 0.0),
        frame_P_goal=Point3Dimensional(1.0, 2.0, 3.0),
        cruise_velocity=0.1,
        quadratic_weight=1.0,
        name="goal",
    )
    assert len(artifacts.constraints.equality_constraints) == 3


# %% weight normalization


@pytest.fixture(
    params=[
        GeometricConstraintBuilder.add_point_goal_constraints,
        GeometricConstraintBuilder.add_vector_goal_constraints,
        GeometricConstraintBuilder.add_rotation_goal_constraints,
        GeometricConstraintBuilder.add_yaw_goal_constraint,
    ],
    ids=["point", "vector", "rotation", "yaw"],
)
def add_goal(request: pytest.FixtureRequest) -> Callable[..., None]:
    """
    :return: A method of :class:`GeometricConstraintBuilder` adding the constraints of a
        goal.
    """
    return request.param


@dataclass(kw_only=True)
class EnforcedGoal:
    """
    What an integral strategy makes of the constraints of a goal.
    """

    slack_weights: np.ndarray
    """
    The quadratic slack weight of every constraint.
    """

    capped_bounds: np.ndarray
    """
    The bound of every constraint, capped to what may be demanded within the control
    horizon.
    """

    @property
    def pull(self) -> np.ndarray:
        """
        How hard every constraint pulls on the joints while they are at rest, up to a
        factor all constraints share.
        """
        return self.slack_weights * self.capped_bounds


def enforced_goal(
    add_goal: Callable[..., None], cruise_velocity: float, distance: float
) -> EnforcedGoal:
    """
    Builds a goal and evaluates it with an integral strategy.

    :param add_goal: The method of :class:`GeometricConstraintBuilder` adding the goal's
        constraints.
    :param cruise_velocity: The cruise velocity of the goal.
    :param distance: How far away the goal is, in meters or radians.
    :return: The goal as the integral strategy enforces it.
    """
    current_and_goal = {
        GeometricConstraintBuilder.add_point_goal_constraints: dict(
            frame_P_current=Point3Dimensional(0.0, 0.0, 0.0),
            frame_P_goal=Point3Dimensional(distance, 0.0, 0.0),
        ),
        GeometricConstraintBuilder.add_vector_goal_constraints: dict(
            frame_V_current=Vector3Dimensional.X(),
            frame_V_goal=Vector3Dimensional(np.cos(distance), np.sin(distance), 0.0),
        ),
        GeometricConstraintBuilder.add_rotation_goal_constraints: dict(
            frame_R_current=RotationMatrix(),
            frame_R_goal=RotationMatrix.from_axis_angle(
                axis_angle=AxisAngle(Vector3Dimensional.Z(), distance)
            ),
        ),
        GeometricConstraintBuilder.add_yaw_goal_constraint: dict(
            frame_R_current=RotationMatrix(),
            frame_R_goal=RotationMatrix.from_axis_angle(
                axis_angle=AxisAngle(Vector3Dimensional.Z(), distance)
            ),
        ),
    }
    collection = ConstraintCollection()
    add_goal(
        GeometricConstraintBuilder(collection=collection),
        **current_and_goal[add_goal],
        cruise_velocity=cruise_velocity,
        quadratic_weight=1.0,
    )
    strategy = IntegralStrategy(
        degrees_of_freedom=[],
        constraints=collection.equality_constraints,
        qp_controller_config=controller_config(),
    )
    return EnforcedGoal(
        slack_weights=strategy.create_slack_variables().quadratic_weights.to_np(),
        capped_bounds=strategy.create_equality_bounds().to_np(),
    )


def test_slowing_down_a_goal_within_reach_does_not_change_its_weight(add_goal):
    slow = enforced_goal(add_goal, cruise_velocity=0.05, distance=0.005)
    fast = enforced_goal(add_goal, cruise_velocity=0.5, distance=0.005)

    assert np.allclose(slow.slack_weights, fast.slack_weights)


def test_slowing_down_a_goal_out_of_reach_does_not_change_how_hard_it_pulls(add_goal):
    slow = enforced_goal(add_goal, cruise_velocity=0.05, distance=0.5)
    fast = enforced_goal(add_goal, cruise_velocity=0.5, distance=0.5)

    assert np.allclose(slow.pull, fast.pull)


def test_a_quaternion_error_is_normalized_by_how_fast_it_changes_with_the_angle():
    """
    Each quaternion error of a rotation goal has the velocity scale of a rotation,
    converted by how much the error changes per radian turned.
    """
    collection = ConstraintCollection()
    GeometricConstraintBuilder(collection=collection).add_rotation_goal_constraints(
        frame_R_current=RotationMatrix(),
        frame_R_goal=RotationMatrix.from_axis_angle(
            axis_angle=AxisAngle(Vector3Dimensional.Z(), 0.5)
        ),
        cruise_velocity=ROTATION_CRUISE_VELOCITY,
        quadratic_weight=1.0,
    )

    expected = (
        VelocityScale.ROTATION * GeometricConstraintBuilder.quaternion_error_per_radian
    )
    assert [c.velocity_scale for c in collection.equality_constraints] == [
        pytest.approx(expected)
    ] * len(collection.equality_constraints)
