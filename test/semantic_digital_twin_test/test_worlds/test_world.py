"""
Tests of the world: its kinematic structure, its state and their changes.
"""

from __future__ import annotations

import gc
import os
import subprocess
import sys
import threading
from copy import deepcopy
from dataclasses import dataclass, field
from uuid import UUID, uuid4

import numpy as np
import pytest
from numpy.testing import assert_raises

from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.callbacks.callback import (
    ModelChangeCallback,
    StateChangeCallback,
)
from semantic_digital_twin.datastructures.joint_state import JointState
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.exceptions import (
    DuplicateWorldEntityError,
    MismatchingPublishChangesAttribute,
    UsageError,
    MissingWorldModificationContextError,
    DofNotInWorldStateError,
    WrongWorldModelVersion,
    NonMonotonicTimeError,
    PartiallyAppliedWorldModificationError,
    WorldEntityNotFoundError,
    WorldEntityWithIDBelongsToAnotherWorld,
    AlreadyBelongsToAWorldError,
    WorldHasNoUniqueRootError,
)
from semantic_digital_twin.robots.minimal_robot import MinimalRobot
from semantic_digital_twin.robots.pr2 import PR2, PR2Joint
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Handle,
    Milk,
    Drawer,
)
from krrood_spatial_math.embedded_plane import EmbeddedPlane
from krrood_spatial_math.exceptions import FramesOfDifferentSpacesError
from krrood_spatial_math.space import EuclideanSpace
from krrood_spatial_math.spatial_types import Vector3Dimensional
from semantic_digital_twin.world_description.derivatives import (
    Derivatives,
    DerivativeMap,
)

from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
    RotationMatrix,
)
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional
from semantic_digital_twin.testing import StateChangeCounter, world_setup  # noqa: F401
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    ScrewAxisConnection,
    Connection6DoF,
    DifferentialDrive,
    FixedConnection,
    OmniDrive,
    WheeledDrive,
)
from semantic_digital_twin.world_description.degree_of_freedom import (
    DegreeOfFreedom,
    DegreeOfFreedomLimits,
    PositionLimitSide,
)
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import (
    SemanticAnnotation,
    Body,
    Actuator,
    WorldEntityWithClassBasedID,
    WorldEntityWithID,
)
from semantic_digital_twin.world_description.world_modification import (
    AddConnectionModification,
    AddKinematicStructureEntityModification,
    AttributeUpdateModification,
    MoveBranchModification,
    RemoveConnectionModification,
    RemoveKinematicStructureEntityModification,
)
from semantic_digital_twin.world_description.world_state import (
    WorldStateTrajectory,
    WorldState,
)
from semantic_digital_twin.world_description.world_state_trajectory_plotter import (
    WorldStateTrajectoryPlotter,
)


def test_create_with_root_body_names_the_root_from_a_given_prefixed_name():
    world = World.create_with_root_body(root_body_name="kitchen")
    assert world.root.name == PrefixedName(name="kitchen")


def test_create_with_root_body_defaults_the_root_name_to_map():
    world = World.create_with_root_body()
    assert world.root.name == PrefixedName(name="map")


def test_force_root_name_renames_the_root_body():
    world = World.create_with_root_body(root_body_name="map")
    world.force_root_name(name=PrefixedName(name="odom"))
    assert world.root.name == PrefixedName(name="odom")


def test_force_root_name_preserves_root_identity_and_children(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup
    root_id = world.root.id
    bf_connection_before = world.get_connection(parent=world.root, child=bf)

    world.force_root_name(name=PrefixedName(name="new_root", prefix="world"))

    assert world.root.id == root_id
    assert world.root.name == PrefixedName(name="new_root", prefix="world")
    assert world.get_connection(parent=world.root, child=bf) is bf_connection_before
    assert (
        world.get_kinematic_structure_entity_by_name(name=PrefixedName(name="bf")) is bf
    )


def test_force_root_name_records_an_attribute_update_modification():
    world = World.create_with_root_body(root_body_name="map")
    root_id = world.root.id

    world.force_root_name(name=PrefixedName(name="odom"))

    last_block = world._model_manager.model_modification_blocks[-1]
    attribute_updates = [
        modification
        for modification in last_block.modifications
        if isinstance(modification, AttributeUpdateModification)
        and modification.entity_id == root_id
    ]
    assert len(attribute_updates) == 1


def test_set_state(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup
    c1: ScrewAxisConnection = world.get_connection(parent=l1, child=l2)
    c1.position = 1.0
    assert c1.position == 1.0
    c2: ScrewAxisConnection = world.get_connection(parent=r1, child=r2)
    c2.position = 1337
    assert c2.position == 1337
    c3: Connection6DoF = world.get_connection(parent=world.root, child=bf)
    transform = RotationMatrix.from_rpy(roll=1, pitch=0, yaw=0).to_np()
    transform[0, 3] = 69
    c3.origin = HomogeneousTransformationMatrix3Dimensional(
        data=transform, reference_frame=world.root, child_frame=bf
    )
    assert np.allclose(
        world.compute_forward_kinematics_np(root=world.root, tip=bf), transform
    )

    JointState.from_mapping(mapping={c1: 2}).apply_to(world=world)
    assert c1.position == 2.0

    transform[0, 3] += c1.position
    assert np.allclose(l2.global_transform.to_np(), transform)


def test_construction(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup
    world.validate()
    assert len(world.connections) == 5
    assert len(world.kinematic_structure_entities) == 6
    assert world.state.positions[0] == 0
    assert (
        world.get_connection(parent=l1, child=l2).dof.id
        == world.get_connection(parent=r1, child=r2).dof.id
    )


def test_chain_of_bodies(world_setup):
    world, _, l2, _, _, _ = world_setup
    result = world.compute_chain_of_kinematic_structure_entities(
        root=world.root, tip=l2
    )
    result = [x.name for x in result]
    assert result == [
        PrefixedName(name="root", prefix="world"),
        PrefixedName(name="bf", prefix=None),
        PrefixedName(name="l1", prefix=None),
        PrefixedName(name="l2", prefix=None),
    ]


def test_chain_of_connections(world_setup):
    world, _, l2, _, _, _ = world_setup
    result = world.compute_chain_of_connections(root=world.root, tip=l2)
    result = [x.name for x in result]
    assert result == [
        PrefixedName(name="root_T_bf", prefix=None),
        PrefixedName(name="bf_T_l1", prefix=None),
        PrefixedName(name="l1_T_l2", prefix=None),
    ]


def test_split_chain_of_bodies(world_setup):
    world, _, l2, _, _, r2 = world_setup
    result = world.compute_split_chain_of_kinematic_structure_entities(root=r2, tip=l2)
    result = tuple([x.name for x in y] for y in result)
    assert result == (
        [PrefixedName(name="r2", prefix=None), PrefixedName(name="r1", prefix=None)],
        [PrefixedName(name="bf", prefix=None)],
        [PrefixedName(name="l1", prefix=None), PrefixedName(name="l2", prefix=None)],
    )


def test_split_chain_of_bodies_adjacent1(world_setup):
    world, _, _, _, r1, r2 = world_setup
    result = world.compute_split_chain_of_kinematic_structure_entities(root=r2, tip=r1)
    result = tuple([x.name for x in y] for y in result)
    assert result == (
        [PrefixedName(name="r2", prefix=None)],
        [PrefixedName(name="r1", prefix=None)],
        [],
    )


def test_split_chain_of_bodies_adjacent2(world_setup):
    world, _, _, _, r1, r2 = world_setup
    result = world.compute_split_chain_of_kinematic_structure_entities(root=r1, tip=r2)
    result = tuple([x.name for x in y] for y in result)
    assert result == (
        [],
        [PrefixedName(name="r1", prefix=None)],
        [PrefixedName(name="r2", prefix=None)],
    )


def test_split_chain_of_bodies_identical(world_setup):
    world, _, _, _, r1, _ = world_setup
    result = world.compute_split_chain_of_kinematic_structure_entities(root=r1, tip=r1)
    result = tuple([x.name for x in y] for y in result)
    assert result == ([], [PrefixedName(name="r1", prefix=None)], [])


def test_split_chain_of_connections(world_setup):
    world, _, l2, _, _, r2 = world_setup
    result = world.compute_split_chain_of_connections(root=r2, tip=l2)
    result = tuple([x.name for x in y] for y in result)
    assert result == (
        [
            PrefixedName(name="r1_T_r2", prefix=None),
            PrefixedName(name="bf_T_r1", prefix=None),
        ],
        [
            PrefixedName(name="bf_T_l1", prefix=None),
            PrefixedName(name="l1_T_l2", prefix=None),
        ],
    )


def test_split_chain_of_connections_adjacent1(world_setup):
    world, _, _, _, r1, r2 = world_setup
    result = world.compute_split_chain_of_connections(root=r2, tip=r1)
    result = tuple([x.name for x in y] for y in result)
    assert result == ([PrefixedName(name="r1_T_r2", prefix=None)], [])


def test_split_chain_of_connections_adjacent2(world_setup):
    world, _, _, _, r1, r2 = world_setup
    result = world.compute_split_chain_of_connections(root=r1, tip=r2)
    result = tuple([x.name for x in y] for y in result)
    assert result == ([], [PrefixedName(name="r1_T_r2", prefix=None)])


def test_split_chain_of_connections_identical(world_setup):
    world, _, _, _, r1, _ = world_setup
    result = world.compute_split_chain_of_connections(root=r1, tip=r1)
    result = tuple([x.name for x in y] for y in result)
    assert result == ([], [])


@pytest.mark.skip(
    reason="readding of 1dof connection broken because reference to dof is lost"
)
def test_nested_with_blocks_illegal_state(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup

    with world.modify_world():
        connection1 = world.get_connection(parent=l1, child=l2)
        world.remove_connection(connection=connection1)
        with world.modify_world():
            connection2 = world.get_connection(parent=r1, child=r2)
            world.remove_connection(connection=connection2)
        world.add_connection(connection=connection1)
        world.add_connection(connection=connection2)


# %% batching state changes


def test_batching_state_changes_announces_them_once(world_setup):
    world, l1, l2, _, _, _ = world_setup
    prismatic_connection = world.get_connection(parent=l1, child=l2)
    counter = StateChangeCounter(_world=world)

    with world.batch_state_changes():
        prismatic_connection.position = 1.0
        prismatic_connection.position = 2.0

    assert counter.count == 1
    assert prismatic_connection.position == 2.0


def test_state_changes_outside_a_batch_are_announced_individually(world_setup):
    world, l1, l2, _, _, _ = world_setup
    prismatic_connection = world.get_connection(parent=l1, child=l2)
    counter = StateChangeCounter(_world=world)

    prismatic_connection.position = 1.0
    prismatic_connection.position = 2.0

    assert counter.count == 2


def test_batching_without_a_state_change_announces_nothing(world_setup):
    world, _, _, _, _, _ = world_setup
    counter = StateChangeCounter(_world=world)

    with world.batch_state_changes():
        pass

    assert counter.count == 0


def test_nested_batches_of_state_changes_announce_them_once(world_setup):
    world, l1, l2, _, _, _ = world_setup
    prismatic_connection = world.get_connection(parent=l1, child=l2)
    counter = StateChangeCounter(_world=world)

    with world.batch_state_changes():
        prismatic_connection.position = 1.0
        with world.batch_state_changes():
            prismatic_connection.position = 2.0
        assert counter.count == 0

    assert counter.count == 1


def test_batching_state_changes_forwards_its_publish_changes(world_setup):
    world, l1, l2, _, _, _ = world_setup
    prismatic_connection = world.get_connection(parent=l1, child=l2)
    counter = StateChangeCounter(_world=world)

    with world.batch_state_changes(publish_changes=False):
        prismatic_connection.position = 1.0

    assert counter.count == 1
    assert counter.publish_changes_of_last_call is False


def test_a_nested_batch_disagreeing_about_publishing_is_rejected(world_setup):
    world, _, _, _, _, _ = world_setup

    with pytest.raises(MismatchingPublishChangesAttribute):
        with world.batch_state_changes(publish_changes=False):
            with world.batch_state_changes(publish_changes=True):
                pass


def test_a_batch_interrupted_by_an_error_still_announces_its_changes(world_setup):
    world, l1, l2, _, _, _ = world_setup
    prismatic_connection = world.get_connection(parent=l1, child=l2)
    counter = StateChangeCounter(_world=world)

    with pytest.raises(ZeroDivisionError):
        with world.batch_state_changes():
            prismatic_connection.position = 1.0
            raise ZeroDivisionError

    assert counter.count == 1
    assert prismatic_connection.position == 1.0


def test_compute_fk_connection6dof(world_setup):
    world, _, _, bf, _, _ = world_setup
    fk = world.compute_forward_kinematics_np(root=world.root, tip=bf)
    np.testing.assert_array_equal(fk, np.eye(4))

    connection: Connection6DoF = world.get_connection(parent=world.root, child=bf)

    world.state[connection.x.id].position = 1.0
    world.state[connection.qw.id].position = 0
    world.state[connection.qz.id].position = 1
    world.notify_state_change()
    fk = world.compute_forward_kinematics_np(root=world.root, tip=bf)
    np.testing.assert_array_equal(
        fk,
        [
            [-1.0, 0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    )


def test_compute_fk(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup
    fk = world.compute_forward_kinematics_np(root=l2, tip=r2)
    np.testing.assert_array_equal(fk, np.eye(4))

    connection: ScrewAxisConnection = world.get_connection(parent=r1, child=r2)

    state_memory_id = id(world.state._data)
    world.state[connection.dof.id].position = 1.0
    world.notify_state_change()
    assert state_memory_id == id(world.state._data)
    fk = world.compute_forward_kinematics_np(root=l2, tip=r2)
    assert np.allclose(
        fk,
        np.array(
            [
                [0.540302, -0.841471, 0.0, -1.0],
                [0.841471, 0.540302, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        ),
    )


def test_compute_fk_expression(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup
    connection: ScrewAxisConnection = world.get_connection(parent=r1, child=r2)
    world.state[connection.dof.id].position = 1.0
    world.notify_state_change()
    fk = world.compute_forward_kinematics_np(root=r2, tip=l2)
    fk_expr = world.compose_forward_kinematics_expression(root=r2, tip=l2)
    fk2 = fk_expr.evaluate()
    np.testing.assert_array_almost_equal(fk, fk2)


# %% state changes inside a modification


def test_a_state_change_inside_a_modification_is_announced_when_it_ends(world_setup):
    """
    State callbacks hear about a change made inside a modification only once, when the
    modification ends, never while the world is still being modified.
    """
    world, l1, l2, _, _, _ = world_setup
    prismatic_connection = world.get_connection(parent=l1, child=l2)
    counter = StateChangeCounter(_world=world)

    with world.modify_world():
        prismatic_connection.position = 1.0
        count_inside_the_modification = counter.count

    assert count_inside_the_modification == 0
    assert counter.count == 1


# %% forward kinematics expressions and recompilation


def test_compose_forward_kinematics_expression_returns_an_independent_copy(world_setup):
    """
    Callers get their own expression, so mutating it cannot corrupt the manager's
    internal cache or what a later caller receives.
    """
    world, l1, l2, bf, r1, r2 = world_setup
    original = world.compose_forward_kinematics_expression(root=world.root, tip=r2)
    original_pose = original.evaluate()

    original.child_frame = None
    original[0, 3] = 99.0

    fresh = world.compose_forward_kinematics_expression(root=world.root, tip=r2)
    assert fresh.child_frame is r2
    np.testing.assert_array_almost_equal(fresh.evaluate(), original_pose)


def test_compose_forward_kinematics_expression_reports_its_free_variables(world_setup):
    """
    The copy handed to callers keeps its degrees of freedom resolvable, even once the
    caller drops every other reference to the expression it came from.
    """
    world, l1, l2, bf, r1, r2 = world_setup
    connection = world.get_connection(parent=r1, child=r2)

    expression = world.compose_forward_kinematics_expression(root=world.root, tip=r2)
    gc.collect()

    assert connection.dof.variables.position in expression.free_variables()


def test_move_branch_compiles_forward_kinematics_once(world_setup):
    """
    Re-parenting rebuilds the forward kinematics for the resulting structure only.

    It used to compile twice: once defensively before computing the preserved pose, and
    once when the modification block closed. The first is redundant whenever the
    structure has not changed since the last compilation.
    """
    world, l1, l2, bf, r1, r2 = world_setup
    manager = world._forward_kinematic_manager
    compilations = []
    original_compile = manager.compile

    def counting_compile():
        compilations.append(None)
        original_compile()

    manager.compile = counting_compile
    try:
        world.move_branch(branch_root=r2, new_parent=bf)
    finally:
        manager.compile = original_compile

    assert len(compilations) == 1


def test_update_forward_kinematics_refreshes_values_without_a_model_change(world_setup):
    """
    Only the recompilation is skipped when the structure is unchanged; the computed
    poses are refreshed either way, because degree-of-freedom state can move without any
    model change.
    """
    world, l1, l2, bf, r1, r2 = world_setup
    connection: ScrewAxisConnection = world.get_connection(parent=r1, child=r2)

    world.state[connection.dof.id].position = 1.0
    world.update_forward_kinematics()

    expected = world.compose_forward_kinematics_expression(
        root=world.root, tip=r2
    ).evaluate()
    np.testing.assert_array_almost_equal(
        world.compute_forward_kinematics_np(root=world.root, tip=r2), expected
    )


def test_apply_control_commands(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup
    state_memory_id = id(world.state._data)
    connection: ScrewAxisConnection = world.get_connection(parent=r1, child=r2)
    cmd = np.array([100.0, 0, 0, 0, 0, 0, 0, 0])
    dt = 0.1
    world.apply_control_commands(commands=cmd, dt=dt, derivative=Derivatives.jerk)
    assert world.state[connection.dof.id].jerk == 100.0
    assert world.state[connection.dof.id].acceleration == 100.0 * dt
    assert world.state[connection.dof.id].velocity == 100.0 * dt * dt
    assert world.state[connection.dof.id].position == 100.0 * dt * dt * dt
    # the state should reuse the same memory
    assert state_memory_id == id(world.state._data)


def test_compute_relative_pose(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup
    connection: ScrewAxisConnection = world.get_connection(parent=l1, child=l2)
    world.state[connection.dof.id].position = 1.0
    world.notify_state_change()

    pose = HomogeneousTransformationMatrix3Dimensional(reference_frame=l2)
    relative_pose = world.transform(spatial_object=pose, target_frame=l1)
    expected_pose = HomogeneousTransformationMatrix3Dimensional(
        [
            [1.0, 0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )

    np.testing.assert_array_almost_equal(relative_pose.to_np(), expected_pose.to_np())


# %% the space the frames of a world's bodies chart


def test_a_world_is_a_three_dimensional_euclidean_space():
    """
    The world is the space the frames of its bodies chart.
    """
    assert issubclass(World, EuclideanSpace)


def test_a_body_charts_the_space_of_its_world(world_setup):
    """
    A body added to a world is a frame on that world's space.
    """
    world, l1, l2, bf, r1, r2 = world_setup

    assert l1.space is world


def test_a_body_in_no_world_charts_no_known_space():
    """
    A body belongs to a space only once it is added to a world.
    """
    assert Body(name=PrefixedName(name="loose")).space is None


def test_a_body_cannot_express_a_value_of_another_worlds_body(world_setup):
    """
    Two worlds are two spaces, so no change relates their bodies.
    """
    world, l1, l2, bf, r1, r2 = world_setup
    other_world = World()
    other_body = Body(name=PrefixedName(name="other"))
    with other_world.modify_world():
        other_world.add_kinematic_structure_entity(
            kinematic_structure_entity=other_body
        )

    with pytest.raises(FramesOfDifferentSpacesError):
        l1.express_in_own_frame(value=Vector3Dimensional.X(reference_frame=other_body))


def test_two_bodies_sliding_along_their_x_axes_lie_on_one_plane(world_setup):  # noqa: F811
    """
    A prismatic connection along the x-axis keeps both bodies on one x-y plane, wherever
    it has moved the child.
    """
    world, l1, l2, bf, r1, r2 = world_setup
    connection: ScrewAxisConnection = world.get_connection(parent=l1, child=l2)
    world.state[connection.dof.id].position = 1.0
    world.notify_state_change()

    assert l2.embedded_plane == l1.embedded_plane


def test_bodies_fixed_on_one_body_and_turning_about_z_lie_on_its_plane(world_setup):  # noqa: F811
    """
    Bodies fixed on one body, and bodies turning about their z-axes on them, share that
    body's plane, however far apart in the tree.
    """
    world, l1, l2, bf, r1, r2 = world_setup

    assert {body.embedded_plane for body in (l1, l2, r1, r2)} == {bf.embedded_plane}


def test_a_body_free_to_move_in_space_lies_on_its_own_plane(world_setup):  # noqa: F811
    """
    A connection with six degrees of freedom may tilt or lift its child, so the child
    does not share its parent's plane.
    """
    world, l1, l2, bf, r1, r2 = world_setup

    assert bf.embedded_plane != world.root.embedded_plane


def test_bodies_of_two_worlds_lie_on_two_planes(world_setup):  # noqa: F811
    """
    Two worlds are two spaces, so the planes of their bodies have no point in common.
    """
    world, l1, l2, bf, r1, r2 = world_setup
    other_world = World()
    other_body = Body(name=PrefixedName(name="other"))
    with other_world.modify_world():
        other_world.add_kinematic_structure_entity(
            kinematic_structure_entity=other_body
        )

    assert l1.embedded_plane != other_body.embedded_plane


@pytest.fixture
def driven_arm_world() -> tuple[World, OmniDrive, ScrewAxisConnection]:
    """
    :return: A world whose base is driven on the map and carries an arm turning about
        the base's x-axis, with the drive and the arm's joint.
    """
    world = World()
    with world.modify_world():
        map_body, base, arm = (
            Body(name=PrefixedName(name=name)) for name in ("map", "base", "arm")
        )
        world.add_kinematic_structure_entity(kinematic_structure_entity=map_body)
        drive = OmniDrive.create_with_dofs(world=world, parent=map_body, child=base)
        world.add_connection(connection=drive)
        joint = ScrewAxisConnection.create_with_dofs(
            world=world,
            parent=base,
            child=arm,
            screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                axis=Vector3Dimensional.X()
            ),
        )
        world.add_connection(connection=joint)
    return world, drive, joint


@pytest.mark.parametrize("measured_pitch", [0.0, 1e-5, 0.01])
def test_a_driven_base_lies_on_the_map_plane_however_its_imu_tilts(
    driven_arm_world, measured_pitch
):
    """
    A drive moves its base on the plane of the map; the roll and pitch an IMU measures
    are no motion off it, so planar values relate the base and the map.
    """
    world, drive, joint = driven_arm_world
    world.state[drive.pitch.id].position = measured_pitch
    world.notify_state_change()

    planar_pose = Pose2Dimensional.from_xy_yaw(
        x=1, y=2, yaw=0.3, reference_frame=drive.child
    )

    assert drive.child.embedded_plane == drive.parent.embedded_plane
    assert (
        world.transform(
            spatial_object=planar_pose, target_frame=drive.parent
        ).reference_frame
        is drive.parent
    )


@pytest.mark.parametrize("joint_position", [0.0, 1e-9, 0.3])
def test_a_body_turning_about_an_x_axis_never_lies_on_its_parents_plane(
    driven_arm_world, joint_position
):
    """
    A joint about the x-axis may tilt its child off the parent's plane, so the child
    does not share it, even in the states where it lies on it.
    """
    world, drive, joint = driven_arm_world
    joint.position = joint_position

    assert joint.child.embedded_plane != joint.parent.embedded_plane


def test_a_body_added_on_another_lies_on_its_plane(driven_arm_world):
    """
    A body fixed on another after the other's plane was asked for lies on that plane.
    """
    world, drive, joint = driven_arm_world
    base_plane = drive.child.embedded_plane
    tray = Body(name=PrefixedName(name="tray"))
    with world.modify_world():
        world.add_connection(connection=FixedConnection(parent=drive.child, child=tray))

    assert tray.embedded_plane == base_plane


def test_a_body_states_its_z_axis_in_itself(world_setup):
    """
    The normal of a body's x-y plane is the body's own z-axis, whatever its pose.
    """
    world, l1, l2, bf, r1, r2 = world_setup

    z_axis = l2.z_axis

    assert z_axis.reference_frame is l2
    np.testing.assert_array_equal(
        z_axis.to_np(), Vector3Dimensional.Z(reference_frame=l2).to_np()
    )


def test_transform_a_pose_2d(world_setup):
    """
    A Pose2Dimensional carries no z, roll or pitch, so transforming one answers with the
    transformed 3D pose flattened back onto the target frame's plane.
    """
    world, l1, l2, bf, r1, r2 = world_setup
    connection: ScrewAxisConnection = world.get_connection(parent=l1, child=l2)
    world.state[connection.dof.id].position = 1.0
    world.notify_state_change()

    pose_2d = Pose2Dimensional.from_xy_yaw(x=2.0, y=0.5, yaw=0.3, reference_frame=l2)

    relative_pose_2d = world.transform(spatial_object=pose_2d, target_frame=l1)

    assert isinstance(relative_pose_2d, Pose2Dimensional)
    assert relative_pose_2d.reference_frame == l1
    np.testing.assert_array_almost_equal(
        relative_pose_2d.to_np(),
        Pose2Dimensional.from_pose(
            pose=world.transform(spatial_object=pose_2d.pose, target_frame=l1)
        ).to_np(),
    )


def test_compute_relative_pose_both(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup
    world.get_connection(
        parent=world.root, child=bf
    ).origin = HomogeneousTransformationMatrix3Dimensional(
        data=np.array(
            [
                [0.0, -1.0, 0.0, 1.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        ),
        reference_frame=world.root,
        child_frame=bf,
    )
    world.notify_state_change()

    pose = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=1.0, reference_frame=bf
    )
    relative_pose = world.transform(spatial_object=pose, target_frame=world.root)
    # Rotation is 90 degrees around z-axis, translation is 1 along x-axis
    expected_pose = np.array(
        [
            [0.0, -1.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )

    np.testing.assert_array_almost_equal(relative_pose.to_np(), expected_pose)


def test_compute_relative_pose_only_translation(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup
    connection: ScrewAxisConnection = world.get_connection(parent=l1, child=l2)
    world.state[connection.dof.id].position = 1.0
    world.notify_state_change()

    pose = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=2.0, reference_frame=l2
    )
    relative_pose = world.transform(spatial_object=pose, target_frame=l1)
    expected_pose = np.array(
        [
            [1.0, 0, 0.0, 3.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )

    np.testing.assert_array_almost_equal(relative_pose.to_np(), expected_pose)


def test_compute_relative_pose_only_rotation(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup
    connection: ScrewAxisConnection = world.get_connection(parent=r1, child=r2)
    world.state[connection.dof.id].position = np.pi / 2  # 90 degrees
    world.notify_state_change()

    pose = HomogeneousTransformationMatrix3Dimensional(reference_frame=r2)
    relative_pose = world.transform(spatial_object=pose, target_frame=r1)
    expected_pose = np.array(
        [
            [0.0, -1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )

    np.testing.assert_array_almost_equal(relative_pose.to_np(), expected_pose)


def test_add_semantic_annotation(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup
    v = SemanticAnnotation(name=PrefixedName(name="muh"))
    with world.modify_world():
        world.add_semantic_annotation(semantic_annotation=v)
        world.add_semantic_annotation(semantic_annotation=v)
    assert world.get_semantic_annotation_by_name(name=v.name) == v


def test_duplicate_semantic_annotation(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup
    v = SemanticAnnotation(name=PrefixedName(name="muh"))
    with world.modify_world():
        world.add_semantic_annotation(semantic_annotation=v)
        world.semantic_annotations.append(v)
    with pytest.raises(DuplicateWorldEntityError):
        world.get_semantic_annotation_by_name(name=v.name)


def test_all_kinematic_structure_entities_have_uuid(world_setup):
    world, _, _, _, _, _ = world_setup
    uuids = {kse.id for kse in world.kinematic_structure_entities}

    assert len(uuids) == len(world.kinematic_structure)


def test_all_degree_of_freedom_have_uuid(world_setup):
    world, _, _, _, _, _ = world_setup
    uuids = {dof.id for dof in world.degrees_of_freedom}

    assert len(uuids) == len(world.degrees_of_freedom)


def test_merge_world(world_setup, pr2_world_copy):
    world, l1, l2, bf, r1, r2 = world_setup

    base_link = pr2_world_copy.get_kinematic_structure_entity_by_name(name="base_link")
    r_gripper_tool_frame = pr2_world_copy.get_kinematic_structure_entity_by_name(
        name="r_gripper_tool_frame"
    )
    torso_lift_link = pr2_world_copy.get_kinematic_structure_entity_by_name(
        name="torso_lift_link"
    )
    r_shoulder_pan_joint = pr2_world_copy.get_connection(
        parent=torso_lift_link,
        child=pr2_world_copy.get_kinematic_structure_entity_by_name(
            name="r_shoulder_pan_link"
        ),
    )

    l_shoulder_pan_joint = pr2_world_copy.get_connection(
        parent=torso_lift_link,
        child=pr2_world_copy.get_kinematic_structure_entity_by_name(
            name="l_shoulder_pan_link"
        ),
    )

    world.merge_world(other=pr2_world_copy)

    assert base_link in world.kinematic_structure_entities
    assert r_gripper_tool_frame in world.kinematic_structure_entities
    assert l_shoulder_pan_joint in world.connections
    assert torso_lift_link in world.bodies
    assert r_shoulder_pan_joint in world.connections


def test_merge_with_connection(world_setup, pr2_world_copy):
    world, l1, l2, bf, r1, r2 = world_setup

    base_link = pr2_world_copy.get_kinematic_structure_entity_by_name(name="base_link")
    r_gripper_tool_frame = pr2_world_copy.get_kinematic_structure_entity_by_name(
        name="r_gripper_tool_frame"
    )
    torso_lift_link = pr2_world_copy.get_kinematic_structure_entity_by_name(
        name="torso_lift_link"
    )
    r_shoulder_pan_joint = pr2_world_copy.get_connection(
        parent=torso_lift_link,
        child=pr2_world_copy.get_kinematic_structure_entity_by_name(
            name="r_shoulder_pan_link"
        ),
    )

    pose = np.eye(4)
    pose[0, 3] = 1.0

    origin = HomogeneousTransformationMatrix3Dimensional(pose)

    connection = pr2_world_copy.get_connection_by_name(
        name=PR2Joint.LEFT_GRIPPER_LEFT_FINGER
    )
    connection_dof_id = connection.dof.id
    pr2_world_copy.state[connection.dof.id].position = 0.55
    pr2_world_copy.notify_state_change()
    expected_fk = pr2_world_copy.compute_forward_kinematics(
        root=connection.parent, tip=connection.child
    ).to_np()

    new_connection = FixedConnection(
        parent=world.root,
        child=pr2_world_copy.root,
        parent_T_connection_expression=origin,
    )

    world.merge_world(other=pr2_world_copy, root_connection=new_connection)
    assert base_link in world.kinematic_structure_entities
    assert r_gripper_tool_frame in world.kinematic_structure_entities
    assert new_connection in world.connections
    assert torso_lift_link in world.bodies
    assert r_shoulder_pan_joint in world.connections
    assert world.state[connection_dof_id].position == 0.55
    assert world.compute_forward_kinematics_np(root=world.root, tip=base_link)[
        0, 3
    ] == pytest.approx(1.0, abs=1e-6)
    actual_fk = world.compute_forward_kinematics(
        root=connection.parent, tip=connection.child
    ).to_np()
    assert np.allclose(actual_fk, expected_fk)


def test_merge_world_with_connection_worldless_parent():
    world1 = World()
    b1 = Body(name=PrefixedName(name="b1"))

    world2 = World()
    b2 = Body(name=PrefixedName(name="b2"))

    with world2.modify_world():
        world2.add_body(body=b2)

    b1_C_b2 = FixedConnection(parent=b1, child=b2)
    world1.merge_world(other=world2, root_connection=b1_C_b2)

    assert b1_C_b2 in world1.connections
    assert b2 in world1.bodies


def test_merge_world_with_connection_worldless_child():
    world1 = World()
    b1 = Body(name=PrefixedName(name="b1"))

    world2 = World()
    b2 = Body(name=PrefixedName(name="b2"))

    with world2.modify_world():
        world2.add_body(body=b2)

    b2_C_b1 = FixedConnection(parent=b2, child=b1)
    world1.merge_world(other=world2, root_connection=b2_C_b1)

    assert b2_C_b1 in world1.connections
    assert b2 in world1.bodies


def test_merge_with_pose(world_setup, pr2_world_copy):
    world, l1, l2, bf, r1, r2 = world_setup

    base_link = pr2_world_copy.get_kinematic_structure_entity_by_name(name="base_link")
    r_gripper_tool_frame = pr2_world_copy.get_kinematic_structure_entity_by_name(
        name="r_gripper_tool_frame"
    )
    torso_lift_link = pr2_world_copy.get_kinematic_structure_entity_by_name(
        name="torso_lift_link"
    )
    r_shoulder_pan_joint = pr2_world_copy.get_connection(
        parent=torso_lift_link,
        child=pr2_world_copy.get_kinematic_structure_entity_by_name(
            name="r_shoulder_pan_link"
        ),
    )

    pose = np.eye(4)
    pose[0, 3] = 1.0  # Translate along x-axis

    world.merge_world_at_pose(
        other=pr2_world_copy, pose=HomogeneousTransformationMatrix3Dimensional(pose)
    )

    assert base_link in world.kinematic_structure_entities
    assert r_gripper_tool_frame in world.kinematic_structure_entities
    assert torso_lift_link in world.bodies
    assert r_shoulder_pan_joint in world.connections
    assert world.compute_forward_kinematics_np(root=world.root, tip=base_link)[
        0, 3
    ] == pytest.approx(1.0, abs=1e-6)


def test_merge_with_pose_rotation(world_setup, pr2_world_copy):
    world, l1, l2, bf, r1, r2 = world_setup

    base_link = pr2_world_copy.get_kinematic_structure_entity_by_name(name="base_link")
    r_gripper_tool_frame = pr2_world_copy.get_kinematic_structure_entity_by_name(
        name="r_gripper_tool_frame"
    )
    torso_lift_link = pr2_world_copy.get_kinematic_structure_entity_by_name(
        name="torso_lift_link"
    )
    r_shoulder_pan_joint = pr2_world_copy.get_connection(
        parent=torso_lift_link,
        child=pr2_world_copy.get_kinematic_structure_entity_by_name(
            name="r_shoulder_pan_link"
        ),
    )

    # Rotation is 90 degrees around z-axis, translation is 1 along x-axis
    pose = np.array(
        [
            [0.0, -1.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )

    world.merge_world_at_pose(
        other=pr2_world_copy, pose=HomogeneousTransformationMatrix3Dimensional(pose)
    )

    base_footprint = world.get_kinematic_structure_entity_by_name(name="base_footprint")

    assert base_link in world.kinematic_structure_entities
    assert r_gripper_tool_frame in world.kinematic_structure_entities
    assert torso_lift_link in world.bodies
    assert r_shoulder_pan_joint in world.connections
    fk_base = world.compute_forward_kinematics_np(root=world.root, tip=base_footprint)
    assert fk_base[0, 3] == pytest.approx(1.0, abs=1e-6)
    assert fk_base[1, 3] == pytest.approx(1.0, abs=1e-6)
    assert fk_base[2, 3] == pytest.approx(0.0, abs=1e-6)
    np.testing.assert_array_almost_equal(
        RotationMatrix.from_rpy(roll=0, pitch=0, yaw=np.pi / 2).to_np()[:3, :3],
        fk_base[:3, :3],
        decimal=6,
    )


def test_merge_in_empty_world(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup

    empty_world = World()

    assert empty_world.root is None
    empty_world.merge_world(other=world)
    assert empty_world.root is not None


def test_remove_connection(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup
    connection = world.get_connection(parent=l1, child=l2)
    num_dofs = len(world.degrees_of_freedom)
    with world.modify_world():
        world.remove_connection(connection=connection)
        world.remove_kinematic_structure_entity(kinematic_structure_entity=l2)
    assert connection not in world.connections
    # dof should still exist because it was a mimic connection, so the number didn't change.
    assert num_dofs == len(world.degrees_of_freedom)

    with world.modify_world():
        world.remove_connection(connection=world.get_connection(parent=r1, child=r2))
        new_connection = FixedConnection(parent=r1, child=r2)
        world.add_connection(connection=new_connection)

    with pytest.raises(WorldHasNoUniqueRootError):
        with world.modify_world():
            # if you remove a connection, the child must be connected some other way or deleted
            world.remove_connection(
                connection=world.get_connection(parent=r1, child=r2)
            )


def test_remove_branch_from_world(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup
    parent_connection = world.get_connection(parent=bf, child=r1)
    inner_connection = world.get_connection(parent=r1, child=r2)

    world.remove_branch_from_world(root=r1)

    # The whole r-branch and the connection attaching it to its parent are gone.
    assert r1 not in world.kinematic_structure_entities
    assert r2 not in world.kinematic_structure_entities
    assert parent_connection not in world.connections
    assert inner_connection not in world.connections

    # The rest of the world is untouched.
    for remaining in (world.root, bf, l1, l2):
        assert remaining in world.kinematic_structure_entities


def test_kinematic_structure_entity_hash(world_setup):
    _, l1, _, _, _, _ = world_setup
    assert hash(l1) == hash(l1.id)


def test_connection_hash(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup
    for connection in world.connections:
        print(type(connection))
        assert hash(connection) == hash((connection.parent, connection.child))


def test_degree_of_freedom_hash(world_setup):
    world, _, _, _, _, _ = world_setup
    dof = world.degrees_of_freedom[0]
    assert hash(dof) == hash(dof.id)


def test_copy_world(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup
    world_copy = deepcopy(world)
    assert l2 in world_copy.bodies
    l2_copy = world_copy.get_kinematic_structure_entity_by_id(entity_id=l2.id)
    assert id(l2) != id(l2_copy)
    original_bf_con = bf.parent_connection
    assert original_bf_con in world_copy.connections
    copy_connection = world_copy.get_connection(
        parent=original_bf_con.parent, child=original_bf_con.child
    )
    assert id(copy_connection) != id(original_bf_con)
    bf.parent_connection.origin = HomogeneousTransformationMatrix3Dimensional(
        data=np.array([[1, 0, 0, 1.5], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]),
        reference_frame=bf.parent_connection.parent,
        child_frame=bf,
    )
    assert (
        float(
            world_copy.get_kinematic_structure_entity_by_name(
                name="bf"
            ).global_transform.to_np()[0, 3]
        )
        == 0.0
    )
    assert float(bf.global_transform.to_np()[0, 3]) == 1.5

    assert set(world_copy._world_entity_hash_table.keys()) == set(
        world._world_entity_hash_table.keys()
    )


def test_copy_big_world():
    """
    A deep copy of the apartment with a PR2 holds the same world entities.
    """
    pr2_world = URDFParser.from_file(
        file_path="package://iai_pr2_description/robots/pr2_with_ft2_cableguide.xacro"
    ).create_world()
    PR2.from_world(world=pr2_world)
    apartment_world = URDFParser.from_file(
        file_path="package://iai_apartment/urdf/apartment.urdf"
    ).create_world()

    apartment_world.merge_world(other=pr2_world)
    apartment_world_copy = deepcopy(apartment_world)

    assert set(apartment_world._world_entity_hash_table.keys()) == set(
        apartment_world_copy._world_entity_hash_table.keys()
    )


def test_copy_world_state(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup
    connection: ScrewAxisConnection = world.get_connection(parent=r1, child=r2)
    world.state[connection.dof.id].position = 1.0
    world.notify_state_change()
    world_copy = deepcopy(world)

    assert world.get_connection(parent=r1, child=r2).position == 1.0
    assert world_copy.get_connection(parent=r1, child=r2).position == 1.0


def test_merge_state_skips_dofs_missing_in_self():
    world = World()
    shared_dof, other_only_dof = uuid4(), uuid4()

    state_self = WorldState(_world=world)
    state_self._add_dof(uuid=shared_dof)
    state_other = WorldState(_world=world)
    state_other._add_dof(uuid=shared_dof)
    state_other._add_dof(uuid=other_only_dof)
    state_other[shared_dof].position = 4.2
    state_other[other_only_dof].position = 13.37

    with pytest.raises(DofNotInWorldStateError):
        state_self.merge_state(other=state_other)


def test_world_state_keys_does_not_expose_internal_list(world_setup):
    world, *_ = world_setup
    state = world.state
    length_before = len(state)

    keys = state.keys()
    try:
        keys.append(uuid4())
    except AttributeError:
        pass

    assert len(state) == length_before


def test_world_state_equality_is_order_independent():
    world = World()  # only needed for the lock
    dof_a, dof_b = uuid4(), uuid4()

    state_1 = WorldState(_world=world)
    state_1._add_dof(uuid=dof_a)
    state_1._add_dof(uuid=dof_b)
    state_2 = WorldState(_world=world)
    state_2._add_dof(uuid=dof_b)
    state_2._add_dof(uuid=dof_a)

    for state in (state_1, state_2):
        state[dof_a].position = 1.0
        state[dof_b].position = 2.0

    assert state_1 == state_2


def test_world_str_contains_class_name():
    """
    world.py:486 uses self.__class__.name (the dataclass field default, None) instead of
    the class name, so every world stringifies as 'None v...'.
    """
    world = World()
    assert "World" in str(world)


def test_world_state_item_not_set_yet(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup
    new_dof = DegreeOfFreedom(name=PrefixedName(name="new_dof"))

    with pytest.raises(DofNotInWorldStateError):
        world.state[new_dof.id] = np.asarray([0, 0, 0, 0])

    with world.modify_world():
        world.add_degree_of_freedom(dof=new_dof)
        world.state[new_dof.id] = np.asarray([1, 0, 0, 0])
        assert world.state[new_dof.id].position == 1.0


def test_match_index(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup
    world_copy = deepcopy(world)
    for body in world.bodies:
        new_body = world_copy.get_kinematic_structure_entity_by_id(entity_id=body.id)
        assert body.index == new_body.index


def test_copy_dof(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup
    world_copy = deepcopy(world)
    for dof in world.degrees_of_freedom:
        new_dof = world_copy.get_degree_of_freedom_by_id(entity_id=dof.id)
        assert dof.id == new_dof.id
        assert dof.limits.lower == new_dof.limits.lower
        assert dof.limits.upper == new_dof.limits.upper


def test_copy_pr2_world_state_reset(pr2_world_state_reset):
    pr2_world_state_reset.state[
        pr2_world_state_reset.get_degree_of_freedom_by_name(name=PR2Joint.TORSO_LIFT).id
    ].position = 0.3
    pr2_world_state_reset.notify_state_change()
    pr2_copy = deepcopy(pr2_world_state_reset)


def test_copy_pr2_world_state_reset_connection_origin(pr2_world_state_reset):
    pr2_world_state_reset.notify_state_change()
    pr2_copy = deepcopy(pr2_world_state_reset)

    for body in pr2_world_state_reset.bodies:
        pr2_body = pr2_world_state_reset.get_kinematic_structure_entity_by_id(
            entity_id=body.id
        )
        pr2_copy_body = pr2_copy.get_kinematic_structure_entity_by_id(entity_id=body.id)
        np.testing.assert_array_almost_equal(
            pr2_body.global_transform.to_np(),
            pr2_copy_body.global_transform.to_np(),
            decimal=4,
        )


def test_world_same_body_but_different_in_memory(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup
    world_copy = deepcopy(world)
    for body in world_copy.bodies:
        assert body in world.bodies
        original_body = world.get_kinematic_structure_entity_by_id(entity_id=body.id)
        assert id(body) != id(original_body)
    for connection in world_copy.connections:
        assert connection in world.connections
        original_connection = world.get_connection(
            parent=connection.parent, child=connection.child
        )
        assert id(connection) != id(original_connection)
    for dof_id in world_copy.state:
        copy_dof = world_copy.get_degree_of_freedom_by_id(entity_id=dof_id)
        assert copy_dof in world.degrees_of_freedom
        original_dof = world.get_degree_of_freedom_by_id(entity_id=dof_id)
        assert id(copy_dof) != id(original_dof)


def test_copy_pr2(pr2_world_state_reset):
    pr2_world_state_reset.state[
        pr2_world_state_reset.get_degree_of_freedom_by_name(name=PR2Joint.TORSO_LIFT).id
    ].position = 0.3
    pr2_world_state_reset.notify_state_change()
    pr2_copy = deepcopy(pr2_world_state_reset)
    assert pr2_world_state_reset.get_kinematic_structure_entity_by_name(
        name="head_tilt_link"
    ).global_transform.to_np()[2, 3] == pytest.approx(1.472, abs=1e-3)
    assert pr2_copy.get_kinematic_structure_entity_by_name(
        name="head_tilt_link"
    ).global_transform.to_np()[2, 3] == pytest.approx(1.472, abs=1e-3)


def test_copy_connections(pr2_world_state_reset):
    pr2_copy = deepcopy(pr2_world_state_reset)
    for connection in pr2_world_state_reset.connections:
        pr2_copy_connection = pr2_copy.get_connection_by_name(name=connection.name)
        assert connection.name == pr2_copy_connection.name
        np.testing.assert_array_almost_equal(
            connection.origin.to_np(), pr2_copy_connection.origin.to_np(), decimal=3
        )
    pr2_copy.state[
        pr2_copy.get_degree_of_freedom_by_name(name=PR2Joint.TORSO_LIFT).id
    ].position = 0.3
    pr2_copy.notify_state_change()
    original_torso_state = pr2_world_state_reset.get_connection_by_name(
        name=PR2Joint.TORSO_LIFT
    ).origin
    copied_and_updated_torso_state = pr2_copy.get_connection_by_name(
        name=PR2Joint.TORSO_LIFT
    ).origin

    assert_raises(
        AssertionError,
        np.testing.assert_array_almost_equal,
        original_torso_state,
        copied_and_updated_torso_state,
    )


def test_omnidrive_translation_dofs_get_translation_limits():
    world = World()
    root = Body(name=PrefixedName(name="root", prefix="review"))
    base = Body(name=PrefixedName(name="base", prefix="review"))
    with world.modify_world():
        world.add_kinematic_structure_entity(kinematic_structure_entity=root)
        world.add_kinematic_structure_entity(kinematic_structure_entity=base)
        drive = OmniDrive.create_with_dofs(
            world=world,
            parent=root,
            child=base,
            translation_velocity_limits=0.6,
            rotation_velocity_limits=0.5,
        )
        world.add_connection(connection=drive)

    assert drive.x_velocity.limits.upper.velocity == pytest.approx(0.6)
    assert drive.y_velocity.limits.upper.velocity == pytest.approx(0.6)
    assert drive.yaw.limits.upper.velocity == pytest.approx(0.5)


def test_bug_05_has_collision_respects_volume_threshold():
    """
    world_entity.py:487-497: Body.has_collision documents and accepts volume/ surface
    thresholds but ignores them entirely.
    """
    tiny_body = Body(name=PrefixedName(name="tiny", prefix="review"))
    collision = Box(
        scale=Scale(x=0.001, y=0.001, z=0.001),
        origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            reference_frame=tiny_body
        ),
    )
    tiny_body.collision = ShapeCollection(shapes=[collision], reference_frame=tiny_body)
    # volume = 1e-9 m^3, far below the documented default threshold of 1.001e-6 m^3
    assert tiny_body.has_collision() is False


def create_body_with_box(name: str, scale: Scale) -> Body:
    """
    A body whose only collision shape is a box of the given scale.
    """
    body = Body(name=PrefixedName(name=name, prefix="review"))
    collision = Box(
        scale=scale,
        origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            reference_frame=body
        ),
    )
    body.collision = ShapeCollection(shapes=[collision], reference_frame=body)
    return body


def test_shape_of_sufficient_volume_needs_no_mesh(monkeypatch):
    """
    A shape big enough to be checked is recognised from its own volume, without building
    the mesh that only stands in for it.
    """
    body = create_body_with_box("chunky", Scale(x=0.1, y=0.1, z=0.1))

    def refuse_to_build_mesh(self):
        raise AssertionError("the mesh was built to answer has_collision")

    monkeypatch.setattr(Box, "mesh", property(refuse_to_build_mesh))

    assert body.has_collision() is True


def test_flat_shape_is_recognised_by_its_surface():
    """
    A shape without volume still counts as collision geometry if its surface is large
    enough, which is the case the surface threshold exists for.
    """
    flat_body = create_body_with_box("flat", Scale(x=1.0, y=1.0, z=0.0))

    assert flat_body.collision[0].volume == 0
    assert flat_body.has_collision() is True


def test_copy_two_times(pr2_world_state_reset):
    pr2_copy = deepcopy(pr2_world_state_reset)
    pr2_copy_2 = deepcopy(pr2_copy)
    pr2_copy_3 = deepcopy(pr2_copy_2)
    for connection in pr2_world_state_reset.connections:
        pr2_copy_connection = pr2_copy_2.get_connection_by_name(name=connection.name)
        pr2_copy_3_connection = pr2_copy_3.get_connection_by_name(name=connection.name)
        assert connection.name == pr2_copy_connection.name
        assert connection.name == pr2_copy_3_connection.name


def test_copy_drawer(apartment_world_copy):
    [handle] = apartment_world_copy.get_semantic_annotations_by_type(
        semantic_annotation_type=Handle
    )
    [drawer] = apartment_world_copy.get_semantic_annotations_by_type(
        semantic_annotation_type=Drawer
    )

    apartment_copy = deepcopy(apartment_world_copy)
    copied_handle = apartment_copy.get_semantic_annotation_by_name(name=handle.name)
    copied_drawer = apartment_copy.get_semantic_annotation_by_name(name=drawer.name)
    assert copied_handle == handle
    assert copied_drawer == drawer


def test_copy_id(pr2_world_state_reset):
    pr2_copy = deepcopy(pr2_world_state_reset)
    for body in pr2_world_state_reset.bodies:
        assert (
            body.id
            == pr2_copy.get_kinematic_structure_entity_by_name(name=body.name).id
        )


def test_rebind_body(world_setup):
    """
    A directly-held body reference is rebound onto the target world's own body, found by
    id rather than by identity or name.
    """
    world, l1, l2, bf, r1, r2 = world_setup
    world_copy = deepcopy(world)
    assert world_copy.rebind_world_entities(obj=l1) is world_copy.get_body_by_name(
        name=l1.name
    )


def test_rebind_connection(world_setup):
    """
    A connection is rebound to the connection of the other world between the same parent
    and child.
    """
    world, l1, l2, bf, r1, r2 = world_setup
    world_copy = deepcopy(world)
    connection = world.get_connection(parent=l1, child=l2)
    assert world_copy.rebind_world_entities(
        obj=connection
    ) is world_copy.get_connection(
        parent=world_copy.get_body_by_name(name=l1.name),
        child=world_copy.get_body_by_name(name=l2.name),
    )


def test_rebind_nested_dataclass(world_setup):
    """
    A world entity nested in a dataclass field is rebound, and sibling fields keep their
    values.
    """
    world, l1, l2, bf, r1, r2 = world_setup
    world_copy = deepcopy(world)

    @dataclass(kw_only=True)
    class BodyReference:
        body: Body
        label: str

    rebound = world_copy.rebind_world_entities(
        obj=BodyReference(body=l1, label="target")
    )
    assert rebound.body is world_copy.get_body_by_name(name=l1.name)
    assert rebound.label == "target"


def test_rebind_list_and_plain_value(world_setup):
    """
    A list rebinds elementwise, and a value holding no world entity keeps its value.
    """
    world, l1, l2, bf, r1, r2 = world_setup
    world_copy = deepcopy(world)

    assert world_copy.rebind_world_entities(obj=[l1, l2, "not a world entity"]) == [
        world_copy.get_body_by_name(name=l1.name),
        world_copy.get_body_by_name(name=l2.name),
        "not a world entity",
    ]
    assert world_copy.rebind_world_entities(obj=1.5) == 1.5


def test_rebind_leaves_an_entity_this_world_does_not_contain(world_setup):
    """
    An entity the target world does not contain is left as it is, since it is not that
    world's state to rebind.
    """
    world, l1, l2, bf, r1, r2 = world_setup
    assert World().rebind_world_entities(obj=l1) is l1


def test_rebind_spatial_value_is_given_in_the_copys_own_frame(world_setup):
    """
    A point given in a body is rebound into the corresponding body of the copy, and
    keeps its coordinates.
    """
    world, l1, l2, bf, r1, r2 = world_setup
    world_copy = deepcopy(world)
    point = Point3Dimensional(x=1.0, y=2.0, z=3.0, reference_frame=l1)

    rebound = world_copy.rebind_world_entities(obj=point)

    assert rebound.reference_frame is world_copy.get_body_by_name(name=l1.name)
    assert rebound.to_np().tolist() == point.to_np().tolist()
    assert point.reference_frame is l1


def test_rebind_spatial_change_is_given_between_the_copys_own_frames(world_setup):
    """
    A transformation between two bodies is rebound into the corresponding bodies of the
    copy, for its reference frame and for its child frame.
    """
    world, l1, l2, bf, r1, r2 = world_setup
    world_copy = deepcopy(world)
    transformation = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=1.0, reference_frame=l1, child_frame=l2
    )

    rebound = world_copy.rebind_world_entities(obj=transformation)

    assert rebound.reference_frame is world_copy.get_body_by_name(name=l1.name)
    assert rebound.child_frame is world_copy.get_body_by_name(name=l2.name)


def test_rebound_spatial_value_is_acted_on_by_the_copys_forward_kinematics(
    world_setup,
):
    """
    A point rebound into the copy is a point the copy's forward kinematics acts on,
    which a point left in the frames of the original world is not.
    """
    world, l1, l2, bf, r1, r2 = world_setup
    world_copy = deepcopy(world)
    copy_root = world_copy.get_body_by_name(name=bf.name)
    copy_tip = world_copy.get_body_by_name(name=l2.name)
    point = Point3Dimensional(reference_frame=l2)

    root_T_tip = world_copy.compose_forward_kinematics_expression(
        root=copy_root, tip=copy_tip
    )
    root_P_point = root_T_tip @ world_copy.rebind_world_entities(obj=point)

    assert root_P_point.reference_frame is copy_root


def test_lookup_by_id_finds_an_annotation_sharing_a_hash_table_key(world_setup):
    """
    An annotation stays findable by its id after a later annotation of the same type
    over the same entities takes over its key in the world's hash table.

    A semantic annotation hashes by its content, so both annotations land on one key and
    only the last one added remains in the table, while both remain part of the world.
    """
    world, l1, l2, bf, r1, r2 = world_setup
    first, second = Handle(root=l1), Handle(root=l1)
    with world.modify_world():
        world.add_semantic_annotation(semantic_annotation=first)
        world.add_semantic_annotation(semantic_annotation=second)

    assert first.id != second.id
    assert hash(first) == hash(second)
    assert world.get_world_entity_with_id_by_id(entity_id=first.id) is first
    assert world.get_world_entity_with_id_by_id(entity_id=second.id) is second


def test_rebind_annotation_sharing_a_hash_table_key(world_setup):
    """
    An annotation whose hash table key a later same-content annotation took over is
    still rebound onto the target world's own instance, rather than left pointing at the
    world it came from.
    """
    world, l1, l2, bf, r1, r2 = world_setup
    first, second = Handle(root=l1), Handle(root=l1)
    with world.modify_world():
        world.add_semantic_annotation(semantic_annotation=first)
        world.add_semantic_annotation(semantic_annotation=second)
    world_copy = deepcopy(world)

    rebound = world_copy.rebind_world_entities(obj=first)
    assert rebound.id == first.id
    assert rebound._world is world_copy


def test_rebound_annotation_sharing_a_hash_table_key_can_modify_the_copy(world_setup):
    """
    A rebound annotation whose hash table key a same-content annotation took over is
    usable for modifying the world it was rebound into.

    Model modification is what a rebound reference is needed for, and what a reference
    left pointing at the world it came from fails at, with a `MismatchingWorld`.
    """
    world, l1, l2, bf, r1, r2 = world_setup
    first, second = Handle(root=l1), Handle(root=l1)
    with world.modify_world():
        world.add_semantic_annotation(semantic_annotation=first)
        world.add_semantic_annotation(semantic_annotation=second)
    world_copy = deepcopy(world)

    rebound = world_copy.rebind_world_entities(obj=first)
    new_parent = world_copy.get_body_by_name(name=r1.name)
    world_copy.move_branch(branch_root=rebound.root, new_parent=new_parent)

    assert rebound.root.parent_connection.parent is new_parent


def test_adding_an_entity_that_belongs_to_another_world_raises(world_setup):
    """
    An entity cannot be registered with a second world while it still belongs to the
    first, which would leave it in that world's lookup table under a world it no longer
    reports.
    """
    world, l1, l2, bf, r1, r2 = world_setup

    with pytest.raises(AlreadyBelongsToAWorldError):
        l1.add_to_world(world=World())

    assert l1._world is world
    assert world.get_kinematic_structure_entity_by_id(entity_id=l1.id) is l1


def test_adding_an_entity_to_the_world_it_belongs_to_re_registers_it(world_setup):
    """
    Registering an entity with the world it already belongs to stays allowed, since it
    only refreshes the entry that world already holds.
    """
    world, l1, l2, bf, r1, r2 = world_setup

    l1.add_to_world(world=world)

    assert l1._world is world
    assert world.get_kinematic_structure_entity_by_id(entity_id=l1.id) is l1


def test_rebind_rejects_an_entity_registered_here_but_owned_elsewhere(world_setup):
    """
    An entity left registered in this world while reporting another one is reported,
    rather than handed back to fail later wherever it is used.

    :meth:`WorldEntity.add_to_world` refuses to create this state, so the test writes
    the inconsistent lookup table entry the guard exists for directly.
    """
    world, l1, l2, bf, r1, r2 = world_setup
    other_world = World()
    l1._world = other_world
    world._world_entity_hash_table[hash(l1)] = l1

    with pytest.raises(WorldEntityWithIDBelongsToAnotherWorld):
        world.rebind_world_entities(obj=l1)


def test_rebind_copies_mutable_leaf_values(world_setup):
    """
    A mutable value that is neither a world entity nor a recognized container is copied,
    not shared.

    Mutating the rebound copy must not affect the original, the way sharing a
    `Pose3Dimensional`'s underlying `casadi_sx` matrix would.
    """

    class MutableLeaf:
        def __init__(self, value):
            self.value = value

    world, l1, l2, bf, r1, r2 = world_setup
    world_copy = deepcopy(world)

    leaf = MutableLeaf(value=1)
    rebound = world_copy.rebind_world_entities(obj=leaf)
    assert rebound is not leaf

    rebound.value = 2
    assert leaf.value == 1


def test_rebind_a_cycle_keeps_its_shape(world_setup):
    """
    Objects that refer to each other are rebound once each, so the rebound objects refer
    to each other the same way instead of being walked without end.
    """

    @dataclass(eq=False, kw_only=True)
    class Link:
        body: Body
        partner: Link | None = None

    world, l1, l2, bf, r1, r2 = world_setup
    world_copy = deepcopy(world)
    first = Link(body=l1)
    first.partner = Link(body=l2, partner=first)

    rebound = world_copy.rebind_world_entities(obj=first)

    assert rebound.partner.partner is rebound
    assert rebound.partner.body is world_copy.get_body_by_name(name=l2.name)


def test_rebind_keeps_an_object_reached_twice_one_object(world_setup):
    @dataclass(eq=False, kw_only=True)
    class Mark:
        body: Body

    @dataclass(eq=False, kw_only=True)
    class TwoReferences:
        first: Mark
        second: Mark

    world, l1, l2, bf, r1, r2 = world_setup
    world_copy = deepcopy(world)
    mark = Mark(body=l1)

    rebound = world_copy.rebind_world_entities(
        obj=TwoReferences(first=mark, second=mark)
    )

    assert rebound.first is rebound.second
    assert rebound.first is not mark


def test_rebind_copies_a_type_that_says_how_it_is_copied_its_own_way(world_setup):
    """
    A type defining how it is deep-copied, for example to share a resource that cannot
    be copied, is copied that way rather than having its fields walked.
    """

    @dataclass(eq=False, kw_only=True)
    class SharedResource:
        lock: type(threading.Lock()) = field(default_factory=threading.Lock)

        def __deepcopy__(self, memo):
            return self

    @dataclass(eq=False, kw_only=True)
    class UsesResource:
        body: Body
        resource: SharedResource

    world, l1, l2, bf, r1, r2 = world_setup
    world_copy = deepcopy(world)
    resource = SharedResource()

    rebound = world_copy.rebind_world_entities(
        obj=UsesResource(body=l1, resource=resource)
    )

    assert rebound.resource is resource
    assert rebound.body is world_copy.get_body_by_name(name=l1.name)


def test_world_entity_with_class_id():
    @dataclass(eq=False, kw_only=True)
    class A(WorldEntityWithClassBasedID): ...

    @dataclass(eq=False, kw_only=True)
    class B(WorldEntityWithClassBasedID): ...

    a_1 = A()
    a_2 = A()
    b_1 = B()
    assert a_1 == a_2
    assert a_1 != b_1


def test_copy_reference_frames_shape(pr2_world_state_reset):
    pr2_copy = deepcopy(pr2_world_state_reset)
    for body in pr2_world_state_reset.bodies:
        copy_body = pr2_copy.get_kinematic_structure_entity_by_name(name=body.name)
        if len(body.collision.shapes) > 0:
            assert (
                body.collision.shapes[0].origin.reference_frame._world
                is not copy_body.collision.shapes[0].origin.reference_frame._world
            )


def test_set_omni_after_copy(pr2_world_state_reset):
    pr2_copy = deepcopy(pr2_world_state_reset)
    assert (
        type(pr2_copy.get_body_by_name(name="base_footprint").parent_connection)
        == OmniDrive
    )

    pr2_copy.get_body_by_name(
        name="base_footprint"
    ).parent_connection.origin = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=10, y=10, z=0)
    )
    pr2_copy.notify_state_change()

    np.testing.assert_array_almost_equal(
        pr2_copy.get_body_by_name(
            name="base_footprint"
        ).global_transform.position.to_np(),
        np.array([10.0, 10.0, 0.0, 1.0]),
    )


def test_add_entity_with_duplicate_name(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup
    body_duplicate = Body(name=PrefixedName(name="l1"))
    connection = FixedConnection(parent=l1, child=body_duplicate)
    with world.modify_world():
        world.add_kinematic_structure_entity(kinematic_structure_entity=body_duplicate)
        world.add_connection(connection=connection)


def test_limits_from_position_range_and_speed_bound_the_velocity_in_both_directions():
    limits = DegreeOfFreedomLimits.from_position_range_and_speed(
        lower_position=-0.2, upper_position=1.5, maximum_speed=0.7
    )
    assert limits.lower == DerivativeMap(position=-0.2, velocity=-0.7)
    assert limits.upper == DerivativeMap(position=1.5, velocity=0.7)


def test_limits_from_position_range_and_speed_leave_omitted_bounds_unbounded():
    limits = DegreeOfFreedomLimits.from_position_range_and_speed(maximum_speed=0.7)
    assert limits.lower == DerivativeMap(velocity=-0.7)
    assert limits.upper == DerivativeMap(velocity=0.7)


def test_a_locked_degree_of_freedom_lies_at_both_position_limits() -> None:
    """
    Limits whose two positions coincide count a position there as lying at both, so a
    motion pushing it either way is caught.
    """
    limits = DegreeOfFreedomLimits.from_position_range_and_speed(
        lower_position=0.3, upper_position=0.3, maximum_speed=1.0
    )

    assert limits.reached_position_limits(position=0.3, range_fraction=0.001) == [
        PositionLimitSide.LOWER,
        PositionLimitSide.UPPER,
    ]


def test_limits_missing_a_position_limit_are_never_reached() -> None:
    """
    Without both position limits there is no range to measure closeness by, so a
    position lies at neither.
    """
    limits = DegreeOfFreedomLimits.from_position_range_and_speed(
        upper_position=1.0, maximum_speed=1.0
    )

    assert limits.reached_position_limits(position=1.0, range_fraction=0.001) == []


def test_a_position_within_the_range_fraction_of_a_limit_lies_at_it() -> None:
    """
    A position counts as at a position limit within the given fraction of the range from
    it, and as at neither limit further inside the range.
    """
    limits = DegreeOfFreedomLimits.from_position_range_and_speed(
        lower_position=-1.0, upper_position=1.0, maximum_speed=1.0
    )

    assert limits.reached_position_limits(position=0.99, range_fraction=0.01) == [
        PositionLimitSide.UPPER
    ]
    assert limits.reached_position_limits(position=0.97, range_fraction=0.01) == []


def test_overwrite_dof_limits(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup
    connection: ScrewAxisConnection = [
        connection
        for connection in world.get_connections_by_type(
            connection_type=ScrewAxisConnection
        )
        if connection.behaves_like_a_prismatic_connection
    ][0]
    assert connection.dof.limits.lower.velocity == -1
    assert connection.dof.limits.upper.velocity == 1

    new_limits = DerivativeMap(position=0.69, velocity=0.42, acceleration=1337, jerk=23)

    connection.raw_dof._overwrite_dof_limits(
        new_lower_limits=new_limits * -1, new_upper_limits=new_limits
    )
    assert connection.dof.limits.lower.position == -new_limits.position
    assert connection.dof.limits.upper.position == new_limits.position
    assert connection.dof.limits.lower.velocity == -new_limits.velocity
    assert connection.dof.limits.upper.velocity == new_limits.velocity
    assert connection.dof.limits.lower.acceleration == -new_limits.acceleration
    assert connection.dof.limits.upper.acceleration == new_limits.acceleration
    assert connection.dof.limits.lower.jerk == -new_limits.jerk
    assert connection.dof.limits.upper.jerk == new_limits.jerk

    new_limits2 = DerivativeMap(
        position=3333, velocity=3333, acceleration=3333, jerk=3333
    )

    connection.raw_dof._overwrite_dof_limits(
        new_lower_limits=new_limits2 * -1, new_upper_limits=new_limits2
    )
    assert connection.dof.limits.lower.position == -new_limits.position
    assert connection.dof.limits.upper.position == new_limits.position
    assert connection.dof.limits.lower.velocity == -new_limits.velocity
    assert connection.dof.limits.upper.velocity == new_limits.velocity
    assert connection.dof.limits.lower.acceleration == -new_limits.acceleration
    assert connection.dof.limits.upper.acceleration == new_limits.acceleration
    assert connection.dof.limits.lower.jerk == -new_limits.jerk
    assert connection.dof.limits.upper.jerk == new_limits.jerk


def test_overwrite_dof_limits_mimic(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup
    connection: ScrewAxisConnection = [
        connection
        for connection in world.get_connections_by_type(
            connection_type=ScrewAxisConnection
        )
        if connection.behaves_like_a_prismatic_connection
    ][0]
    with world.modify_world():
        body = Body(name=PrefixedName(name="muh"))
        mimic_connection = ScrewAxisConnection(
            screw_axis=ScrewAxisConnection.create_prismatic_screw_axis(
                axis=Vector3Dimensional(0, 0, 1)
            ),
            parent=bf,
            child=body,
            offset=23,
            multiplier=-2,
            raw_dof=connection.raw_dof,
        )
        world.add_body(body=body)
        world.add_connection(connection=mimic_connection)

    # when the multiplier is negative, the vel limits shouldn't be swapped
    assert np.isclose(
        mimic_connection.dof.limits.lower.velocity,
        connection.dof.limits.lower.velocity * 2,
    )
    assert np.isclose(
        mimic_connection.dof.limits.upper.velocity,
        connection.dof.limits.upper.velocity * 2,
    )

    new_limits = DerivativeMap(position=0.69, velocity=0.42, acceleration=1337, jerk=23)

    with pytest.raises(UsageError):
        mimic_connection.dof._overwrite_dof_limits(
            new_lower_limits=new_limits * -1, new_upper_limits=new_limits
        )

    mimic_connection.raw_dof._overwrite_dof_limits(
        new_lower_limits=new_limits * -1, new_upper_limits=new_limits
    )

    # Check that limits are correctly applied with negative multiplier and offset
    # Position limits: swapped due to negative multiplier, then scaled and offset applied
    # Lower becomes: new_limits.position * (-2) + 23 = 0.69 * (-2) + 23 = -1.38 + 23 = 21.62
    # Upper becomes: (new_limits * -1).position * (-2) + 23 = -0.69 * (-2) + 23 = 1.38 + 23 = 24.38
    assert np.isclose(mimic_connection.dof.limits.lower.position, 21.62)
    assert np.isclose(mimic_connection.dof.limits.upper.position, 24.38)

    # Velocity limits: only multiplier applied (no offset), but absolute value for limits
    # Since we're dealing with limits, velocity should use abs(multiplier) = 2
    assert np.isclose(
        mimic_connection.dof.limits.lower.velocity, (new_limits * -1).velocity * 2
    )
    assert np.isclose(
        mimic_connection.dof.limits.upper.velocity, new_limits.velocity * 2
    )

    # Acceleration limits: only multiplier applied (no offset), absolute value for limits
    assert np.isclose(
        mimic_connection.dof.limits.lower.acceleration,
        (new_limits * -1).acceleration * 2,
    )
    assert np.isclose(
        mimic_connection.dof.limits.upper.acceleration, new_limits.acceleration * 2
    )

    # Jerk limits: only multiplier applied (no offset), absolute value for limits
    assert np.isclose(
        mimic_connection.dof.limits.lower.jerk, (new_limits * -1).jerk * 2
    )
    assert np.isclose(mimic_connection.dof.limits.upper.jerk, new_limits.jerk * 2)

    # limits are only applied if the new ones are lower
    new_limits2 = DerivativeMap(
        position=3333, velocity=3333, acceleration=3333, jerk=3333
    )

    mimic_connection.raw_dof._overwrite_dof_limits(
        new_lower_limits=new_limits2 * -1, new_upper_limits=new_limits2
    )

    assert np.isclose(mimic_connection.dof.limits.lower.position, 21.62)
    assert np.isclose(mimic_connection.dof.limits.upper.position, 24.38)

    assert np.isclose(
        mimic_connection.dof.limits.lower.velocity, (new_limits * -1).velocity * 2
    )
    assert np.isclose(
        mimic_connection.dof.limits.upper.velocity, new_limits.velocity * 2
    )

    assert np.isclose(
        mimic_connection.dof.limits.lower.acceleration,
        (new_limits * -1).acceleration * 2,
    )
    assert np.isclose(
        mimic_connection.dof.limits.upper.acceleration, new_limits.acceleration * 2
    )

    assert np.isclose(
        mimic_connection.dof.limits.lower.jerk, (new_limits * -1).jerk * 2
    )
    assert np.isclose(mimic_connection.dof.limits.upper.jerk, new_limits.jerk * 2)


def test_missing_world_modification_context(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup
    with pytest.raises(MissingWorldModificationContextError):
        world.add_semantic_annotation(semantic_annotation=Handle(root=l1))


def test_attribute_change_without_world_modification_context_leaves_entity_unchanged():
    world = World()
    body = Body(name=PrefixedName(name="body"))
    with world.modify_world():
        world.add_kinematic_structure_entity(kinematic_structure_entity=body)

    with pytest.raises(MissingWorldModificationContextError):
        body.update_name(name=PrefixedName(name="renamed"))

    assert body.name == PrefixedName(name="body")


def test_dof_removal_simple():
    world = World()
    body1 = Body(name=PrefixedName(name="body1"))
    body2 = Body(name=PrefixedName(name="body2"))
    with world.modify_world():
        c = ScrewAxisConnection.create_with_dofs(
            screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                axis=Vector3Dimensional.Z()
            ),
            world=world,
            parent=body1,
            child=body2,
        )
        world.add_connection(connection=c)
    with world.modify_world():
        world.remove_connection(connection=c)

        c2 = ScrewAxisConnection.create_with_dofs(
            screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                axis=Vector3Dimensional.Z()
            ),
            world=world,
            parent=body1,
            child=body2,
        )
        world.add_connection(connection=c2)


def test_dof_removal():
    world = World()
    body1 = Body(name=PrefixedName(name="body1"))
    with world.modify_world():
        world.add_body(body=body1)

    world2 = World()
    body2 = Body(name=PrefixedName(name="body2"))
    with world2.modify_world():
        world2.add_body(body=body2)

    world.merge_world(other=world2)

    with world.modify_world():
        new_body2 = world.get_kinematic_structure_entity_by_id(entity_id=body2.id)
        world.remove_connection(connection=new_body2.parent_connection)

        c_root_bf = OmniDrive.create_with_dofs(
            parent=body1, child=new_body2, world=world
        )
        world.add_connection(connection=c_root_bf)


def test_actuators(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup

    connection: ScrewAxisConnection = world.get_connection(parent=r1, child=r2)
    dof = connection.dof
    actuator = Actuator(
        name=PrefixedName(name="actuator"),
    )
    actuator.add_dof(dof=dof)
    with world.modify_world():
        world.add_actuator(actuator=actuator)

    assert actuator in world.actuators
    assert world.get_actuator_by_id(entity_id=actuator.id) == actuator


def test_add_body_hash():
    world = World()
    body = Body(name=PrefixedName(name="body"))
    with world.modify_world():
        world.add_body(body=body)

    assert hash(body) in world._world_entity_hash_table

    with world.modify_world():
        world.remove_kinematic_structure_entity(kinematic_structure_entity=body)
    assert hash(body) not in world._world_entity_hash_table


# %% connections are identified by the entities they connect


def test_a_connection_and_its_copy_in_another_world_share_an_id(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup
    connection = world.get_connection(parent=r1, child=r2)

    world_copy = deepcopy(world)
    connection_copy = world_copy.get_connection(
        parent=world_copy.get_kinematic_structure_entity_by_id(entity_id=r1.id),
        child=world_copy.get_kinematic_structure_entity_by_id(entity_id=r2.id),
    )

    assert connection_copy is not connection
    assert connection_copy.id == connection.id


def test_a_connection_leaves_the_offset_it_is_given_without_frames(
    world_setup,  # noqa: F811
):
    """
    One offset can place bodies under several parents, so the connection keeps the
    frames it stamps on a copy and never on the offset it was given.
    """
    world, l1, l2, bf, r1, r2 = world_setup
    parent_T_connection = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=0.1, y=0.2, z=0.3
    )
    connection_T_child = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=0.3, y=0.2, z=0.1
    )

    with world.modify_world():
        world.add_connection(
            connection=FixedConnection(
                parent=bf,
                child=Body(name=PrefixedName(name="placed_by_a_shared_offset")),
                parent_T_connection_expression=parent_T_connection,
                connection_T_child_expression=connection_T_child,
            )
        )

    assert parent_T_connection.reference_frame is None
    assert connection_T_child.child_frame is None


def test_connections_between_different_entities_have_different_ids(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup

    assert (
        world.get_connection(parent=bf, child=l1).id
        != world.get_connection(parent=bf, child=r1).id
    )


def test_the_world_finds_a_connection_by_its_id(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup
    connection = world.get_connection(parent=r1, child=r2)

    assert world.get_world_entity_with_id_by_id(entity_id=connection.id) is connection


def test_a_connection_leaves_the_world_with_its_child(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup
    connection = world.get_connection(parent=r1, child=r2)

    with world.modify_world():
        world.remove_kinematic_structure_entity(kinematic_structure_entity=r2)

    assert world.find_world_entity_with_id(entity_id=connection.id) is None
    assert connection._world is None


def test_adding_a_second_connection_between_connected_entities_keeps_the_first(
    world_setup,
):
    world, l1, l2, bf, r1, r2 = world_setup
    connection = world.get_connection(parent=bf, child=l1)
    number_of_connections = len(world.connections)

    with world.modify_world():
        world.add_connection(connection=FixedConnection(parent=bf, child=l1))

    assert len(world.connections) == number_of_connections
    assert world.get_connection(parent=bf, child=l1) is connection


def test_a_connection_copied_with_a_new_child_connects_the_new_child(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup
    connection: ScrewAxisConnection = world.get_connection(parent=r1, child=r2)
    new_child = Body(name=PrefixedName(name="r3"))

    connection_copy = connection.copy_with_new_child(new_child=new_child)

    assert (
        isinstance(connection_copy, ScrewAxisConnection)
        and connection_copy.behaves_like_a_revolute_connection
    )
    assert connection_copy.parent is r1
    assert connection_copy.child is new_child
    assert connection_copy.raw_dof is connection.raw_dof
    assert (
        connection_copy.id
        == ScrewAxisConnection(
            screw_axis=connection.screw_axis,
            parent=r1,
            child=new_child,
            raw_dof=connection.raw_dof,
        ).id
    )


def test_world_state_trajectory(world_setup, tmp_path):
    """
    A world state trajectory records every appended state, and plots them.
    """
    world, l1, l2, bf, r1, r2 = world_setup

    time = 1337.0

    connection: ScrewAxisConnection = world.get_connection(parent=r1, child=r2)
    dof_uuid = connection.dof.id

    traj = WorldStateTrajectory.from_world_state(state=world.state, time=time)
    cmd = np.array([100.0, 0, 0, 0, 0, 0, 0, 0])
    dt = 0.1

    # Verify initial state
    assert len(traj.times) == 1
    assert traj.times[0] == time
    assert traj.data.shape[0] == 1  # One timestep
    assert traj.data.shape[1] == 4  # Four derivatives (pos, vel, acc, jerk)
    assert traj.data.shape[2] == len(world.state)  # Number of DOFs

    # Store initial state for comparison
    initial_state = deepcopy(world.state)

    for i in range(10):
        time += dt
        world.apply_control_commands(commands=cmd, dt=dt, derivative=Derivatives.jerk)
        traj.append(state=world.state, time=time)

    # Verify final trajectory structure
    assert len(traj.times) == 11  # Initial + 10 appended states
    assert traj.data.shape[0] == 11  # 11 timesteps
    assert traj.data.shape[1] == 4  # Four derivatives
    assert traj.data.shape[2] == len(world.state)  # Number of DOFs

    # Verify time progression
    expected_times = np.array([1337.0 + i * dt for i in range(11)])
    np.testing.assert_allclose(traj.times, expected_times)

    # Verify that the trajectory captures state changes
    # The first DOF should have changed due to jerk command
    assert not np.allclose(traj.data[0, :, 0], traj.data[-1, :, 0])  # First DOF changed
    assert np.allclose(
        traj.data[0, :, 1:], initial_state._data[:, 1:]
    )  # Other DOFs unchanged initially

    plotter = WorldStateTrajectoryPlotter()
    plotter.world_state_trajectory = traj
    plotter.plot_trajectory(file_name=tmp_path / "traj.pdf")

    # Verify world version consistency
    assert traj._world_version == world.get_world_model_manager().version

    # Verify that trajectory data matches current world state
    np.testing.assert_allclose(traj.data[-1, :, :], world.state._data)

    # verify that the state increased on each step
    previous = initial_state[dof_uuid]
    for time, data in list(traj.items())[1:]:
        next = data[dof_uuid]
        assert next.position > previous.position
        assert next.velocity > previous.velocity
        assert next.acceleration > previous.acceleration
        previous = next

    with pytest.raises(NonMonotonicTimeError):
        traj.append(state=world.state, time=time - dt)

    world._notify_model_change()
    with pytest.raises(WrongWorldModelVersion):
        traj.append(state=world.state, time=time + dt)


def test_world_state_trajectory_goes_on_after_adopting_a_model_with_its_degrees_of_freedom(
    world_setup,
) -> None:
    world = world_setup[0]
    trajectory = WorldStateTrajectory.from_world_state(state=world.state, time=0.0)
    world._notify_model_change()

    assert trajectory.records_degrees_of_freedom_of(state=world.state)
    trajectory.adopt_world_model_of(state=world.state)
    trajectory.append(state=world.state, time=1.0)

    assert trajectory.times.tolist() == [0.0, 1.0]


def test_world_state_trajectory_rejects_a_model_with_other_degrees_of_freedom(
    world_setup,
) -> None:
    world = world_setup[0]
    trajectory = WorldStateTrajectory.from_world_state(state=world.state, time=0.0)
    with world.modify_world():
        world.add_connection(
            connection=Connection6DoF.create_with_dofs(
                world=world,
                parent=world.root,
                child=Body(name=PrefixedName(name="free_box")),
            )
        )

    assert not trajectory.records_degrees_of_freedom_of(state=world.state)
    with pytest.raises(WrongWorldModelVersion):
        trajectory.adopt_world_model_of(state=world.state)


def test_merge_into_empty_world(world_setup):
    world, _, _, _, _, _ = world_setup
    world2 = deepcopy(world)
    with world2.modify_world():
        world2.clear()
    world2.merge_world(other=world)


def test_reattach_child_to_new_parent(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup
    # Initial state: l2 is child of l1 via a prismatic connection
    old_child_global_pose = l2.global_transform
    assert l2.parent_connection.parent == l1
    assert l2.parent_connection.behaves_like_a_prismatic_connection

    with world.modify_world():
        world.move_branch_with_fixed_connection(new_parent=bf, branch_root=l2)

    # New state: l2 is child of bf via FixedConnection
    assert l2.parent_connection.parent == bf
    assert isinstance(l2.parent_connection, FixedConnection)
    assert l2 in world.compute_child_kinematic_structure_entities(
        kinematic_structure_entity=bf
    )
    assert l2 not in world.compute_child_kinematic_structure_entities(
        kinematic_structure_entity=l1
    )
    new_child_global_pose = l2.global_transform
    assert np.allclose(old_child_global_pose, new_child_global_pose)


def test_reattach_child_to_new_parent_offline(world_setup):
    """
    The offline path of move_branch_with_fixed_connection re-parents and preserves the
    global pose, like the online path does.

    Mount strategies take this path, because they run inside an already-open
    modification block where recompiling forward kinematics would work against a half-
    edited structure.
    """
    world, l1, l2, bf, r1, r2 = world_setup
    old_child_global_pose = l2.global_transform
    assert l2.parent_connection.behaves_like_a_prismatic_connection

    with world.modify_world():
        world.move_branch_with_fixed_connection(
            new_parent=bf, branch_root=l2, enable_unsafe_inside_world_block=True
        )

    assert l2.parent_connection.parent == bf
    assert isinstance(l2.parent_connection, FixedConnection)
    assert np.allclose(l2.global_transform, old_child_global_pose)


def test_move_branch_preserves_connection_type_and_pose():
    """
    move_branch re-parents a branch keeping its connection type and global pose.

    Covers both the FixedConnection branch (which silently passed an invalid ``_world``
    kwarg before) and the Connection6DoF branch.
    """
    world = World()
    root = Body(name=PrefixedName(name="root"))
    new_parent = Body(name=PrefixedName(name="new_parent"))
    fixed_child = Body(name=PrefixedName(name="fixed_child"))
    free_child = Body(name=PrefixedName(name="free_child"))
    with world.modify_world():
        for body in [root, new_parent, fixed_child, free_child]:
            world.add_kinematic_structure_entity(kinematic_structure_entity=body)
        world.add_connection(
            connection=FixedConnection(
                parent=root,
                child=new_parent,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=1.0, y=2.0, yaw=0.5
                ),
            )
        )
        world.add_connection(
            connection=FixedConnection(
                parent=root,
                child=fixed_child,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=0.3, z=0.4
                ),
            )
        )
        world.add_connection(
            connection=Connection6DoF.create_with_dofs(
                parent=root, child=free_child, world=world
            )
        )

    # FixedConnection branch (this is the path the `_world=self` bug used to break).
    fixed_child_pose = fixed_child.global_transform
    with world.modify_world():
        world.move_branch(branch_root=fixed_child, new_parent=new_parent)
    assert fixed_child.parent_kinematic_structure_entity == new_parent
    assert isinstance(fixed_child.parent_connection, FixedConnection)
    assert np.allclose(fixed_child.global_transform, fixed_child_pose)

    # Connection6DoF branch: type preserved, pose preserved.
    free_child_pose = free_child.global_transform
    with world.modify_world():
        world.move_branch(branch_root=free_child, new_parent=new_parent)
    assert free_child.parent_kinematic_structure_entity == new_parent
    assert isinstance(free_child.parent_connection, Connection6DoF)
    assert np.allclose(free_child.global_transform, free_child_pose)


def test_memoization_clears_only_last_modification_block():
    world = World()
    b1 = Body(name=PrefixedName(name="b1"))
    with world.modify_world():
        world.add_body(body=b1)

    b2 = Body(name=PrefixedName(name="b2"))
    b1_C_b2 = FixedConnection(parent=b2, child=b1)

    with world.modify_world():
        assert world.root == b1

        with world.modify_world():
            world.add_body(body=b2)

        assert world.root == b1

        world.add_connection(connection=b1_C_b2)

    assert world.root == b2


def test_move_branch_offline_preserves_connection_type_and_pose():
    """
    The offline (enable_unsafe_inside_world_block) path of move_branch must, like the
    online path, preserve a FixedConnection and a Connection6DoF and keep the global
    pose.

    The offline path is what the semantic-annotation mounts use, and it runs inside an
    already-open modification block.
    """
    world = World()
    root = Body(name=PrefixedName(name="root"))
    new_parent = Body(name=PrefixedName(name="new_parent"))
    fixed_child = Body(name=PrefixedName(name="fixed_child"))
    free_child = Body(name=PrefixedName(name="free_child"))
    with world.modify_world():
        for body in [root, new_parent, fixed_child, free_child]:
            world.add_kinematic_structure_entity(kinematic_structure_entity=body)
        world.add_connection(
            connection=FixedConnection(
                parent=root,
                child=new_parent,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=1.0, y=2.0, yaw=0.5
                ),
            )
        )
        world.add_connection(
            connection=FixedConnection(
                parent=root,
                child=fixed_child,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=0.3, z=0.4
                ),
            )
        )
        world.add_connection(
            connection=Connection6DoF.create_with_dofs(
                parent=root, child=free_child, world=world
            )
        )

    fixed_child_pose = fixed_child.global_transform
    free_child_pose = free_child.global_transform
    with world.modify_world():
        world.move_branch(
            branch_root=fixed_child,
            new_parent=new_parent,
            enable_unsafe_inside_world_block=True,
        )
        world.move_branch(
            branch_root=free_child,
            new_parent=new_parent,
            enable_unsafe_inside_world_block=True,
        )

    assert fixed_child.parent_kinematic_structure_entity == new_parent
    assert isinstance(fixed_child.parent_connection, FixedConnection)
    assert np.allclose(fixed_child.global_transform, fixed_child_pose)

    assert free_child.parent_kinematic_structure_entity == new_parent
    assert isinstance(free_child.parent_connection, Connection6DoF)
    assert np.allclose(free_child.global_transform, free_child_pose)


def test_move_branch_preserves_active_connection(world_setup):
    """
    move_branch keeps an active 1-DOF connection (e.g. a revolute ScrewAxisConnection) intact - same type and
    same degree of freedom - instead of collapsing it to a FixedConnection, while preserving the pose.
    """
    world, l1, l2, bf, r1, r2 = world_setup
    old_connection = r2.parent_connection
    assert old_connection.behaves_like_a_revolute_connection
    old_dof_id = old_connection.dof.id
    old_pose = r2.global_transform

    with world.modify_world():
        world.move_branch(branch_root=r2, new_parent=bf)

    assert r2.parent_kinematic_structure_entity == bf
    assert r2.parent_connection.behaves_like_a_revolute_connection
    assert r2.parent_connection.dof.id == old_dof_id
    assert np.allclose(r2.global_transform, old_pose)


def test_move_branch_keeps_connection_findable_by_name(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup
    connection_name = r2.parent_connection.name

    with world.modify_world():
        world.move_branch(branch_root=r2, new_parent=bf)

    assert world.get_connection_by_name(name=connection_name) is r2.parent_connection


# %% re-parenting a free-floating branch


def create_world_with_free_floating_child() -> tuple[World, Body, Body]:
    """
    Builds a world where ``free_child`` hangs off the root by a :class:`Connection6DoF`
    and ``new_parent`` sits elsewhere under the root.

    :return: The world, the free-floating child and the body to re-parent it onto.
    """
    world = World()
    root = Body(name=PrefixedName(name="root"))
    new_parent = Body(name=PrefixedName(name="new_parent"))
    free_child = Body(name=PrefixedName(name="free_child"))
    with world.modify_world():
        for body in [root, new_parent, free_child]:
            world.add_kinematic_structure_entity(kinematic_structure_entity=body)
        world.add_connection(
            connection=FixedConnection(
                parent=root,
                child=new_parent,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=1.0, y=2.0, yaw=0.5
                ),
            )
        )
        world.add_connection(
            connection=Connection6DoF.create_with_dofs(
                parent=root, child=free_child, world=world
            )
        )
    free_child.parent_connection.origin = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=0.3, y=-0.7, z=0.2, yaw=1.1, reference_frame=root
        )
    )
    return world, free_child, new_parent


def test_move_branch_preserves_free_connection_degrees_of_freedom():
    """
    move_branch keeps a Connection6DoF's degrees of freedom instead of replacing them
    with fresh ones, while preserving the branch's global pose.

    Re-using the degrees of freedom is what keeps the world state layout stable across
    the move.
    """
    world, free_child, new_parent = create_world_with_free_floating_child()
    old_dof_ids = [dof.id for dof in free_child.parent_connection.passive_dofs]
    old_pose = free_child.global_transform

    with world.modify_world():
        world.move_branch(branch_root=free_child, new_parent=new_parent)

    assert free_child.parent_kinematic_structure_entity == new_parent
    assert isinstance(free_child.parent_connection, Connection6DoF)
    assert [dof.id for dof in free_child.parent_connection.passive_dofs] == old_dof_ids
    assert np.allclose(free_child.global_transform, old_pose)


def test_move_branch_keeps_world_state_array_identity():
    """
    move_branch of a Connection6DoF branch must not reallocate the world state array.

    Compiled functions bind memory views of that array, so replacing it silently
    detaches them from the live state.
    """
    world, free_child, new_parent = create_world_with_free_floating_child()
    state_data_before_move = world.state._data

    with world.modify_world():
        world.move_branch(branch_root=free_child, new_parent=new_parent)

    assert world.state._data is state_data_before_move


def test_rolling_back_a_move_returns_a_free_floating_branch_to_its_pose():
    """
    Rolling back the move of a free-floating branch puts it where it was, not at the
    pose its degrees of freedom hold relative to the new parent.
    """
    world, free_child, new_parent = create_world_with_free_floating_child()
    global_pose = free_child.global_transform.to_np()
    version = world.get_world_model_manager().version

    with world.modify_world():
        world.move_branch(branch_root=free_child, new_parent=new_parent)
    world.rollback_to_version(version=version)

    np.testing.assert_allclose(free_child.global_transform.to_np(), global_pose)


def test_move_branch_resets_free_connection_derivatives():
    """
    move_branch leaves the re-used degrees of freedom without any residual motion.

    The world integrates every degree of freedom, including passive ones, so a leftover
    velocity would make the re-parented branch drift away from its new parent.
    """
    world, free_child, new_parent = create_world_with_free_floating_child()
    for dof in free_child.parent_connection.passive_dofs:
        world.state[dof.id].velocity = 0.3
        world.state[dof.id].acceleration = 0.2
        world.state[dof.id].jerk = 0.1

    with world.modify_world():
        world.move_branch(branch_root=free_child, new_parent=new_parent)

    for dof in free_child.parent_connection.passive_dofs:
        assert world.state[dof.id].velocity == 0
        assert world.state[dof.id].acceleration == 0
        assert world.state[dof.id].jerk == 0


# %% re-parenting a driven branch


def create_world_with_driven_child(
    drive_type: type[WheeledDrive],
) -> tuple[World, Body, Body]:
    """
    Builds a world where ``driven_child`` hangs off the root by ``drive_type`` and
    ``new_parent`` sits elsewhere under the root.

    :param drive_type: The drive connecting the child to the root.
    :return: The world, the driven child and the body to re-parent it onto.
    """
    world = World()
    root = Body(name=PrefixedName(name="root"))
    new_parent = Body(name=PrefixedName(name="new_parent"))
    driven_child = Body(name=PrefixedName(name="driven_child"))
    with world.modify_world():
        for body in [root, new_parent, driven_child]:
            world.add_kinematic_structure_entity(kinematic_structure_entity=body)
        world.add_connection(
            connection=FixedConnection(
                parent=root,
                child=new_parent,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=1.0, y=2.0, z=0.4, yaw=0.5
                ),
            )
        )
        world.add_connection(
            connection=drive_type.create_with_dofs(
                parent=root, child=driven_child, world=world
            )
        )
    driven_child.parent_connection.origin = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=0.3, y=-0.7, yaw=1.1, reference_frame=root
        )
    )
    return world, driven_child, new_parent


@pytest.mark.parametrize("drive_type", [OmniDrive, DifferentialDrive])
def test_move_branch_preserves_drive(drive_type):
    """
    move_branch keeps a wheeled drive intact - same type and same degrees of freedom -
    so a robot re-parented onto a carrier can still be driven afterwards.
    """
    world, driven_child, new_parent = create_world_with_driven_child(drive_type)
    old_connection = driven_child.parent_connection
    old_dof_ids = [
        dof.id for dof in old_connection.active_dofs + old_connection.passive_dofs
    ]
    old_pose = driven_child.global_transform

    with world.modify_world():
        world.move_branch(branch_root=driven_child, new_parent=new_parent)

    new_connection = driven_child.parent_connection
    assert driven_child.parent_kinematic_structure_entity == new_parent
    assert isinstance(new_connection, drive_type)
    assert [
        dof.id for dof in new_connection.active_dofs + new_connection.passive_dofs
    ] == old_dof_ids
    assert np.allclose(driven_child.global_transform, old_pose)


def test_reset_state_context(pr2_world_state_reset):
    state_copy = pr2_world_state_reset.state._data.copy()
    with pr2_world_state_reset.reset_state_context():
        pr2_world_state_reset.get_body_by_name(
            name="base_footprint"
        ).parent_connection.origin = (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=10, y=10, z=0)
        )
    assert np.allclose(state_copy, pr2_world_state_reset.state._data)


def test_copy_for_world():

    w1 = World()
    w2 = World()
    b1_uuid = UUID(int=1)
    b1_w1 = Body(
        name=PrefixedName(name="b1"),
        collision=ShapeCollection(shapes=[Box(scale=Scale())]),
        id=b1_uuid,
    )

    milk = Milk(root=b1_w1)
    with w1.modify_world():
        w1.add_body(body=b1_w1)
        w1.add_semantic_annotation(semantic_annotation=milk)

    b1_w2 = b1_w1.copy_for_world(world=w2)

    assert b1_w2.id == b1_w1.id
    assert b1_w2.name == b1_w1.name
    assert b1_w2.collision == b1_w1.collision

    with w2.modify_world():
        w2.add_body(body=b1_w2)
    copied_milk = milk.copy_for_world(world=w2)

    assert copied_milk.root == b1_w2


def make_bodies(*names: tuple) -> list:
    return [Body(name=PrefixedName(name=name, prefix=prefix)) for name, prefix in names]


def test_suggest_typo_in_string_name():
    bodies = make_bodies(("torso_lift_link", "pr2"), ("head_pan_link", "pr2"))
    suggestions = World._suggest_world_entity_names(
        name="torso_lft_link", world_entity_iterable=bodies
    )
    assert suggestions == [PrefixedName(name="torso_lift_link", prefix="pr2")]


def test_suggest_typo_in_prefixed_name():
    bodies = make_bodies(("torso_lift_link", "pr2"), ("head_pan_link", "pr2"))
    suggestions = World._suggest_world_entity_names(
        name=PrefixedName(name="torso_lft_link", prefix="pr2"),
        world_entity_iterable=bodies,
    )
    assert suggestions == [PrefixedName(name="torso_lift_link", prefix="pr2")]


def test_suggest_same_bare_name_with_different_prefix():
    bodies = make_bodies(("base_link", "pr2"), ("head_pan_link", "pr2"))
    suggestions = World._suggest_world_entity_names(
        name=PrefixedName(name="base_link", prefix="kitchen"),
        world_entity_iterable=bodies,
    )
    assert suggestions == [PrefixedName(name="base_link", prefix="pr2")]


def test_suggest_returns_all_prefixes_of_exact_bare_name_match():
    bodies = make_bodies(("base_link", "pr2"), ("base_link", "kitchen"))
    suggestions = World._suggest_world_entity_names(
        name=PrefixedName(name="base_link", prefix="unknown"),
        world_entity_iterable=bodies,
    )
    assert suggestions == [
        PrefixedName(name="base_link", prefix="pr2"),
        PrefixedName(name="base_link", prefix="kitchen"),
    ]


def test_suggest_exact_bare_name_matches_rank_before_fuzzy_matches():
    # the fuzzy candidate comes first in the iterable to prove ordering is by match
    # quality, not iteration order
    bodies = make_bodies(("torsoo", "b"), ("torso", "a"))
    suggestions = World._suggest_world_entity_names(
        name=PrefixedName(name="torso", prefix="x"), world_entity_iterable=bodies
    )
    assert suggestions == [
        PrefixedName(name="torso", prefix="a"),
        PrefixedName(name="torsoo", prefix="b"),
    ]


def test_suggest_fuzzy_match_expands_to_all_prefixes():
    bodies = make_bodies(("torso_lift_link", "pr2"), ("torso_lift_link", "pr2_copy"))
    suggestions = World._suggest_world_entity_names(
        name="torso_lft_link", world_entity_iterable=bodies
    )
    assert suggestions == [
        PrefixedName(name="torso_lift_link", prefix="pr2"),
        PrefixedName(name="torso_lift_link", prefix="pr2_copy"),
    ]


def test_suggest_no_duplicates_when_exact_match_is_also_fuzzy_match():
    bodies = make_bodies(("torso", "pr2"))
    suggestions = World._suggest_world_entity_names(
        name=PrefixedName(name="torso", prefix="wrong"), world_entity_iterable=bodies
    )
    assert suggestions == [PrefixedName(name="torso", prefix="pr2")]


def test_suggest_respects_default_max_suggestions():
    bodies = make_bodies(*[("base_link", prefix) for prefix in "abcde"])
    suggestions = World._suggest_world_entity_names(
        name=PrefixedName(name="base_link", prefix="unknown"),
        world_entity_iterable=bodies,
    )
    assert suggestions == [
        PrefixedName(name="base_link", prefix="a"),
        PrefixedName(name="base_link", prefix="b"),
        PrefixedName(name="base_link", prefix="c"),
    ]


def test_suggest_respects_explicit_max_suggestions():
    bodies = make_bodies(*[("base_link", prefix) for prefix in "abcde"])
    suggestions = World._suggest_world_entity_names(
        name=PrefixedName(name="base_link", prefix="unknown"),
        world_entity_iterable=bodies,
        max_suggestions=2,
    )
    assert len(suggestions) == 2


def test_suggest_no_similar_names_returns_empty():
    bodies = make_bodies(("alpha", None), ("beta", None))
    assert (
        World._suggest_world_entity_names(
            name="quaternion", world_entity_iterable=bodies
        )
        == []
    )


def test_suggest_empty_iterable_returns_empty():
    assert (
        World._suggest_world_entity_names(name="anything", world_entity_iterable=[])
        == []
    )
    assert (
        World._suggest_world_entity_names(
            name=PrefixedName(name="anything", prefix="prefix"),
            world_entity_iterable=[],
        )
        == []
    )


def test_not_found_error_contains_suggestions(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup
    with pytest.raises(WorldEntityNotFoundError) as exc_info:
        world.get_kinematic_structure_entity_by_name(name="rooot")
    assert exc_info.value.suggestions == [PrefixedName(name="root", prefix="world")]
    assert "Suggestion: did you mean" in str(exc_info.value)
    assert "world/root" in str(exc_info.value)


def test_not_found_error_with_wrong_prefix_suggests_existing_entity(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup
    with pytest.raises(WorldEntityNotFoundError) as exc_info:
        world.get_body_by_name(name=PrefixedName(name="l1", prefix="wrong_prefix"))
    assert exc_info.value.suggestions == [l1.name]


def test_not_found_error_without_suggestions(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup
    with pytest.raises(WorldEntityNotFoundError) as exc_info:
        world.get_body_by_name(name="quaternion_flux_capacitor")
    assert exc_info.value.suggestions == []
    assert "Suggestion" not in str(exc_info.value)


def test_not_found_error_suggestions_for_connections(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup
    with pytest.raises(WorldEntityNotFoundError) as exc_info:
        world.get_connection_by_name(name="l1_T_l3")
    assert PrefixedName(name="l1_T_l2") in exc_info.value.suggestions


def test_clearing_the_world_detaches_connections():
    world = World()
    root = Body(name=PrefixedName(name="root", prefix="review"))
    child = Body(name=PrefixedName(name="child", prefix="review"))
    collision = Box(
        scale=Scale(),
        origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            reference_frame=child
        ),
    )
    child.collision = ShapeCollection(shapes=[collision], reference_frame=child)
    with world.modify_world():
        world.add_kinematic_structure_entity(kinematic_structure_entity=root)
        world.add_kinematic_structure_entity(kinematic_structure_entity=child)
        connection = FixedConnection(parent=root, child=child)
        world.add_connection(connection=connection)

    with world.modify_world():
        world._clear_world_entities()

    assert connection._world is None


def test_robot_velocity_limit_setup_does_not_touch_environment_joints():

    def _make_box_body(name: str, scale: Scale = Scale(x=1.0, y=1.0, z=1.0)) -> Body:
        body = Body(name=PrefixedName(name=name, prefix="review"))
        collision = Box(
            scale=scale,
            origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                reference_frame=body
            ),
        )
        body.collision = ShapeCollection(shapes=[collision], reference_frame=body)
        return body

    world = World()
    root = Body(name=PrefixedName(name="root", prefix="review"))
    robot_base = _make_box_body("robot_base")
    robot_link = _make_box_body("robot_link")
    drawer_body = _make_box_body("drawer_body")

    env_limits = DegreeOfFreedomLimits.from_position_range_and_speed(maximum_speed=10.0)
    with world.modify_world():
        for b in [root, robot_base, robot_link, drawer_body]:
            world.add_kinematic_structure_entity(kinematic_structure_entity=b)
        world.add_connection(connection=FixedConnection(parent=root, child=robot_base))
        robot_joint = ScrewAxisConnection.create_with_dofs(
            screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                axis=Vector3Dimensional.Z(reference_frame=robot_base)
            ),
            world=world,
            parent=robot_base,
            child=robot_link,
        )
        world.add_connection(connection=robot_joint)
        drawer_joint = ScrewAxisConnection.create_with_dofs(
            screw_axis=ScrewAxisConnection.create_prismatic_screw_axis(
                axis=Vector3Dimensional.X(reference_frame=root)
            ),
            world=world,
            parent=root,
            child=drawer_body,
            dof_limits=env_limits,
        )
        world.add_connection(connection=drawer_joint)

    MinimalRobot.from_branch_in_world(branch_root=robot_base)

    # the environment joint does not belong to the robot and must keep its limits
    assert drawer_joint.raw_dof.limits.upper.velocity == pytest.approx(10.0)
    assert drawer_joint.raw_dof.limits.lower.velocity == pytest.approx(-10.0)


def test_get_semantic_annotation_by_id_raises_package_exception():
    world = World()
    with pytest.raises(WorldEntityNotFoundError):
        world.get_semantic_annotation_by_id(entity_id=uuid4())


def test_failed_add_without_context_does_not_brick_the_world():
    world = World()
    body = Body(name=PrefixedName(name="body", prefix="review"))

    with pytest.raises(MissingWorldModificationContextError):
        world.add_kinematic_structure_entity(kinematic_structure_entity=body)

    with world.modify_world():
        world.add_kinematic_structure_entity(kinematic_structure_entity=body)

    assert body in world.bodies


def test_hash_table_lookup_survives_annotation_mutation():

    @dataclass(eq=False, kw_only=True)
    class ReviewAnnotation(SemanticAnnotation):
        """
        Semantic annotation with a mutable entity list, for hash-stability tests.
        """

        parts: list[Body] = field(default_factory=list)

    def _make_box_body(name: str, scale: Scale = Scale(x=1.0, y=1.0, z=1.0)) -> Body:
        body = Body(name=PrefixedName(name=name, prefix="review"))
        collision = Box(
            scale=scale,
            origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                reference_frame=body
            ),
        )
        body.collision = ShapeCollection(shapes=[collision], reference_frame=body)
        return body

    world = World()
    root = Body(name=PrefixedName(name="root", prefix="review"))
    child = _make_box_body("child")
    with world.modify_world():
        world.add_kinematic_structure_entity(kinematic_structure_entity=root)
        world.add_kinematic_structure_entity(kinematic_structure_entity=child)
        connection = FixedConnection(parent=root, child=child)
        world.add_connection(connection=connection)

    extra = _make_box_body("extra")
    with world.modify_world():
        world.add_kinematic_structure_entity(kinematic_structure_entity=extra)
        world.add_connection(connection=FixedConnection(parent=root, child=extra))
        annotation = ReviewAnnotation(
            name=PrefixedName(name="annotation", prefix="review"), parts=[child]
        )
        world.add_semantic_annotation(semantic_annotation=annotation)

    annotation.parts.append(extra)

    assert world._world_entity_hash_table.get(hash(annotation)) is annotation


def test_validation_still_works_with_python_optimize_flag():
    snippet = (
        "from semantic_digital_twin.world import World\n"
        "from semantic_digital_twin.world_description.world_entity import Body\n"
        "from semantic_digital_twin.datastructures.prefixed_name import PrefixedName\n"
        "world = World()\n"
        "# build an invalid world (two disconnected roots) behind the back of the\n"
        "# modification machinery, then validate it: validation must fail\n"
        "world.kinematic_structure.add_node(Body(name=PrefixedName('a')))\n"
        "world.kinematic_structure.add_node(Body(name=PrefixedName('b')))\n"
        "world.validate()\n"
    )
    result = subprocess.run(
        [sys.executable, "-O", "-c", snippet],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode != 0, (
        "an invalid world (two roots) passed validation under python -O:\n"
        + result.stdout
        + result.stderr
    )


def test_world_entity_equality_works_across_subclasses():
    @dataclass(eq=False, kw_only=True)
    class EntityA(WorldEntityWithID):
        pass

    @dataclass(eq=False, kw_only=True)
    class EntityB(EntityA):
        pass

    shared_id = uuid4()
    entity_a = EntityA(id=shared_id)
    entity_b = EntityB(id=shared_id)

    assert hash(entity_a) == hash(entity_b)
    assert entity_a == entity_b


def test_reset_state_context_restores_state_on_exception(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup
    connection: ScrewAxisConnection = world.get_connection(parent=l1, child=l2)
    connection.position = 0.0

    with pytest.raises(RuntimeError):
        with world.reset_state_context():
            connection.position = 1.0
            raise RuntimeError("simulated user error")

    assert connection.position == pytest.approx(0.0)


def test_exception_after_a_modification_raises_partially_applied_world_modification_error():
    """
    When an exception escapes a modify_world block, the current modification block is
    discarded but the already-applied modifications are not rolled back.

    The error names those modifications and is caused by the exception that escaped.
    """
    world = World()
    body_1 = Body(name=PrefixedName(name="body_1", prefix="review"))
    body_2 = Body(name=PrefixedName(name="body_2", prefix="review"))
    with world.modify_world():
        world.add_kinematic_structure_entity(kinematic_structure_entity=body_1)

    user_error = RuntimeError("simulated user error")
    with pytest.raises(PartiallyAppliedWorldModificationError) as error_info:
        with world.modify_world():
            world.add_kinematic_structure_entity(kinematic_structure_entity=body_2)
            world.add_connection(
                connection=FixedConnection(parent=body_1, child=body_2)
            )
            raise user_error

    assert error_info.value.cause is user_error
    assert error_info.value.__cause__ is user_error
    assert [
        type(modification) for modification in error_info.value.applied_modifications
    ] == [AddKinematicStructureEntityModification, AddConnectionModification]


def test_memoized_queries_match_graph_after_exception():
    world = World()
    body_1 = Body(name=PrefixedName(name="body_1", prefix="review"))
    body_2 = Body(name=PrefixedName(name="body_2", prefix="review"))
    with world.modify_world():
        world.add_kinematic_structure_entity(kinematic_structure_entity=body_1)

    with pytest.raises(PartiallyAppliedWorldModificationError):
        with world.modify_world():
            world.add_kinematic_structure_entity(kinematic_structure_entity=body_2)
            raise RuntimeError("simulated user error")

    graph_names = {b.name.name for b in world.kinematic_structure.nodes()}
    memoized_names = {b.name.name for b in world.bodies}
    assert memoized_names == graph_names


def test_world_accepts_modification_block_after_a_partially_applied_one():
    world = World()
    body_1 = Body(name=PrefixedName(name="body_1", prefix="review"))
    body_2 = Body(name=PrefixedName(name="body_2", prefix="review"))
    with world.modify_world():
        world.add_kinematic_structure_entity(kinematic_structure_entity=body_1)

    with pytest.raises(PartiallyAppliedWorldModificationError):
        with world.modify_world():
            world.add_connection(
                connection=FixedConnection(parent=body_1, child=body_2)
            )
            raise RuntimeError("simulated user error")

    assert not world.world_is_being_modified
    with world.modify_world(publish_changes=False):
        pass


def test_modification_block_after_a_partially_applied_one_records_only_its_own_modifications():
    world = World()
    body_1 = Body(name=PrefixedName(name="body_1", prefix="review"))
    body_2 = Body(name=PrefixedName(name="body_2", prefix="review"))
    body_3 = Body(name=PrefixedName(name="body_3", prefix="review"))
    with world.modify_world():
        world.add_kinematic_structure_entity(kinematic_structure_entity=body_1)

    with pytest.raises(PartiallyAppliedWorldModificationError):
        with world.modify_world():
            world.add_connection(
                connection=FixedConnection(parent=body_1, child=body_2)
            )
            raise RuntimeError("simulated user error")

    with world.modify_world():
        world.add_kinematic_structure_entity(kinematic_structure_entity=body_3)
        world.add_connection(connection=FixedConnection(parent=body_1, child=body_3))

    added_entity_ids = [
        modification.kinematic_structure_entity.id
        for modification in world.modification_history[-1].modifications
        if isinstance(modification, AddKinematicStructureEntityModification)
    ]
    assert added_entity_ids == [body_3.id]


def test_is_kinematic_structure_entity_in_world_by_name(world_setup):
    world, l1, *_ = world_setup
    assert world.is_kinematic_structure_entity_in_world_by_name(name="l1")
    assert not world.is_kinematic_structure_entity_in_world_by_name(name="nonexistent")


# %% moving a branch moves its connection


def test_move_branch_moves_the_connection_itself(world_setup):
    """
    Whoever holds the connection above a branch, such as a synchronizer writing its
    odometry into a drive, still holds the connection of that branch after it moved.
    """
    world, l1, l2, bf, r1, r2 = world_setup
    connection = r2.parent_connection

    with world.modify_world():
        world.move_branch(branch_root=r2, new_parent=bf)

    assert r2.parent_connection is connection
    assert connection.parent is bf
    assert connection._world is world
    assert world.get_connection(parent=bf, child=r2) is connection


def test_a_moved_connection_carries_the_id_of_its_new_parent_and_child(world_setup):
    """
    The id of a connection stays derived from what it connects, so a world rebuilt from
    the moved connection identifies it the same way.
    """
    world, l1, l2, bf, r1, r2 = world_setup

    with world.modify_world():
        world.move_branch(branch_root=r2, new_parent=bf)

    assert r2.parent_connection.id == FixedConnection(parent=bf, child=r2).id
    assert world.get_world_entity_with_id_by_id(entity_id=r2.parent_connection.id) is (
        r2.parent_connection
    )


def test_moving_a_branch_is_recorded_as_one_move(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup

    with world.modify_world():
        world.move_branch(branch_root=r2, new_parent=bf)

    assert [type(modification) for modification in world.modification_history[-1]] == [
        MoveBranchModification
    ]


def test_rolling_back_a_move_returns_the_branch_with_its_connection(world_setup):
    """
    Reverting the move puts the same connection back under its old parent, with its old
    offset, so the branch is where it was.
    """
    world, l1, l2, bf, r1, r2 = world_setup
    connection = r2.parent_connection
    parent_T_connection = connection.parent_T_connection_expression.to_np()
    global_pose = r2.global_transform.to_np()
    version = world.get_world_model_manager().version

    with world.modify_world():
        world.move_branch(branch_root=r2, new_parent=bf)
    world.rollback_to_version(version=version)

    assert r2.parent_connection is connection
    assert connection.parent is r1
    np.testing.assert_allclose(
        connection.parent_T_connection_expression.to_np(), parent_T_connection
    )
    np.testing.assert_allclose(r2.global_transform.to_np(), global_pose)


def test_a_world_with_a_moved_branch_replays_from_its_history(world_setup):
    world, l1, l2, bf, r1, r2 = world_setup
    with world.modify_world():
        world.move_branch(branch_root=r2, new_parent=bf)

    assert_rebuilds_to_same_structure(world, World(name="other"))


def test_rolling_back_a_block_that_moves_a_replaced_connection_again(world_setup):
    """
    A block may move a branch, replace the connection above it and move it again; its
    rollback moves each of the two connections, not the one it looked up first.
    """
    world, l1, l2, bf, r1, r2 = world_setup
    connection = r2.parent_connection
    version = world.get_world_model_manager().version

    with world.modify_world():
        world.move_branch(
            branch_root=r2, new_parent=bf, enable_unsafe_inside_world_block=True
        )
        world.remove_connection(connection=connection)
        world.add_connection(connection=FixedConnection(parent=l1, child=r2))
        world.move_branch(
            branch_root=r2, new_parent=l2, enable_unsafe_inside_world_block=True
        )
    world.rollback_to_version(version=version)

    assert r2.parent_connection is connection
    assert connection.parent is r1


def test_a_connection_moved_away_and_back_is_replayed_with_its_original_offset(
    world_setup,
):
    """
    A connection that returns to the parent it was added under, at another offset, is
    still added at the offset it was added with; the later moves set the new one.
    """
    world, l1, l2, bf, r1, r2 = world_setup
    parent_T_connection = r1.parent_connection.parent_T_connection_expression.to_np()
    [add] = [
        modification
        for block in world.modification_history
        for modification in block
        if isinstance(modification, AddConnectionModification)
        and modification.connection.child is r1
    ]
    with world.modify_world():
        world.move_branch(branch_root=r1, new_parent=l2)
    [degree_of_freedom] = l2.parent_connection.dofs
    world.state[degree_of_freedom.id].position = 0.7
    world.notify_state_change()
    with world.modify_world():
        world.move_branch(branch_root=r1, new_parent=bf)

    np.testing.assert_allclose(
        add.connection_as_added().parent_T_connection_expression.to_np(),
        parent_T_connection,
    )


# %% moving a branch keeps both worlds replayable


def world_with_branch(branch_length: int) -> tuple[World, Body]:
    """
    Build a world whose root carries one branch of the requested length.

    :param branch_length: Number of bodies hanging below the branch root.
    :return: The world and the root of its branch.
    """
    world = World(name="source")
    branch_root = Body(name=PrefixedName(name="branch_root"))
    with world.modify_world():
        world.add_connection(
            connection=FixedConnection(
                parent=Body(name=PrefixedName(name="root")), child=branch_root
            )
        )
        parent = branch_root
        for index in range(branch_length):
            child = Body(name=PrefixedName(name=f"branch_body_{index}"))
            world.add_connection(connection=FixedConnection(parent=parent, child=child))
            parent = child
    return world, branch_root


def assert_rebuilds_to_same_structure(world: World, other_world: World) -> None:
    """
    Assert that replaying a world's own history onto an empty world reproduces it.

    Both worlds release their entities first, because a world loaded from the database
    replays a history whose entities belong to no world yet, and an entity can belong to
    at most one world.

    :param world: The world whose recorded history is replayed.
    :param other_world: The other side of the move, which must let its entities go.
    """
    entity_names = {entity.name.name for entity in world.kinematic_structure_entities}
    connection_count = len(world.connections)
    connected_names = connected_entity_names(world)
    recorded_blocks = list(world.get_world_model_manager().model_modification_blocks)

    for world_to_release in (world, other_world):
        with world_to_release.modify_world():
            world_to_release._clear_world_entities()

    rebuilt = World(name=world.name)
    with rebuilt.modify_world():
        for block in recorded_blocks:
            block.apply(world=rebuilt)

    assert {
        entity.name.name for entity in rebuilt.kinematic_structure_entities
    } == entity_names
    assert len(rebuilt.connections) == connection_count
    assert connected_entity_names(rebuilt) == connected_names


def connected_entity_names(world: World) -> set[tuple[str, str]]:
    """
    :return: The names of the parent and the child of every connection of ``world``.
    """
    return {
        (connection.parent.name.name, connection.child.name.name)
        for connection in world.connections
    }


def test_world_a_multi_body_branch_moved_into_replays_from_its_own_history():
    """
    The world a branch is moved into records a history that starts from nothing.

    Every connection has to leave the world that holds it. Cleaning it up in the new
    world instead opens that world's history with the removal of a connection it never
    added, and the history no longer rebuilds it.
    """
    world, branch_root = world_with_branch(branch_length=2)
    new_world = world.move_branch_to_new_world(new_root=branch_root)

    assert_rebuilds_to_same_structure(new_world, world)


def test_world_a_multi_body_branch_moved_out_of_replays_from_its_own_history():
    """
    The world a branch is moved out of keeps a history that still rebuilds it.

    Entities may only leave after the connections naming them, otherwise the recorded
    removal of a connection refers to entities the replay has dropped.
    """
    world, branch_root = world_with_branch(branch_length=2)
    new_world = world.move_branch_to_new_world(new_root=branch_root)

    assert_rebuilds_to_same_structure(world, new_world)


def test_world_a_single_body_branch_moved_into_replays_from_its_own_history():
    """
    A branch of a single body detaches its connection before its body, and the world it
    moves into stays replayable.
    """
    world, branch_root = world_with_branch(branch_length=0)
    new_world = world.move_branch_to_new_world(new_root=branch_root)

    assert_rebuilds_to_same_structure(new_world, world)


def test_world_a_single_body_branch_moved_out_of_replays_from_its_own_history():
    """
    A branch of a single body leaves behind a world that stays replayable.
    """
    world, branch_root = world_with_branch(branch_length=0)
    new_world = world.move_branch_to_new_world(new_root=branch_root)

    assert_rebuilds_to_same_structure(world, new_world)


def test_world_does_not_record_removing_a_connection_it_does_not_hold():
    """
    A world only records the removal of a connection it actually holds.

    Recording it regardless is what lets a history open with the removal of something
    nothing ever added, which no replay can reproduce.
    """
    world, branch_root = world_with_branch(branch_length=1)
    connection = branch_root.parent_connection
    other_world = World(name="other")

    with other_world.modify_world():
        other_world.remove_connection(connection=connection)

    recorded_modifications = [
        modification
        for block in other_world.get_world_model_manager().model_modification_blocks
        for modification in block
    ]
    assert recorded_modifications == []
    assert connection in world.connections


def recorded_modifications(world: World) -> list:
    """
    Flatten every modification recorded so far by a world's model manager.

    :param world: The world whose recorded history is inspected.
    :return: The modifications recorded across all of the world's modification blocks.
    """
    return [
        modification
        for block in world.get_world_model_manager().model_modification_blocks
        for modification in block
    ]


def test_world_does_not_record_removing_a_kinematic_structure_entity_it_does_not_hold():
    """
    A world only records the removal of a kinematic_structure_entity it actually holds.
    """
    world = World(name="source")
    body = Body(name=PrefixedName(name="body"))
    with world.modify_world():
        world.add_body(body=body)
    other_world = World(name="other")

    with other_world.modify_world():
        other_world.remove_kinematic_structure_entity(kinematic_structure_entity=body)

    assert recorded_modifications(other_world) == []
    assert body in world.kinematic_structure_entities


def test_world_removing_a_connection_after_its_child_records_it_once():
    """
    A connection that left the world with its child is not removed a second time, so the
    order of the two removals leaves a history that still rebuilds the world.
    """
    world, branch_root = world_with_branch(branch_length=1)
    leaf = branch_root.child_kinematic_structure_entities[0]
    leaf_connection = leaf.parent_connection
    modifications_before_removal = len(recorded_modifications(world))

    with world.modify_world():
        world.remove_kinematic_structure_entity(kinematic_structure_entity=leaf)
        world.remove_connection(connection=leaf_connection)

    assert [
        type(modification)
        for modification in recorded_modifications(world)[modifications_before_removal:]
    ] == [RemoveConnectionModification, RemoveKinematicStructureEntityModification]
    assert_rebuilds_to_same_structure(world, World(name="other"))


def test_world_does_not_record_removing_a_degree_of_freedom_it_does_not_hold(
    world_setup,
):
    """
    A world only records the removal of a degree of freedom it actually holds.
    """
    world, l1, l2, bf, r1, r2 = world_setup
    connection: ScrewAxisConnection = world.get_connection(parent=r1, child=r2)
    dof = connection.dof
    other_world = World(name="other")

    with other_world.modify_world():
        other_world.remove_degree_of_freedom(dof=dof)

    assert recorded_modifications(other_world) == []
    assert dof in world.degrees_of_freedom


def test_world_does_not_record_removing_a_semantic_annotation_it_does_not_hold():
    """
    A world only records the removal of a semantic annotation it actually holds.
    """
    world = World(name="source")
    annotation = SemanticAnnotation(name=PrefixedName(name="annotation"))
    with world.modify_world():
        world.add_semantic_annotation(semantic_annotation=annotation)
    other_world = World(name="other")

    with other_world.modify_world():
        other_world.remove_semantic_annotation(semantic_annotation=annotation)

    assert recorded_modifications(other_world) == []
    assert annotation in world.semantic_annotations


def test_removing_a_semantic_annotation_keeps_an_equal_one():
    """
    Removing one of two equal semantic annotations removes that instance and keeps the
    other one in the world.
    """
    world = World()
    body = Body(name=PrefixedName(name="milk"))
    kept = Milk(root=body)
    removed = Milk(root=body)
    with world.modify_world():
        world.add_kinematic_structure_entity(kinematic_structure_entity=body)
        world.add_semantic_annotation(semantic_annotation=kept)
    with world.modify_world():
        world.add_semantic_annotation(semantic_annotation=removed)

    with world.modify_world():
        world.remove_semantic_annotation(semantic_annotation=removed)

    assert len(world.semantic_annotations) == 1
    assert world.semantic_annotations[0] is kept
    assert kept._world is world


def test_world_does_not_record_removing_an_actuator_it_does_not_hold():
    """
    A world only records the removal of an actuator it actually holds.
    """
    world = World(name="source")
    actuator = Actuator(name=PrefixedName(name="actuator"))
    with world.modify_world():
        world.add_actuator(actuator=actuator)
    other_world = World(name="other")

    with other_world.modify_world():
        other_world.remove_actuator(actuator=actuator)

    assert recorded_modifications(other_world) == []
    assert actuator in world.actuators


def test_column_indices_locate_the_requested_degrees_of_freedom(world_setup):
    world, *_ = world_setup
    dofs = list(world.degrees_of_freedom)
    for index, dof in enumerate(dofs):
        world.state[dof.id].velocity = 0.1 * (index + 1)

    columns = world.state.column_indices(dofs=dofs)

    velocities = world.state.velocities
    assert [velocities[column] for column in columns] == pytest.approx(
        [0.1 * (index + 1) for index in range(len(dofs))]
    )


def test_column_indices_follow_the_requested_order(world_setup):
    world, *_ = world_setup
    dofs = list(world.degrees_of_freedom)

    assert (
        world.state.column_indices(dofs=list(reversed(dofs)))
        == world.state.column_indices(dofs=dofs)[::-1]
    )


def test_column_indices_of_degree_of_freedom_outside_the_state(world_setup):
    world, *_ = world_setup

    with pytest.raises(DofNotInWorldStateError):
        world.state.column_indices(
            dofs=[DegreeOfFreedom(name=PrefixedName(name="new_dof"))]
        )


# %% World Replacement


@dataclass(eq=False, kw_only=True)
class ModelChangeRecordingCallback(ModelChangeCallback):
    notifications: list = field(default_factory=list, init=False)

    def on_model_change(self, publish_changes: bool = None, **kwargs):
        self.notifications.append(publish_changes)


@dataclass(eq=False, kw_only=True)
class StateChangeRecordingCallback(StateChangeCallback):
    notifications: list = field(default_factory=list, init=False)

    def on_state_change(self, publish_changes: bool = None, **kwargs):
        self.notifications.append(publish_changes)


def test_replace_with_replaces_entities_and_kinematic_structure():
    world = World.create_with_root_body(root_body_name="old_root")
    old_body = Body(name=PrefixedName(name="old_body"))
    with world.modify_world():
        world.add_body(body=old_body)
        world.add_connection(
            connection=FixedConnection(parent=world.root, child=old_body)
        )

    other_world = World.create_with_root_body(root_body_name="new_root")
    new_body = Body(name=PrefixedName(name="new_body"))
    with other_world.modify_world():
        other_world.add_body(body=new_body)
        other_world.add_connection(
            connection=FixedConnection(parent=other_world.root, child=new_body)
        )

    world._replace_with(other=other_world)

    assert world.root.name == PrefixedName(name="new_root")
    assert world.is_kinematic_structure_entity_in_world_by_name(name="new_body")
    assert not world.is_kinematic_structure_entity_in_world_by_name(name="old_body")
    assert (
        world.get_kinematic_structure_entity_by_name(name=PrefixedName(name="new_body"))
        is not None
    )
    with pytest.raises(WorldEntityNotFoundError):
        world.get_kinematic_structure_entity_by_name(name=PrefixedName(name="old_body"))
    assert len(world.kinematic_structure_entities) == 2


def test_replace_with_transfers_degrees_of_freedom_and_state():
    world = World.create_with_root_body(root_body_name="w1_root")
    other_world = World.create_with_root_body(root_body_name="w2_root")
    child_body = Body(name=PrefixedName(name="moving_child"))
    with other_world.modify_world():
        other_world.add_body(body=child_body)
        conn = ScrewAxisConnection.create_with_dofs(
            screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                axis=Vector3Dimensional.Z()
            ),
            world=other_world,
            parent=other_world.root,
            child=child_body,
        )
        other_world.add_connection(connection=conn)
    other_world.state[conn.dof.id].position = 0.75

    world._replace_with(other=other_world)

    assert len(world.degrees_of_freedom) == 1
    assert world.state[conn.dof.id].position == pytest.approx(0.75)


def test_replace_with_preserves_registered_callbacks_and_notifies():
    world = World.create_with_root_body(root_body_name="world_root")
    model_callback = ModelChangeRecordingCallback(_world=world)
    state_callback = StateChangeRecordingCallback(_world=world)

    other_world = World.create_with_root_body(root_body_name="replacement_root")
    other_body = Body(name=PrefixedName(name="replacement_body"))
    with other_world.modify_world():
        other_world.add_body(body=other_body)
        other_world.add_connection(
            connection=FixedConnection(parent=other_world.root, child=other_body)
        )

    model_callback.notifications.clear()
    state_callback.notifications.clear()

    world._replace_with(other=other_world)

    assert model_callback in world.get_world_model_manager().model_change_callbacks
    assert state_callback in world.state.state_change_callbacks
    assert model_callback.notifications == [False]


def test_replace_with_clears_other_world():
    world = World.create_with_root_body(root_body_name="w1")
    other_world = World.create_with_root_body(root_body_name="w2")
    other_body = Body(name=PrefixedName(name="b2"))
    with other_world.modify_world():
        other_world.add_body(body=other_body)
        other_world.add_connection(
            connection=FixedConnection(parent=other_world.root, child=other_body)
        )

    world._replace_with(other=other_world)

    assert other_world.root is None
    assert len(other_world.kinematic_structure_entities) == 0
    assert len(other_world.connections) == 0


# %% descendants of a kinematic structure entity


def create_chain_world(length: int) -> tuple[World, list[Body]]:
    """
    Builds a world whose bodies hang off each other in a single chain.

    :param length: The number of bodies in the chain.
    :return: The world and its bodies from the root down.
    """
    world = World()
    bodies = [Body(name=PrefixedName(name=f"link_{index}")) for index in range(length)]
    with world.modify_world():
        for body in bodies:
            world.add_kinematic_structure_entity(kinematic_structure_entity=body)
        for parent, child in zip(bodies, bodies[1:]):
            world.add_connection(connection=FixedConnection(parent=parent, child=child))
    return world, bodies


def test_descendants_are_each_listed_once():
    world, bodies = create_chain_world(length=6)

    descendants = world.compute_descendent_child_kinematic_structure_entities(
        kinematic_structure_entity=bodies[0]
    )

    assert descendants == bodies[1:]


def test_computing_descendants_leaves_the_children_unchanged():
    world, bodies = create_chain_world(length=4)

    world.compute_descendent_child_kinematic_structure_entities(
        kinematic_structure_entity=bodies[0]
    )

    assert world.compute_child_kinematic_structure_entities(
        kinematic_structure_entity=bodies[0]
    ) == [bodies[1]]
