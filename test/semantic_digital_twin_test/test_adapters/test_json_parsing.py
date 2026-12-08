"""
Tests of the JSON serialization of world entities, their references and shapes.
"""

from __future__ import annotations

import json
from copy import deepcopy

import numpy as np
import pytest
import trimesh.boolean

from krrood.adapters.exceptions import UntrackedObjectError
from krrood.adapters.json_serializer import from_json, to_json
from krrood.symbolic_math.symbolic_math import FloatVariable
from krrood_spatial_math.exceptions import MissingCartesianFrame3DimensionalResolver
from semantic_digital_twin.adapters.mesh import STLParser
from semantic_digital_twin.adapters.world_entity_kwargs_tracker import (
    WorldEntityWithIDKwargsTracker,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.exceptions import (
    WorldEntityWithIDNotInKwargs,
    MissingWorldError,
)
from krrood_spatial_math.spatial_types import (
    Point3Dimensional,
    Vector3Dimensional,
    Quaternion,
    RotationMatrix,
)
from semantic_digital_twin.world_description.derivatives import Derivatives
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Pose3Dimensional,
)
from krrood_spatial_math.spatial_types_2_dimensional import (
    Point2Dimensional,
    Pose2Dimensional,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    FixedConnection,
    ScrewAxisConnection,
)
from semantic_digital_twin.datastructures.joint_state import JointState
from semantic_digital_twin.world_description.degree_of_freedom import (
    DegreeOfFreedom,
    DegreeOfFreedomLimits,
)
from semantic_digital_twin.world_description.geometry import Box
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import (
    Body,
    ReferencedWorldEntity,
    WorldEntityReferenceWriter,
)


def test_body_json_serialization():
    world = World()
    body = Body(name=PrefixedName(name="body"))
    collision = [
        Box(
            origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=0, y=1, z=0, roll=0, pitch=0, yaw=1, reference_frame=body
            )
        )
    ]
    body.collision = ShapeCollection(shapes=collision, reference_frame=body)

    with world.modify_world():
        world.add_kinematic_structure_entity(kinematic_structure_entity=body)

    other_world = deepcopy(world)

    json_data = body.to_json()
    tracker = WorldEntityWithIDKwargsTracker.from_world(world=other_world)
    body2 = Body.from_json(data=json_data, **tracker.create_kwargs())

    assert body2.index is not None
    assert body2 is other_world.get_world_entity_with_id_by_id(entity_id=body2.id)

    for c1 in body.collision:
        for c2 in body2.collision:
            assert c1 == c2

    assert (
        body.collision.shapes[0].origin.reference_frame
        == body2.collision.shapes[0].origin.reference_frame
    )

    assert (
        body.collision.shapes[0].origin.child_frame
        == body2.collision.shapes[0].origin.child_frame
    )

    assert id(body.collision.shapes[0].origin.reference_frame) != id(
        body2.collision.shapes[0].origin.reference_frame
    )

    assert body == body2


def test_dof_hardware_interface_serialization():
    dof = DegreeOfFreedom(has_hardware_interface=True)
    rebuilt_dof = from_json(to_json(dof))

    assert dof.has_hardware_interface == rebuilt_dof.has_hardware_interface
    assert dof == rebuilt_dof


def test_transformation_matrix_json_serialization():
    body = Body(name=PrefixedName(name="body"))
    body2 = Body(name=PrefixedName(name="body2"))
    transform = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=1, y=2, z=3, roll=1, pitch=2, yaw=3, reference_frame=body, child_frame=body2
    )
    json_data = transform.to_json()
    kwargs = {}
    tracker = WorldEntityWithIDKwargsTracker.from_kwargs(from_json_kwargs=kwargs)
    tracker.add(key=body.id, tracked_object=body)
    tracker.add(key=body2.id, tracked_object=body2)
    transform_copy = HomogeneousTransformationMatrix3Dimensional.from_json(
        data=json_data, **kwargs
    )
    assert transform.reference_frame == transform_copy.reference_frame
    assert id(transform.reference_frame) == id(transform_copy.reference_frame)
    assert np.allclose(transform.to_np(), transform_copy.to_np())


def test_point_3_dimensional_json_serialization():
    body = Body(name=PrefixedName(name="body"))
    point = Point3Dimensional(1, 2, 3, reference_frame=body)
    json_data = point.to_json()
    kwargs = {}
    tracker = WorldEntityWithIDKwargsTracker.from_kwargs(from_json_kwargs=kwargs)
    tracker.add(key=body.id, tracked_object=body)
    point_copy = Point3Dimensional.from_json(data=json_data, **kwargs)
    assert point.reference_frame == point_copy.reference_frame
    assert id(point.reference_frame) == id(point_copy.reference_frame)
    assert np.allclose(point.to_np(), point_copy.to_np())


def test_KinematicStructureEntityNotInKwargs():
    body = Body(name=PrefixedName(name="body"))
    point = Point3Dimensional(1, 2, 3, reference_frame=body)
    json_data = point.to_json()
    kwargs = {}
    with pytest.raises(MissingCartesianFrame3DimensionalResolver):
        Point3Dimensional.from_json(data=json_data, **kwargs)


def test_KinematicStructureEntityNotInKwargs2():
    body = Body(name=PrefixedName(name="body"))
    point = Point3Dimensional(1, 2, 3, reference_frame=body)
    json_data = point.to_json()
    tracker = WorldEntityWithIDKwargsTracker.from_world(world=World())
    with pytest.raises(WorldEntityWithIDNotInKwargs) as raised:
        Point3Dimensional.from_json(data=json_data, **tracker.create_kwargs())

    assert raised.value.key == body.id
    assert raised.value.world_entity_name == body.name


def test_an_entity_a_reference_cannot_be_resolved_to_is_named():
    """
    A reference says which entity it means, so that a world missing that entity reports
    more than an id nobody can look up.
    """
    parent = Body(name=PrefixedName(name="cable_post"))
    child = Body(name=PrefixedName(name="cable_hanger"))
    connection = FixedConnection(parent=parent, child=child)
    json_data = connection.to_json()

    tracker = WorldEntityWithIDKwargsTracker.from_world(world=World())
    tracker.add(key=child.id, tracked_object=child)
    with pytest.raises(WorldEntityWithIDNotInKwargs) as raised:
        FixedConnection.from_json(data=json_data, **tracker.create_kwargs())

    assert raised.value.key == parent.id
    assert raised.value.world_entity_name == parent.name


def test_a_reference_resolves_to_the_entity_it_names():
    """
    The name a reference carries is context for a reader; the entity itself is still
    found through the id it was written with.
    """
    parent = Body(name=PrefixedName(name="cable_post"))
    child = Body(name=PrefixedName(name="cable_hanger"))
    connection = FixedConnection(parent=parent, child=child)
    json_data = connection.to_json()

    tracker = WorldEntityWithIDKwargsTracker.from_world(world=World())
    tracker.add(key=parent.id, tracked_object=parent)
    tracker.add(key=child.id, tracked_object=child)
    parsed_connection = FixedConnection.from_json(
        data=json_data, **tracker.create_kwargs()
    )

    assert parsed_connection.parent is parent
    assert parsed_connection.child is child


def test_an_entity_written_as_a_reference_carries_only_its_id_and_name():
    body = Body(name=PrefixedName(name="cable_post"))

    json_data = to_json(body, **WorldEntityReferenceWriter().create_kwargs())

    assert json_data == to_json(ReferencedWorldEntity(id=body.id, name=body.name))


def test_an_entity_written_as_a_reference_is_read_as_the_entity_of_the_world():
    world = World()
    body = Body(name=PrefixedName(name="cable_post"))
    with world.modify_world():
        world.add_kinematic_structure_entity(kinematic_structure_entity=body)
    json_data = json.loads(
        json.dumps(to_json(body, **WorldEntityReferenceWriter().create_kwargs()))
    )

    tracker = WorldEntityWithIDKwargsTracker.from_world(world=world)

    assert from_json(json_data, **tracker.create_kwargs()) is body


def test_a_reference_to_an_entity_cannot_be_read_without_a_world():
    body = Body(name=PrefixedName(name="cable_post"))
    json_data = to_json(body, **WorldEntityReferenceWriter().create_kwargs())

    with pytest.raises(MissingWorldError):
        from_json(json_data)


def test_a_reference_to_an_entity_the_world_lacks_names_the_entity():
    body = Body(name=PrefixedName(name="cable_post"))
    json_data = to_json(body, **WorldEntityReferenceWriter().create_kwargs())

    tracker = WorldEntityWithIDKwargsTracker.from_world(world=World())
    with pytest.raises(WorldEntityWithIDNotInKwargs) as raised:
        from_json(json_data, **tracker.create_kwargs())

    assert raised.value.key == body.id
    assert raised.value.world_entity_name == body.name


def test_a_connection_written_as_a_reference_carries_only_its_id_and_name():
    world = World()
    parent = Body(name=PrefixedName(name="cable_post"))
    child = Body(name=PrefixedName(name="cable"))
    with world.modify_world():
        world.add_connection(
            connection=(connection := FixedConnection(parent=parent, child=child))
        )

    json_data = to_json(connection, **WorldEntityReferenceWriter().create_kwargs())

    assert json_data == WorldEntityReferenceWriter().write_reference(obj=connection)


def test_a_connection_written_as_a_reference_is_read_as_the_connection_of_the_world():
    world = World()
    parent = Body(name=PrefixedName(name="cable_post"))
    child = Body(name=PrefixedName(name="cable"))
    with world.modify_world():
        world.add_connection(
            connection=(connection := FixedConnection(parent=parent, child=child))
        )
    json_data = json.loads(
        json.dumps(to_json(connection, **WorldEntityReferenceWriter().create_kwargs()))
    )

    tracker = WorldEntityWithIDKwargsTracker.from_world(world=world)

    assert from_json(json_data, **tracker.create_kwargs()) is connection


def test_world_entity_missing_from_the_world_is_an_untracked_object():
    body = Body(name=PrefixedName(name="body"))
    point = Point3Dimensional(1, 2, 3, reference_frame=body)
    json_data = point.to_json()
    tracker = WorldEntityWithIDKwargsTracker.from_world(world=World())
    with pytest.raises(UntrackedObjectError):
        Point3Dimensional.from_json(data=json_data, **tracker.create_kwargs())


def test_vector3_json_serialization():
    body = Body(name=PrefixedName(name="body"))
    vector = Vector3Dimensional(1, 2, 3, reference_frame=body)
    json_data = vector.to_json()
    kwargs = {}
    tracker = WorldEntityWithIDKwargsTracker.from_kwargs(from_json_kwargs=kwargs)
    tracker.add(key=body.id, tracked_object=body)
    vector_copy = Vector3Dimensional.from_json(data=json_data, **kwargs)
    assert vector.reference_frame == vector_copy.reference_frame
    assert id(vector.reference_frame) == id(vector_copy.reference_frame)
    assert np.allclose(vector.to_np(), vector_copy.to_np())


def test_quaternion_json_serialization():
    body = Body(name=PrefixedName(name="body"))
    quaternion = Quaternion(1, 0, 0, 0, reference_frame=body)
    json_data = quaternion.to_json()
    kwargs = {}
    tracker = WorldEntityWithIDKwargsTracker.from_kwargs(from_json_kwargs=kwargs)
    tracker.add(key=body.id, tracked_object=body)
    quaternion_copy = Quaternion.from_json(data=json_data, **kwargs)
    assert quaternion.reference_frame == quaternion_copy.reference_frame
    assert id(quaternion.reference_frame) == id(quaternion_copy.reference_frame)
    assert np.allclose(quaternion.to_np(), quaternion_copy.to_np())


def test_rotation_matrix_json_serialization():
    body = Body(name=PrefixedName(name="body"))
    rotation = RotationMatrix.from_rpy(roll=1, pitch=2, yaw=3, reference_frame=body)
    json_data = rotation.to_json()
    kwargs = {}
    tracker = WorldEntityWithIDKwargsTracker.from_kwargs(from_json_kwargs=kwargs)
    tracker.add(key=body.id, tracked_object=body)
    rotation_copy = RotationMatrix.from_json(data=json_data, **kwargs)
    assert rotation.reference_frame == rotation_copy.reference_frame
    assert id(rotation.reference_frame) == id(rotation_copy.reference_frame)
    assert np.allclose(rotation.to_np(), rotation_copy.to_np())


def test_pose_json_serialization():
    body = Body(name=PrefixedName(name="body"))
    pose = Pose3Dimensional.from_xyz_rpy(
        x=4, y=5, z=7, roll=1, pitch=2, yaw=3, reference_frame=body
    )
    json_data = pose.to_json()
    kwargs = {}
    tracker = WorldEntityWithIDKwargsTracker.from_kwargs(from_json_kwargs=kwargs)
    tracker.add(key=body.id, tracked_object=body)
    pose_copy = Pose3Dimensional.from_json(data=json_data, **kwargs)
    assert pose.reference_frame == pose_copy.reference_frame
    assert id(pose.reference_frame) == id(pose_copy.reference_frame)
    assert np.allclose(pose, pose_copy)


def test_connection_json_serialization_with_world():
    world = World()
    body = Body(name=PrefixedName(name="body"))
    body2 = Body(name=PrefixedName(name="body2"))
    with world.modify_world():
        world.add_kinematic_structure_entity(kinematic_structure_entity=body)
        world.add_kinematic_structure_entity(kinematic_structure_entity=body2)
        c = FixedConnection(
            parent=body,
            child=body2,
            parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=1, roll=2, reference_frame=body, child_frame=body2
            ),
        )
        world.add_connection(connection=c)
    json_data = c.to_json()
    tracker = WorldEntityWithIDKwargsTracker.from_world(world=world)
    c2 = FixedConnection.from_json(data=json_data, **tracker.create_kwargs())
    assert c == c2
    assert c._world != c2._world
    assert c.parent.name == c2.parent.name
    assert c.child.name == c2.child.name
    assert np.allclose(
        c.parent_T_connection_expression.to_np(),
        c2.parent_T_connection_expression.to_np(),
    )
    assert (
        c.parent_T_connection_expression.reference_frame
        == c2.parent_T_connection_expression.reference_frame
    )
    assert (
        c.parent_T_connection_expression.child_frame
        == c2.parent_T_connection_expression.child_frame
    )


def test_screw_connection_json_serialization_with_world():
    world = World()
    body = Body(name=PrefixedName(name="body"))
    body2 = Body(name=PrefixedName(name="body2"))
    screw_pitch = 0.005
    with world.modify_world():
        world.add_kinematic_structure_entity(kinematic_structure_entity=body)
        world.add_kinematic_structure_entity(kinematic_structure_entity=body2)
        connection = ScrewAxisConnection.create_with_dofs(
            world=world,
            parent=body,
            child=body2,
            screw_axis=ScrewAxisConnection.create_helical_screw_axis(
                axis=Vector3Dimensional.Z(), pitch=screw_pitch
            ),
            multiplier=2.0,
            offset=0.1,
            parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=1, reference_frame=body, child_frame=body2
            ),
        )
        world.add_connection(connection=connection)
    json_data = connection.to_json()
    tracker = WorldEntityWithIDKwargsTracker.from_world(world=world)
    restored_connection = ScrewAxisConnection.from_json(
        data=json_data, **tracker.create_kwargs()
    )
    assert connection == restored_connection
    assert np.allclose(
        restored_connection.screw_axis.translation_per_unit_position,
        restored_connection.screw_axis.rotation_per_unit_position
        * (screw_pitch / (2 * np.pi)),
    )
    assert restored_connection.multiplier == connection.multiplier
    assert restored_connection.offset == connection.offset
    assert np.allclose(restored_connection.screw_axis, connection.screw_axis)
    assert restored_connection.raw_dof.id == connection.raw_dof.id


def test_json_serialization_with_mesh():
    """
    A body with a mesh keeps its geometry through a JSON round-trip.
    """
    body: Body = (
        STLParser(file_path="package://iai_objects/objects/milk.stl")
        .create_world()
        .root
    )

    json_data = to_json(body)
    body2 = from_json(json_data)

    for c1 in body.collision:
        for c2 in body2.collision:
            difference = trimesh.boolean.difference([c1.mesh, c2.mesh])
            # The mesh is re-exported as OBJ during serialization, and OBJ stores
            # coordinates as decimal text, so the round-trip loses a few nanometres
            # of precision. The boolean difference is therefore a vanishingly thin
            # shell rather than exactly empty; treat a negligible residual volume as
            # geometrically identical.
            assert difference.is_empty or difference.volume < c1.mesh.volume * 1e-3


# %% connection references survive same-name ambiguity


def _world_with_two_equally_named_connections() -> tuple[
    World, ScrewAxisConnection, ScrewAxisConnection
]:
    """
    A world holding two revolute connections that share one name.

    Merging two instances of the same robot description produces exactly this, since
    every entity is named after the description it was parsed from.
    """
    world = World.create_with_root_body(root_body_name="root")
    connections = []
    for index in range(2):
        with world.modify_world():
            child = Body(name=PrefixedName(name="link", prefix=f"branch_{index}"))
            connection = ScrewAxisConnection.create_with_dofs(
                screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                    axis=Vector3Dimensional.Z()
                ),
                world=world,
                parent=world.root,
                child=child,
                name=PrefixedName(name="shared_joint"),
            )
            world.add_connection(connection=connection)
        connections.append(connection)
    return world, connections[0], connections[1]


def test_joint_state_resolves_the_connection_it_was_built_from():
    world, first_connection, second_connection = (
        _world_with_two_equally_named_connections()
    )
    joint_state = JointState.from_mapping(
        mapping={second_connection: 0.5}, name=PrefixedName(name="state")
    )

    tracker = WorldEntityWithIDKwargsTracker.from_world(world=world)
    reconstructed = JointState.from_json(
        data=joint_state.to_json(), **tracker.create_kwargs()
    )

    assert reconstructed.connections == [second_connection]
    assert reconstructed.connections[0] is not first_connection


# %% json round trips of everything that writes its own json


@pytest.mark.parametrize(
    "spatial_type",
    [
        Point3Dimensional(1.0, 2.0, 3.0),
        Point2Dimensional(1.0, 2.0),
        Vector3Dimensional(1.0, 2.0, 3.0),
        Quaternion(0.0, 0.0, 0.0, 1.0),
        RotationMatrix.from_rpy(roll=0.1, pitch=0.2, yaw=0.3),
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1.0, y=2.0, z=3.0, roll=0.1, pitch=0.2, yaw=0.3
        ),
        Pose3Dimensional.from_xyz_quaternion(
            pos_x=1.0,
            pos_y=2.0,
            pos_z=3.0,
            quat_x=0.0,
            quat_y=0.0,
            quat_z=0.0,
            quat_w=1.0,
        ),
        Pose2Dimensional.from_xy_yaw(x=1.0, y=2.0, yaw=0.3),
    ],
)
def test_a_spatial_type_survives_a_json_round_trip(spatial_type):
    """
    Each spatial type writes the numbers it carries itself and reads them back itself,
    so the two halves can drift apart with nothing else noticing.
    """
    payload = spatial_type.to_json()

    restored = from_json(payload)

    # The keys say that both halves talk about the same parts; the numbers say that the
    # parts arrived. They are compared with a tolerance because a rotation travels as a
    # quaternion and comes back through a conversion.
    assert sorted(restored.to_json()) == sorted(payload)
    np.testing.assert_allclose(restored.to_np(), spatial_type.to_np(), atol=1e-12)


def test_a_spatial_type_carries_the_frame_it_is_expressed_in():
    """
    A spatial type means nothing without the frame it is expressed in, so the frame
    travels with it and is resolved back to the entity of the reading world.
    """
    body = Body(name=PrefixedName(name="reference"))
    point = Point3Dimensional(1.0, 2.0, 3.0, reference_frame=body)
    payload = point.to_json()

    tracker = WorldEntityWithIDKwargsTracker.from_world(world=World())
    tracker.add(key=body.id, tracked_object=body)
    restored = from_json(payload, **tracker.create_kwargs())

    assert restored.reference_frame is body


def test_a_degree_of_freedom_survives_a_json_round_trip():
    """
    A degree of freedom carries its limits into json, which is the part of it a world
    cannot recompute.
    """
    limits = DegreeOfFreedomLimits.from_position_range_and_speed(
        lower_position=-1.5, upper_position=1.5
    )
    degree_of_freedom = DegreeOfFreedom(name=PrefixedName(name="joint"), limits=limits)
    payload = degree_of_freedom.to_json()

    tracker = WorldEntityWithIDKwargsTracker.from_world(world=World())
    restored = from_json(payload, **tracker.create_kwargs())

    assert restored.id == degree_of_freedom.id
    assert restored.name == degree_of_freedom.name
    assert restored.limits.lower.position == limits.lower.position
    assert restored.limits.upper.position == limits.upper.position
    assert restored.to_json() == payload


# %% expressions over variables


def symbolic_point_3_dimensional(
    variable: FloatVariable, frame: Body
) -> Point3Dimensional:
    return Point3Dimensional(variable, 2.0, 3.0, reference_frame=frame)


def symbolic_point_2_dimensional(
    variable: FloatVariable, frame: Body
) -> Point2Dimensional:
    return Point2Dimensional(variable, 2.0, reference_frame=frame)


def symbolic_vector3(variable: FloatVariable, frame: Body) -> Vector3Dimensional:
    return Vector3Dimensional(variable, 2.0, 3.0, reference_frame=frame)


def symbolic_quaternion(variable: FloatVariable, frame: Body) -> Quaternion:
    return Quaternion.from_rpy(roll=variable, pitch=0.2, yaw=0.3, reference_frame=frame)


def symbolic_rotation_matrix(variable: FloatVariable, frame: Body) -> RotationMatrix:
    return RotationMatrix.from_rpy(
        roll=variable, pitch=0.2, yaw=0.3, reference_frame=frame
    )


def symbolic_transformation_matrix(
    variable: FloatVariable, frame: Body
) -> HomogeneousTransformationMatrix3Dimensional:
    return HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=variable,
        y=2.0,
        z=3.0,
        roll=0.1,
        pitch=variable,
        yaw=0.3,
        reference_frame=frame,
    )


def symbolic_pose(variable: FloatVariable, frame: Body) -> Pose3Dimensional:
    return Pose3Dimensional.from_xyz_rpy(
        x=variable,
        y=2.0,
        z=3.0,
        roll=0.1,
        pitch=variable,
        yaw=0.3,
        reference_frame=frame,
    )


def symbolic_pose2d(variable: FloatVariable, frame: Body) -> Pose2Dimensional:
    return Pose2Dimensional.from_xy_yaw(
        x=variable, y=2.0, yaw=variable, reference_frame=frame
    )


@pytest.mark.parametrize(
    "build_spatial_type",
    [
        symbolic_point_3_dimensional,
        symbolic_point_2_dimensional,
        symbolic_vector3,
        symbolic_quaternion,
        symbolic_rotation_matrix,
        symbolic_transformation_matrix,
        symbolic_pose,
        symbolic_pose2d,
    ],
)
def test_a_spatial_type_over_a_variable_survives_a_json_round_trip(
    build_spatial_type,
):
    frame = Body(name=PrefixedName(name="reference"))
    variable = FloatVariable(name="muh")
    spatial_type = build_spatial_type(variable, frame)
    tracker = WorldEntityWithIDKwargsTracker()
    tracker.add(key=frame.id, tracked_object=frame)

    restored = from_json(to_json(spatial_type), **tracker.create_kwargs())

    assert type(restored) is type(spatial_type)
    assert restored.reference_frame is frame
    (restored_variable,) = restored.free_variables()
    assert restored_variable is variable
    np.testing.assert_allclose(
        restored.substitute(old_variables=[variable], new_variables=[0.4]).to_np(),
        spatial_type.substitute(old_variables=[variable], new_variables=[0.4]).to_np(),
    )


def test_a_transformation_over_a_variable_keeps_its_child_frame():
    reference_frame = Body(name=PrefixedName(name="reference"))
    child_frame = Body(name=PrefixedName(name="child"))
    # the transformation does not keep its variable alive, so the test has to
    variable = FloatVariable(name="muh")
    transformation = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=variable,
        reference_frame=reference_frame,
        child_frame=child_frame,
    )
    tracker = WorldEntityWithIDKwargsTracker()
    tracker.add(key=reference_frame.id, tracked_object=reference_frame)
    tracker.add(key=child_frame.id, tracked_object=child_frame)

    restored = from_json(to_json(transformation), **tracker.create_kwargs())

    assert restored.child_frame is child_frame


@pytest.mark.parametrize("derivative", list(Derivatives))
def test_a_degree_of_freedom_variable_is_read_as_the_variable_of_the_reading_world(
    cylinder_bot_world, derivative
):
    degree_of_freedom = cylinder_bot_world.active_degrees_of_freedom[0]
    payload = to_json(degree_of_freedom.variables[derivative])
    world_copy = deepcopy(cylinder_bot_world)
    degree_of_freedom_copy = world_copy.get_degree_of_freedom_by_id(
        entity_id=degree_of_freedom.id
    )
    tracker = WorldEntityWithIDKwargsTracker.from_world(world=world_copy)

    restored = from_json(payload, **tracker.create_kwargs())

    assert restored is degree_of_freedom_copy.variables[derivative]


def test_a_forward_kinematics_expression_is_read_over_the_reading_world(
    cylinder_bot_world,
):
    root = cylinder_bot_world.root
    tip = cylinder_bot_world.get_body_by_name(name="bot")
    for position, degree_of_freedom in enumerate(
        cylinder_bot_world.active_degrees_of_freedom, start=1
    ):
        cylinder_bot_world.state[degree_of_freedom.id].position = position / 10
    cylinder_bot_world.notify_state_change()
    payload = to_json(
        cylinder_bot_world.compose_forward_kinematics_expression(root=root, tip=tip)
    )
    world_copy = deepcopy(cylinder_bot_world)
    tracker = WorldEntityWithIDKwargsTracker.from_world(world=world_copy)

    restored = from_json(payload, **tracker.create_kwargs())

    assert {id(variable) for variable in restored.free_variables()} <= {
        id(degree_of_freedom.variables[derivative])
        for degree_of_freedom in world_copy.degrees_of_freedom
        for derivative in Derivatives
    }
    np.testing.assert_allclose(
        restored.evaluate(),
        world_copy.compute_forward_kinematics_np(
            root=world_copy.root, tip=world_copy.get_body_by_name(name="bot")
        ),
    )
