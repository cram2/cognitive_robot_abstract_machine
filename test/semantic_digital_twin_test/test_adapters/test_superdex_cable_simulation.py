"""
Cables simulated by SuperDex among bodies that move kinematically.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

import numpy
import pytest

pytest.importorskip("superdex.physics")

from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
)
from semantic_digital_twin.adapters.superdex.cable_simulation import (
    BodyMotion,
    KinematicBodyPoses,
    SuperdexCableSimulation,
)
from semantic_digital_twin.adapters.superdex.exceptions import (
    BodyWithoutCollisionShapesError,
    CableNodeOutOfRangeError,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.semantic_annotations.deformable_cable import (
    DeformableCable,
    RodStiffness,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    Connection6DoF,
    FixedConnection,
)
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

# %% scene


@dataclass(kw_only=True)
class CableScene:
    """
    A table whose top is at height zero, two box fingers on free connections, and a
    straight cable.
    """

    world: World
    """
    The world holding the scene.
    """

    table: Body
    """
    The table.
    """

    finger_connections: list[Connection6DoF]
    """
    The free connections the two fingers hang on.
    """

    cable: DeformableCable
    """
    The cable.
    """

    def place_fingers(self, *, half_gap: float, height: float) -> None:
        """
        Stand the fingers on either side of the cable's hanging part, their facing sides
        ``half_gap`` from its axis.
        """
        finger_half_thickness = 0.004
        for connection, side in zip(self.finger_connections, (1.0, -1.0)):
            connection.origin = (
                HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    y=side * (half_gap + finger_half_thickness),
                    z=height,
                    reference_frame=connection.parent,
                )
            )

    def create_simulation(self) -> SuperdexCableSimulation:
        """
        :return: A new simulation of the cable touching the table and the fingers.
        """
        return SuperdexCableSimulation(
            world=self.world,
            colliding_bodies=[
                self.table,
                *(connection.child for connection in self.finger_connections),
            ],
            body_poses=KinematicBodyPoses(world=self.world),
        )


def build_cable_scene(
    *,
    cable_ends: list[tuple[float, float, float]],
    table_thickness: float = 0.06,
    stiffness: RodStiffness | None = None,
) -> CableScene:
    """
    :param cable_ends: The points the cable runs through, in metres.
    :param table_thickness: How thick the table is, in metres.
    :param stiffness: The stiffness of the cable; that of a solid rod if ``None``.
    :return: The scene with a straight cable between ``cable_ends``.
    """
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName(name="root"))
        world.add_body(body=root)
        table = Body(
            name=PrefixedName(name="table"),
            collision=ShapeCollection(
                shapes=[Box(scale=Scale(x=1, y=1, z=table_thickness))]
            ),
        )
        world.add_connection(
            connection=FixedConnection(
                parent=root,
                child=table,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    z=-table_thickness / 2
                ),
            )
        )
        finger_connections = []
        for name in ("left_finger", "right_finger"):
            finger = Body(
                name=PrefixedName(name=name),
                collision=ShapeCollection(
                    shapes=[Box(scale=Scale(x=0.02, y=0.008, z=0.03))]
                ),
            )
            connection = Connection6DoF.create_with_dofs(
                world=world, parent=root, child=finger
            )
            world.add_connection(connection=connection)
            finger_connections.append(connection)
        cable = DeformableCable.along_polyline(
            world=world,
            name=PrefixedName(name="cable"),
            polyline=[
                Point3Dimensional(*end, reference_frame=root) for end in cable_ends
            ],
            number_of_segments=25,
            radius=0.0025,
            stiffness=stiffness,
        )
    return CableScene(
        world=world, table=table, finger_connections=finger_connections, cable=cable
    )


@pytest.fixture
def cable_world() -> CableScene:
    """
    The scene with the cable hanging from 0.3 m down to 0.05 m above the table.
    """
    return build_cable_scene(cable_ends=[(0, 0, 0.3), (0, 0, 0.05)])


@pytest.fixture
def lying_cable_world() -> CableScene:
    """
    The scene with the cable lying level, 0.05 m above the table.
    """
    return build_cable_scene(cable_ends=[(0, 0, 0.05), (0.25, 0, 0.05)])


def step_for(*, simulation: SuperdexCableSimulation, duration: timedelta) -> None:
    """
    Step the simulation for ``duration``, 20 ms at a time.
    """
    for _ in range(round(duration / timedelta(milliseconds=20))):
        simulation.step(duration=timedelta(milliseconds=20))


# %% building


def test_a_cable_starts_on_the_nodes_it_was_laid_along(cable_world):
    """
    Building the simulation carries the rod onto the nodes the cable was laid along.
    """
    laid_along = cable_world.cable.centreline.corners.copy()
    cable_world.place_fingers(half_gap=0.02, height=0.15)

    simulation = cable_world.create_simulation()

    numpy.testing.assert_allclose(
        simulation.cables[0].node_positions, laid_along, atol=1e-6
    )


def test_a_body_without_collision_shapes_cannot_collide_with_a_cable(cable_world):
    """
    A body without collision shapes cannot be one the cable touches.
    """
    world = cable_world.world

    with pytest.raises(BodyWithoutCollisionShapesError):
        SuperdexCableSimulation(
            world=world,
            colliding_bodies=[world.root],
            body_poses=KinematicBodyPoses(world=world),
        )


def test_a_step_moves_the_node_bodies_onto_the_simulated_nodes(cable_world):
    """
    After a step, the world's state puts the cable's node bodies where the rod's nodes
    are.
    """
    cable_world.place_fingers(half_gap=0.02, height=0.15)
    simulation = cable_world.create_simulation()

    step_for(simulation=simulation, duration=timedelta(seconds=0.2))

    numpy.testing.assert_allclose(
        cable_world.cable.centreline.corners,
        simulation.cables[0].node_positions,
        atol=1e-9,
    )


def test_a_stiffer_cable_droops_less(lying_cable_world):
    """
    A cable held level at one end droops less the stiffer it is to bend.
    """
    default = lying_cable_world.cable.stiffness
    tip_heights = []
    for bending in (default.bending, 100.0 * default.bending):
        scene = build_cable_scene(
            cable_ends=[(0, 0, 0.2), (0.25, 0, 0.2)],
            stiffness=RodStiffness(
                axial=default.axial, bending=bending, torsional=default.torsional
            ),
        )
        scene.place_fingers(half_gap=0.02, height=0.5)
        simulation = scene.create_simulation()
        for node_index in (0, 1):
            simulation.pin(
                cable=scene.cable, node_index=node_index, body=scene.world.root
            )
        step_for(simulation=simulation, duration=timedelta(seconds=1))
        tip_heights.append(scene.cable.centreline.corners[-1][2])

    assert tip_heights[1] > tip_heights[0] + 0.01


# %% contact


def test_a_dropped_cable_comes_to_rest_on_the_table_on_its_surface(
    lying_cable_world,
):
    """
    A cable dropped onto the table comes to rest with its axis one radius above it.
    """
    cable = lying_cable_world.cable
    lying_cable_world.place_fingers(half_gap=0.02, height=0.15)
    simulation = lying_cable_world.create_simulation()

    step_for(simulation=simulation, duration=timedelta(seconds=2))

    assert cable.centreline.corners[:, 2].min() == pytest.approx(cable.radius, abs=1e-3)


def test_fingers_squeezing_a_cable_lift_it_by_friction(cable_world):
    """
    Two fingers squeezing a hanging cable and rising carry it up between them, held by
    friction alone once its top is released.
    """
    cable = cable_world.cable
    height = 0.15
    cable_world.place_fingers(half_gap=0.02, height=height)
    simulation = cable_world.create_simulation()
    pin = simulation.pin(cable=cable, node_index=0, body=cable_world.world.root)
    step_for(simulation=simulation, duration=timedelta(seconds=0.4))
    squeezed_half_gap = cable.radius - 0.0007
    for fraction in numpy.linspace(0.0, 1.0, 25):
        cable_world.place_fingers(
            half_gap=0.02 + fraction * (squeezed_half_gap - 0.02), height=height
        )
        simulation.step(duration=timedelta(milliseconds=20))
    simulation.release(pin=pin)
    lift = 0.1
    for fraction in numpy.linspace(0.0, 1.0, 50):
        cable_world.place_fingers(
            half_gap=squeezed_half_gap, height=height + fraction * lift
        )
        simulation.step(duration=timedelta(milliseconds=20))

    between_the_fingers = numpy.array([0.0, 0.0, height + lift])
    nodes = cable.centreline.corners
    assert numpy.linalg.norm(nodes - between_the_fingers, axis=1).min() < 0.015


# %% pins


def test_a_pinned_node_stays_where_it_was_pinned(cable_world):
    """
    A node pinned to a body that stays still stays where it was pinned.
    """
    cable = cable_world.cable
    cable_world.place_fingers(half_gap=0.02, height=0.15)
    simulation = cable_world.create_simulation()
    pinned_at = cable.centreline.corners[0].copy()
    simulation.pin(cable=cable, node_index=0, body=cable_world.world.root)

    step_for(simulation=simulation, duration=timedelta(seconds=0.5))

    numpy.testing.assert_allclose(cable.centreline.corners[0], pinned_at, atol=5e-3)


def test_a_released_node_falls(lying_cable_world):
    """
    A node pinned and released again falls onto the table with the rest of the cable.
    """
    cable = lying_cable_world.cable
    lying_cable_world.place_fingers(half_gap=0.02, height=0.15)
    simulation = lying_cable_world.create_simulation()
    simulation.release(
        pin=simulation.pin(cable=cable, node_index=0, body=lying_cable_world.world.root)
    )

    step_for(simulation=simulation, duration=timedelta(seconds=0.5))

    assert cable.centreline.corners[0][2] == pytest.approx(cable.radius, abs=1e-3)


def test_a_node_a_cable_does_not_have_cannot_be_pinned(cable_world):
    """
    Pinning the node after a cable's last one is an error.
    """
    cable = cable_world.cable
    cable_world.place_fingers(half_gap=0.02, height=0.15)
    simulation = cable_world.create_simulation()

    with pytest.raises(CableNodeOutOfRangeError):
        simulation.pin(
            cable=cable, node_index=len(cable.node_bodies), body=cable_world.world.root
        )


# %% body motion


def test_a_body_halfway_through_a_motion_is_halfway_there_and_halfway_turned():
    """
    Halfway through a step a moving body has covered half its translation and half its
    rotation.
    """
    start = numpy.eye(4)
    end = numpy.eye(4)
    end[:3, 3] = [0.2, 0.0, 0.4]
    end[:3, :3] = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]

    halfway = BodyMotion(start=start, end=end).pose_at(fraction=0.5)

    angle = numpy.pi / 4
    numpy.testing.assert_allclose(halfway[:3, 3], [0.1, 0.0, 0.2])
    numpy.testing.assert_allclose(
        halfway[:3, :3],
        [
            [numpy.cos(angle), -numpy.sin(angle), 0.0],
            [numpy.sin(angle), numpy.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ],
        atol=1e-12,
    )
