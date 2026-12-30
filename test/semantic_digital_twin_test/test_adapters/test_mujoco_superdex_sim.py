"""
A MuJoCo simulation of a world's rigid bodies with its cables simulated by SuperDex.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

import numpy
import pytest

pytest.importorskip("superdex.physics")

from typing_extensions import Any

from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
)
from semantic_digital_twin.adapters.superdex.mujoco_cable_simulation import (
    MujocoBodyPoses,
    MujocoSuperdexSim,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.semantic_annotations.deformable_cable import DeformableCable
from semantic_digital_twin.world import World
from semantic_digital_twin.callbacks.callback import StateChangeCallback
from semantic_digital_twin.world_description.connections import (
    Connection6DoF,
    FixedConnection,
)
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

# %% scene


@pytest.fixture
def table_and_cable_simulation():
    """
    A running simulation of a table, turned about its vertical axis, with its top at
    0.4 m, a cable lying level 0.05 m above it and a box falling freely beside it.
    """
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName(name="world"))
        world.add_body(body=root)
        table = Body(
            name=PrefixedName(name="table"),
            collision=ShapeCollection(shapes=[Box(scale=Scale(x=0.6, y=0.4, z=0.4))]),
        )
        world.add_connection(
            connection=FixedConnection(
                parent=root,
                child=table,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=0.1, z=0.2, yaw=0.3
                ),
            )
        )
        DeformableCable.along_polyline(
            world=world,
            name=PrefixedName(name="cable"),
            polyline=[
                Point3Dimensional(-0.1, 0, 0.45, reference_frame=root),
                Point3Dimensional(0.2, 0, 0.45, reference_frame=root),
            ],
            number_of_segments=15,
            radius=0.0025,
        )
        falling_box = Body(
            name=PrefixedName(name="falling_box"),
            collision=ShapeCollection(
                shapes=[Box(scale=Scale(x=0.05, y=0.05, z=0.05))]
            ),
        )
        world.add_body(body=falling_box)
        world.add_connection(
            connection=Connection6DoF.create_with_dofs(
                world=world, parent=root, child=falling_box
            )
        )
        world.state[falling_box.parent_connection.x.id].position = -0.5
        world.state[falling_box.parent_connection.z.id].position = 1.0
    simulation = MujocoSuperdexSim(world=world, colliding_bodies=[table], headless=True)
    simulation.start_stepped_simulation()
    yield world, table, simulation
    simulation.stop_simulation()


# %% tests


def test_mujoco_puts_a_fixed_body_where_the_world_has_it(table_and_cable_simulation):
    """
    The cables see a body where MuJoCo simulates it, which for a fixed body is where the
    world has it.
    """
    world, table, simulation = table_and_cable_simulation

    numpy.testing.assert_allclose(
        MujocoBodyPoses(simulator=simulation.simulator).world_T_body(body=table),
        world.compute_forward_kinematics_np(root=world.root, tip=table),
        atol=1e-6,
    )


def test_stepping_the_simulation_drops_the_cable_onto_the_table(
    table_and_cable_simulation,
):
    """
    Stepping MuJoCo steps the cable along, which falls onto the table's turned top.
    """
    world, table, simulation = table_and_cable_simulation
    [cable] = world.get_semantic_annotations_by_type(
        semantic_annotation_type=DeformableCable
    )

    for _ in range(50):
        simulation.step_simulation(duration=timedelta(milliseconds=20))

    table_top = (
        table.collision.bounding_box_collection_in_frame(reference_frame=world.root)
        .bounding_box()
        .max_z
    )
    assert cable.centreline.corners[:, 2].min() == pytest.approx(
        table_top + cable.radius, abs=1e-3
    )


def test_mujoco_shows_the_cable_where_the_world_has_it(table_and_cable_simulation):
    """
    After the cable fell onto the table, MuJoCo has every node body of the cable where
    the world's state puts it.
    """
    world, table, simulation = table_and_cable_simulation
    [cable] = world.get_semantic_annotations_by_type(
        semantic_annotation_type=DeformableCable
    )

    for _ in range(25):
        simulation.step_simulation(duration=timedelta(milliseconds=20))

    body_poses = MujocoBodyPoses(simulator=simulation.simulator)
    numpy.testing.assert_allclose(
        [body_poses.world_T_body(body=body)[:3, 3] for body in cable.node_bodies],
        cable.centreline.corners,
        atol=1e-4,
    )


# %% the world following MuJoCo


@dataclass(eq=False, kw_only=True)
class StateChangeCount(StateChangeCallback):
    """
    Counts how often the world's state changes.
    """

    count: int = 0
    """
    How often the state changed so far.
    """

    def on_state_change(self, **kwargs: Any) -> None:
        self.count += 1


def test_after_a_step_the_world_has_a_falling_body_where_mujoco_has_it(
    table_and_cable_simulation,
):
    world, table, simulation = table_and_cable_simulation
    falling_box = world.get_body_by_name(name="falling_box")

    simulation.step_simulation(duration=timedelta(milliseconds=100))

    world_T_box = world.compute_forward_kinematics_np(root=world.root, tip=falling_box)
    assert world_T_box[2, 3] < 1.0
    numpy.testing.assert_allclose(
        world_T_box,
        MujocoBodyPoses(simulator=simulation.simulator).world_T_body(body=falling_box),
        atol=1e-9,
    )


def test_a_step_changes_the_worlds_state_once_for_mujoco_and_once_for_the_cables(
    table_and_cable_simulation,
):
    """
    The world takes in MuJoCo's bodies once per step rather than after every MuJoCo step
    within it, then the cables' nodes once.
    """
    world, table, simulation = table_and_cable_simulation
    state_changes = StateChangeCount(_world=world)

    simulation.step_simulation(duration=timedelta(milliseconds=20))

    assert state_changes.count == 2


def test_after_a_step_the_world_has_the_cables_nodes_where_the_cable_simulation_put_them(
    table_and_cable_simulation,
):
    """
    MuJoCo carries the cable's node bodies only to show them, so taking MuJoCo's bodies
    in leaves the nodes where the cable simulation put them.
    """
    world, table, simulation = table_and_cable_simulation
    [simulated_cable] = simulation.cable_simulation.cables

    for _ in range(10):
        simulation.step_simulation(duration=timedelta(milliseconds=20))

    numpy.testing.assert_array_equal(
        simulated_cable.cable.centreline.corners, simulated_cable.node_positions
    )
