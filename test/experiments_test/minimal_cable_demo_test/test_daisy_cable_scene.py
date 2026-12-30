"""
Following a running Giskard in the physics of the cable demonstrations, with Giskard
stood in for by an executor that moves a joint of its world.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from datetime import timedelta

import numpy
import pytest
from semantic_digital_twin.robots.daisy import DAiSy

pytest.importorskip("superdex.physics")

from cramph.context import StatechartContext
from cramph.statechart import Statechart
from experiments.minimal_cable_demo.daisy_cable_scene import CommandLineFlag
from experiments.minimal_cable_demo.demo import MinimalCableDemonstration
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.semantic_annotations.deformable_cable import DeformableCable
from semantic_digital_twin.world_description.connections import Connection6DoF
from semantic_digital_twin.world_description.world_entity import Body
from semantic_digital_twin.world_description.degree_of_freedom import (
    DegreeOfFreedom,
)

pytestmark = pytest.mark.skipif(
    not DAiSy.is_description_installed(), reason="DAiSy not installed"
)

# %% a stand-in for the running Giskard


@dataclass(kw_only=True)
class JointMovingGiskard:
    """
    Stands in for the executor sending a plan to a running Giskard: executing it
    commands one joint of the world Giskard serves to a new position.
    """

    context: StatechartContext
    """
    The context of the plan, over the world Giskard serves.
    """

    joint: DegreeOfFreedom
    """
    The degree of freedom of the joint that is moved.
    """

    target_position: float
    """
    Where the joint is moved to.
    """

    def compile(self, *, statechart: Statechart) -> None:
        """
        Accept the plan without looking at it.
        """

    def execute(self) -> None:
        """
        Command the joint to :attr:`target_position`.
        """
        world = self.context.world
        world.state[self.joint.id].position = self.target_position
        world.notify_state_change()

    def close(self) -> None:
        """
        Nothing to release.
        """


# %% following a running Giskard


def test_the_simulated_robot_is_commanded_where_the_running_giskard_moved_the_robot():
    """
    Once a step sent to the running Giskard is done, the simulated robot is commanded to
    the joint positions the world Giskard serves holds.
    """
    demonstration = MinimalCableDemonstration(
        headless=True, uses_running_giskard=True, settle_duration=timedelta()
    )
    world, _ = MinimalCableDemonstration(headless=True).create_world()
    demonstration.giskard_world, giskard_daisy = MinimalCableDemonstration(
        headless=True
    ).create_world()
    [finger] = giskard_daisy.right_arm.end_effector.finger_connections
    target_position = 0.02
    demonstration._running_giskard_executor = lambda *, daisy: JointMovingGiskard(
        context=StatechartContext(world=demonstration.giskard_world),
        joint=finger.raw_dof,
        target_position=target_position,
    )
    simulation = demonstration.create_simulation(world=world)
    try:
        demonstration.perform_physically(
            daisy=giskard_daisy,
            simulation=simulation,
            steps=[
                demonstration.close_on_cable(
                    gripper=giskard_daisy.left_arm.end_effector
                )
            ],
        )
    finally:
        simulation.stop_simulation()

    assert world.state[
        world.get_degree_of_freedom_by_name(name=finger.raw_dof.name).id
    ].position == pytest.approx(target_position)


def test_joints_only_the_running_giskard_has_are_not_commanded_in_the_simulation():
    """
    The world the running Giskard serves may hold degrees of freedom the simulated world
    does not, such as the copy of the cable under Giskard's own root; the simulated
    robot still starts where Giskard's robot is.
    """
    demonstration = MinimalCableDemonstration(headless=True, uses_running_giskard=True)
    world, _ = MinimalCableDemonstration(headless=True).create_world()
    demonstration.giskard_world, giskard_daisy = MinimalCableDemonstration(
        headless=True
    ).create_world()
    giskard_world = demonstration.giskard_world
    with giskard_world.modify_world():
        body = Body(name=PrefixedName(name="only_in_the_giskard_world"))
        giskard_world.add_body(body=body)
        giskard_world.add_connection(
            connection=Connection6DoF.create_with_dofs(
                world=giskard_world, parent=giskard_world.root, child=body
            )
        )
    [finger] = giskard_daisy.right_arm.end_effector.finger_connections
    target_position = 0.02
    giskard_world.state[finger.raw_dof.id].position = target_position
    giskard_world.notify_state_change()

    simulation = demonstration.create_simulation(world=world)
    simulation.stop_simulation()

    assert world.state[
        world.get_degree_of_freedom_by_name(name=finger.raw_dof.name).id
    ].position == pytest.approx(target_position)


# %% the cable in the world the running Giskard serves


@pytest.fixture
def demonstration_with_a_cable_in_both_worlds():
    """
    A demonstration following a running Giskard, stood in for by a world of its own,
    with the cable laid in the simulated world and a started simulation of it.
    """
    demonstration = MinimalCableDemonstration(headless=True, uses_running_giskard=True)
    world, _ = MinimalCableDemonstration(headless=True).create_world()
    demonstration.giskard_world, _ = MinimalCableDemonstration(
        headless=True
    ).create_world()
    cable = demonstration.lay_cable_on_the_table(world=world)
    simulation = demonstration.create_simulation(world=world)
    yield demonstration, cable, simulation
    demonstration.tear_down(simulation=simulation)


def test_the_world_the_running_giskard_serves_shows_the_simulated_cable(
    demonstration_with_a_cable_in_both_worlds,
):
    """
    While the cable settles, the world the running Giskard serves holds a cable whose
    nodes are where the simulated cable's are.
    """
    demonstration, cable, simulation = demonstration_with_a_cable_in_both_worlds

    demonstration.let_the_cable_settle(
        simulation=simulation, duration=timedelta(seconds=0.2)
    )

    [shown] = demonstration.giskard_world.get_semantic_annotations_by_type(
        semantic_annotation_type=DeformableCable
    )
    numpy.testing.assert_allclose(
        shown.centreline.corners, cable.centreline.corners, atol=1e-9
    )


def test_tearing_down_takes_the_cable_out_of_the_world_the_running_giskard_serves(
    demonstration_with_a_cable_in_both_worlds,
):
    """
    Tearing the demonstration down leaves the world the running Giskard serves without
    the cable and its node bodies.
    """
    demonstration, cable, simulation = demonstration_with_a_cable_in_both_worlds
    giskard_world = demonstration.giskard_world
    bodies_with_the_cable = len(giskard_world.bodies)

    demonstration.tear_down(simulation=simulation)

    assert (
        giskard_world.get_semantic_annotations_by_type(
            semantic_annotation_type=DeformableCable
        ),
        len(giskard_world.bodies),
    ) == ([], bodies_with_the_cable - len(cable.node_bodies))


# %% command line


def test_the_running_giskard_switch_makes_the_demonstration_use_the_running_giskard(
    monkeypatch,
):
    """
    The ``--running-giskard`` switch makes the demonstration send the robot's motions to
    a Giskard node already running.
    """
    monkeypatch.setattr(sys, "argv", ["demo", CommandLineFlag.RUNNING_GISKARD])

    demonstration = MinimalCableDemonstration.from_command_line(description="")

    assert demonstration.uses_running_giskard
