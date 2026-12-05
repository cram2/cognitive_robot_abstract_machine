"""
Tests that a copied world states each body's center of mass in that body of the copy.
"""

from __future__ import annotations

from copy import deepcopy

import pytest

from krrood_spatial_math.spatial_types import Point3Dimensional
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.inertial_properties import Inertial
from semantic_digital_twin.world_description.world_entity import Body


# %% fixtures


@pytest.fixture
def world_with_a_weighed_body() -> World:
    """
    A world whose one body below the root weighs 2 kg, centred 10 cm along its x-axis.
    """
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName(name="root"))
        weight = Body(name=PrefixedName(name="weight"))
        weight.inertial = Inertial(
            mass=2.0,
            center_of_mass=Point3Dimensional(0.1, 0.0, 0.0, reference_frame=weight),
        )
        world.add_connection(connection=FixedConnection(parent=root, child=weight))
    return world


# %% copying


def test_a_copied_body_states_its_center_of_mass_in_itself(world_with_a_weighed_body):
    copy = deepcopy(world_with_a_weighed_body)
    weight = copy.get_body_by_name(name="weight")

    assert weight.inertial.center_of_mass.reference_frame is weight


def test_a_copied_world_composes_the_center_of_mass_of_its_bodies(
    world_with_a_weighed_body,
):
    copy = deepcopy(world_with_a_weighed_body)

    center = copy.compose_center_of_mass_expression(
        branch_root=copy.root, reference_frame=copy.root
    )

    assert center.to_np()[:3].tolist() == pytest.approx([0.1, 0.0, 0.0])
