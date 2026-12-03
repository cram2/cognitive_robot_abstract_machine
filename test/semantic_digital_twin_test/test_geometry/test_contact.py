"""
Tests for declaring contact parameters on shapes.
"""

from __future__ import annotations

from datetime import timedelta

from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.world_description.contact import (
    ContactFriction,
    ContactImpedance,
    ContactParameters,
    ContactStiffness,
)
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

# %% list forms


def test_contact_parameters_round_trip_through_their_list_forms():
    friction = ContactFriction(sliding=0.4, torsional=0.05, rolling=0.001)
    stiffness = ContactStiffness(
        time_constant=timedelta(milliseconds=8), damping_ratio=0.9
    )
    impedance = ContactImpedance(
        minimum=0.96, maximum=0.99, width=0.002, midpoint=0.4, power=3.0
    )

    sliding, torsional, rolling = friction.to_list()
    assert (
        ContactFriction(sliding=sliding, torsional=torsional, rolling=rolling)
        == friction
    )
    minimum, maximum, width, midpoint, power = impedance.to_list()
    assert (
        ContactImpedance(
            minimum=minimum,
            maximum=maximum,
            width=width,
            midpoint=midpoint,
            power=power,
        )
        == impedance
    )
    assert friction.to_list() == [0.4, 0.05, 0.001]
    assert stiffness.to_list() == [0.008, 0.9]
    assert impedance.to_list() == [0.96, 0.99, 0.002, 0.4, 3.0]


# %% applying to bodies


def test_contact_parameters_reach_every_collision_geometry():
    body = Body(name=PrefixedName(name="box"))
    body.collision = ShapeCollection(
        shapes=[
            Box(
                origin=HomogeneousTransformationMatrix3Dimensional(),
                scale=Scale(x=1, y=1, z=1),
            ),
            Box(
                origin=HomogeneousTransformationMatrix3Dimensional(),
                scale=Scale(x=1, y=1, z=1),
            ),
        ],
        reference_frame=body,
    )
    contact = ContactParameters.create_for_grasped_object(sliding_friction=0.4)

    contact.apply_to(bodies=[body])

    for shape in body.collision:
        attached = shape.get_simulator_property_of_type(property_type=ContactParameters)
        assert attached == contact
        assert attached is not contact
        assert attached.friction == ContactFriction(
            sliding=0.4, torsional=0.05, rolling=0.001
        )


def test_a_surface_leaves_the_geometrys_own_stiffness_and_impedance():
    body = Body(name=PrefixedName(name="table"))
    shape = Box(
        origin=HomogeneousTransformationMatrix3Dimensional(), scale=Scale(x=1, y=1, z=1)
    )
    body.collision = ShapeCollection(shapes=[shape], reference_frame=body)
    own_stiffness = ContactStiffness(time_constant=timedelta(milliseconds=50))
    own = ContactParameters(friction=ContactFriction(), stiffness=own_stiffness)
    shape.add_simulator_property(simulator_property=own)

    ContactParameters.create_for_surface(sliding_friction=0.2).apply_to(bodies=[body])

    assert shape.get_simulator_property_of_type(property_type=ContactParameters) is own
    assert own.friction == ContactFriction(sliding=0.2)
    assert own.stiffness == own_stiffness
    assert own.impedance is None


def test_a_body_without_collision_geometry_is_skipped():
    body = Body(name=PrefixedName(name="frame"))
    shape = Box(
        origin=HomogeneousTransformationMatrix3Dimensional(), scale=Scale(x=1, y=1, z=1)
    )
    body.visual = ShapeCollection(shapes=[shape], reference_frame=body)

    ContactParameters.create_for_surface().apply_to(bodies=[body])

    assert shape.get_simulator_property_of_type(property_type=ContactParameters) is None
