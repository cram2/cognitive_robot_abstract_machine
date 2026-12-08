"""
Fixtures and helpers that the tests of semantic_digital_twin share.
"""

from __future__ import annotations

import os

import pytest
from dataclasses import dataclass, field
from typing_extensions import Optional, Tuple

from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.callbacks.callback import StateChangeCallback
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from krrood_spatial_math.spatial_types import Vector3Dimensional
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    Connection6DoF,
    ScrewAxisConnection,
    FixedConnection,
    OmniDrive,
)
from semantic_digital_twin.world_description.degree_of_freedom import (
    DegreeOfFreedom,
    DegreeOfFreedomLimits,
)
from semantic_digital_twin.world_description.geometry import (
    Box,
    Scale,
    Sphere,
    Cylinder,
    Mesh,
)
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

# %% callbacks

# Every dataclass defined here must be listed in ``ignore_classes`` in
# semantic_digital_twin/scripts/generate_orm.py, otherwise ormatic silently maps it into
# a database table.


@dataclass(eq=False, kw_only=True)
class StateChangeCounter(StateChangeCallback):
    """
    Counts how often the world announced a state change.
    """

    count: int = field(default=0, init=False)
    """
    Number of state changes announced since this callback was registered.
    """

    publish_changes_of_last_call: bool | None = field(default=None, init=False)
    """
    The ``publish_changes`` the most recent announcement carried.
    """

    def on_state_change(self, **kwargs):
        self.count += 1
        self.publish_changes_of_last_call = kwargs.get("publish_changes")


# %% fixtures


@pytest.fixture
def world_setup() -> tuple[
    World,
    Body,
    Body,
    Body,
    Body,
    Body,
]:
    """
    :return: A world whose root carries a free-floating base, from which two branches
        hang: ``l1`` with ``l2`` on a slider, and ``r1`` with ``r2`` on a hinge; and
        the bodies ``l1``, ``l2``, the base, ``r1`` and ``r2``.
    """
    world = World()
    root = Body(name=PrefixedName(name="root", prefix="world"))
    l1 = Body(name=PrefixedName(name="l1"))
    l2 = Body(name=PrefixedName(name="l2"))
    bf = Body(name=PrefixedName(name="bf"))
    r1 = Body(name=PrefixedName(name="r1"))
    r2 = Body(name=PrefixedName(name="r2"))

    with world.modify_world():
        [
            world.add_kinematic_structure_entity(kinematic_structure_entity=b)
            for b in [root, l1, l2, bf, r1, r2]
        ]
        dof = DegreeOfFreedom(
            name=PrefixedName(name="dof"),
            limits=DegreeOfFreedomLimits.from_position_range_and_speed(maximum_speed=1),
        )
        world.add_degree_of_freedom(dof=dof)

        c_l1_l2 = ScrewAxisConnection(
            screw_axis=ScrewAxisConnection.create_prismatic_screw_axis(
                axis=Vector3Dimensional.X(reference_frame=l1)
            ),
            parent=l1,
            child=l2,
            raw_dof=dof,
        )
        c_r1_r2 = ScrewAxisConnection(
            screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                axis=Vector3Dimensional.Z(reference_frame=r1)
            ),
            parent=r1,
            child=r2,
            raw_dof=dof,
        )
        bf_root_l1 = FixedConnection(parent=bf, child=l1)
        bf_root_r1 = FixedConnection(parent=bf, child=r1)
        world.add_connection(connection=c_l1_l2)
        world.add_connection(connection=c_r1_r2)
        world.add_connection(connection=bf_root_l1)
        world.add_connection(connection=bf_root_r1)
        c_root_bf = Connection6DoF.create_with_dofs(parent=root, child=bf, world=world)
        world.add_connection(connection=c_root_bf)

    return world, l1, l2, bf, r1, r2


@pytest.fixture
def world_setup_simple():
    """
    :return: A world with a box, a cylinder, a sphere, a mesh and a compound body, each
        on a 6 DoF connection to the root, followed by these five bodies.
    """
    world = World()
    root = Body(name=PrefixedName(name="root", prefix="world"))
    body1 = Body(
        name=PrefixedName(name="box", prefix="test"),
        collision=ShapeCollection(
            shapes=[
                Box(
                    origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(),
                    scale=Scale(x=0.2, y=0.2, z=0.2),
                )
            ]
        ),
    )
    body2 = Body(
        name=PrefixedName(name="cylinder", prefix="test"),
        collision=ShapeCollection(
            shapes=[
                Cylinder(
                    origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(),
                    width=0.5,
                    height=0.2,
                )
            ]
        ),
    )
    body3 = Body(
        name=PrefixedName(name="sphere", prefix="test"),
        collision=ShapeCollection(
            shapes=[
                Sphere(
                    origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(),
                    radius=0.1,
                )
            ]
        ),
    )

    body4 = Body(
        name=PrefixedName(name="mesh", prefix="test"),
        collision=ShapeCollection(
            shapes=[
                Mesh(
                    origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(),
                    filename="package://iai_objects/objects/jeroen_cup.stl",
                    scale=Scale(x=10, y=10, z=10),
                )
            ]
        ),
    )
    body5 = Body(
        name=PrefixedName(name="compound", prefix="test"),
        collision=ShapeCollection(
            shapes=[
                Box(
                    origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        x=0.05
                    ),
                    scale=Scale(x=0.1, y=0.2, z=0.2),
                ),
                Box(
                    origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        x=-0.05
                    ),
                    scale=Scale(x=0.1, y=0.2, z=0.2),
                ),
            ]
        ),
    )

    with world.modify_world():
        world.add_kinematic_structure_entity(kinematic_structure_entity=body1)
        world.add_kinematic_structure_entity(kinematic_structure_entity=body2)
        world.add_kinematic_structure_entity(kinematic_structure_entity=body3)
        world.add_kinematic_structure_entity(kinematic_structure_entity=body4)
        world.add_kinematic_structure_entity(kinematic_structure_entity=body5)

        c_root_body1 = Connection6DoF.create_with_dofs(
            parent=root, child=body1, world=world
        )
        c_root_body2 = Connection6DoF.create_with_dofs(
            parent=root, child=body2, world=world
        )
        c_root_body3 = Connection6DoF.create_with_dofs(
            parent=root, child=body3, world=world
        )
        c_root_body4 = Connection6DoF.create_with_dofs(
            parent=root, child=body4, world=world
        )
        c_root_body5 = Connection6DoF.create_with_dofs(
            parent=root, child=body5, world=world
        )

        world.add_connection(connection=c_root_body1)
        world.add_connection(connection=c_root_body2)
        world.add_connection(connection=c_root_body3)
        world.add_connection(connection=c_root_body4)
        world.add_connection(connection=c_root_body5)
    return world, body1, body2, body3, body4, body5


@pytest.fixture()
def ray_test_world():
    """
    :return: A world of a few boxes to cast rays at.
    """
    world = World()
    root = Body(name=PrefixedName(name="root", prefix="world"))
    body1 = Body(
        name=PrefixedName(name="name1", prefix="test"),
        collision=ShapeCollection(
            shapes=[
                Box(
                    origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(),
                    scale=Scale(x=0.25, y=0.25, z=0.25),
                )
            ]
        ),
    )
    body2 = Body(
        name=PrefixedName(name="name2", prefix="test"),
        collision=ShapeCollection(
            shapes=[
                Box(
                    origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(),
                    scale=Scale(x=0.25, y=0.25, z=0.25),
                )
            ]
        ),
    )
    body3 = Body(
        name=PrefixedName(name="name3", prefix="test"),
        collision=ShapeCollection(
            shapes=[
                Sphere(
                    origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(),
                    radius=0.01,
                )
            ]
        ),
    )

    body4 = Body(
        name=PrefixedName(name="name4", prefix="test"),
        collision=ShapeCollection(
            shapes=[
                Sphere(
                    origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(),
                    radius=0.01,
                )
            ]
        ),
    )

    with world.modify_world():
        world.add_kinematic_structure_entity(kinematic_structure_entity=body1)
        world.add_kinematic_structure_entity(kinematic_structure_entity=body2)
        world.add_kinematic_structure_entity(kinematic_structure_entity=body3)
        world.add_kinematic_structure_entity(kinematic_structure_entity=body4)

        c_root_body1 = Connection6DoF.create_with_dofs(
            parent=root, child=body1, world=world
        )
        c_root_body2 = Connection6DoF.create_with_dofs(
            parent=root, child=body2, world=world
        )
        c_root_body3 = Connection6DoF.create_with_dofs(
            parent=root, child=body3, world=world
        )
        c_root_body4 = Connection6DoF.create_with_dofs(
            parent=root, child=body4, world=world
        )

        world.add_connection(connection=c_root_body1)
        world.add_connection(connection=c_root_body2)
        world.add_connection(connection=c_root_body3)
        world.add_connection(connection=c_root_body4)
    return world, body1, body2, body3, body4


@pytest.fixture
def two_arm_robot_world():
    """
    :return: A world with the simple two arm robot on an omnidirectional drive.
    """
    robot = "package://iai_objects/urdf/simple_two_arm_robot.urdf"
    world = World()
    with world.modify_world():
        localization_body = Body(name=PrefixedName(name="odom_combined"))
        world.add_kinematic_structure_entity(
            kinematic_structure_entity=localization_body
        )

        robot_parser = URDFParser.from_file(file_path=robot)
        world_with_robot = robot_parser.create_world()
        # world_with_pr2.plot_kinematic_structure()
        root = world_with_robot.root
        c_root_bf = OmniDrive.create_with_dofs(
            parent=localization_body, child=root, world=world
        )
        world.merge_world(other=world_with_robot, root_connection=c_root_bf)
    return world


@pytest.fixture
def pr2_world():
    """
    A world of the PR2, its base moved by an omnidirectional drive below an
    ``odom_combined`` body.
    """
    urdf_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "resources", "urdf"
    )
    pr2 = os.path.join(urdf_dir, "pr2_kinematic_tree.urdf")
    pr2_parser = URDFParser.from_file(file_path=pr2)
    world_with_pr2 = pr2_parser.create_world()
    with world_with_pr2.modify_world():
        pr2_root = world_with_pr2.root
        localization_body = Body(name=PrefixedName(name="odom_combined"))
        world_with_pr2.add_kinematic_structure_entity(
            kinematic_structure_entity=localization_body
        )
        c_root_bf = OmniDrive.create_with_dofs(
            parent=localization_body, child=pr2_root, world=world_with_pr2
        )
        world_with_pr2.add_connection(connection=c_root_bf)

    return world_with_pr2
