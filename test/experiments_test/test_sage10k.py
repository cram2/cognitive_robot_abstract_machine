"""
The SAGE-10k door-opening demo.
"""

from semantic_digital_twin.world_description.connections import ScrewAxisConnection
from copy import deepcopy

import numpy as np
import pytest

from experiments.sage_10k.sage10k_actions import Sage10kOpenDoor
from krrood.parametrization.probabilistic_backend import ProbabilisticBackend
from semantic_digital_twin.specifications.connections import (
    ScrewAxisConnectionSpecification,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Wall,
    Door,
    Handle,
)
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.world_description.derivatives import DerivativeMap
from krrood_spatial_math.spatial_types import Vector3Dimensional
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.degree_of_freedom import (
    DegreeOfFreedomLimits,
)
from semantic_digital_twin.world_description.geometry import Scale
from krrood_image.color import Color
from coraplex.plans.executors import PlanExecutor
from coraplex.plans.context_extensions import RobotAccess, StatementGrounding
from ..plan_running import run_plan
from semantic_digital_twin.robots.robot_parts import AbstractRobot


@pytest.fixture
def wall_door_handle_world():
    """
    A world with a wall whose entry way holds a door with a handle.
    """
    world = World.create_with_root_body(root_body_name="map")

    with world.modify_world():
        wall = Wall.create_with_new_body_in_world(
            name="wall",
            world=world,
            scale=Scale(x=0.1, y=4, z=2),
        )
        wall.root.visual.dye_shapes(
            color=Color.from_red_green_blue(red=0.6, green=0.6, blue=0.6)
        )

        door = Door.create_with_new_body_in_world(
            name="door",
            world=world,
            scale=Scale(x=0.11, y=1, z=2),
            world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                z=1.0
            ),
        )
        door.root.visual.dye_shapes(
            color=Color.from_red_green_blue(red=0.55, green=0.27, blue=0.07)
        )

    with world.modify_world():
        wall.add(part=door.entry_way)

    with world.modify_world():
        handle = Handle.create_with_new_body_in_world(
            name="handle",
            world=world,
            world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                z=0.6,
                y=0.25,
                x=0.06,
                yaw=np.pi,
            ),
            scale=Scale(x=0.05, y=0.02, z=0.2),
        )
        handle.root.visual.dye_shapes(
            color=Color.from_red_green_blue(red=0.8, green=0.8, blue=0.1)
        )
        door.add(part=handle)

    door.mount_on_movable_joint(
        connection_specification=ScrewAxisConnectionSpecification(
            screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                axis=Vector3Dimensional.Z()
            ),
            dof_limits=DegreeOfFreedomLimits(
                lower=DerivativeMap(position=0.0, velocity=0.0),
                upper=DerivativeMap(position=np.pi / 2, velocity=1.0),
            ),
        )
    )

    return world, wall, door, handle


def test_door_opening(wall_door_handle_world, _hsr_world_setup, rclpy_node):
    world, wall, door, handle = wall_door_handle_world
    hsr_copy = deepcopy(_hsr_world_setup)
    world.merge_world(other=hsr_copy)
    odom_combined = world.get_body_by_name(name="odom_combined")
    odom_combined.parent_connection.origin = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1, reference_frame=odom_combined.parent_kinematic_structure_entity
        )
    )

    robot = world.get_semantic_annotations_by_type(
        semantic_annotation_type=AbstractRobot
    )[0]

    run_plan(
        Sage10kOpenDoor(door=door),
        [
            RobotAccess(robot=robot),
            StatementGrounding(query_backend=ProbabilisticBackend()),
        ],
    )

    assert np.isclose(door.movable_joint.position, np.pi / 2, atol=2e-2)
