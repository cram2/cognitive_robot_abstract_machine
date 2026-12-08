"""
Shared world and tool setup for the tool-based action demos (cutting, pouring, mixing,
wiping).
"""

import math

from semantic_digital_twin.adapters.mesh import STLParser
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.robot_parts import Arm
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.geometry import (
    Box,
    Scale,
)
from krrood_image.color import Color
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

TARGET_POSITION_XYZ = (2.4, 2.2, 1.0)
"""
Position of the manipulated object on the apartment kitchen counter.
"""

BASE_POSITION_XYZ = (1.85, 2.2, 0.0)
"""
Base position in front of the kitchen counter, facing the target.
"""

CUT_MOUNT = {"z": 0.08, "pitch": -math.pi / 2}
"""
Knife mount transform on the right gripper's tool frame.
"""

MIX_MOUNT = {"z": -0.08, "pitch": math.pi / 2}
"""
Whisk mount transform on the right gripper's tool frame.
"""

POUR_MOUNT = {"z": -0.08}
"""
Cup mount transform on the right gripper's tool frame.
"""

WIPE_MOUNT = {"pitch": math.pi / 2}
"""
Sponge mount transform on the right gripper's tool frame.
"""

BREAD_COLOR = Color.from_red_green_blue(red=0.55, green=0.35, blue=0.17)
"""
Brownish color for the bread.
"""

CUP_COLOR = Color.from_red_green_blue(red=0.3, green=0.5, blue=0.9)
"""
Blueish color for the cup.
"""

BOWL_COLOR = Color.from_red_green_blue(red=0.8, green=0.2, blue=0.2)
"""
Redish color for the bowl.
"""

SPONGE_COLOR = Color.from_red_green_blue(red=0.95, green=0.85, blue=0.3)
"""
Yellowish color for the sponge.
"""


def parse_object(stl_file_name: str, color: Color | None = None) -> World:
    """
    :param stl_file_name: Name of the mesh file in the ``iai_objects`` package.
    :param color: Color to dye the mesh's visual shapes with. Keeps the mesh's own
        appearance if None.
    :return: A world containing the mesh.
    """
    object_world = STLParser(
        file_path=f"package://iai_objects/objects/{stl_file_name}"
    ).create_world()
    if color is not None:
        object_world.root.visual.dye_shapes(color=color)
    return object_world


def attach_sponge(world: World, arm: Arm) -> Body:
    """
    Attach a primitive box sponge to the arm's tool frame.

    :return: The sponge body inside ``world``.
    """
    sponge_body = Body(
        name=PrefixedName(name="sponge"),
        collision=ShapeCollection(shapes=[Box(scale=Scale(x=0.05, y=0.05, z=0.05))]),
        visual=ShapeCollection(
            shapes=[Box(scale=Scale(x=0.05, y=0.05, z=0.05), color=SPONGE_COLOR)]
        ),
    )
    tool_frame = arm.end_effector.tool_frame
    connection = FixedConnection(
        parent=tool_frame,
        child=sponge_body,
        parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            reference_frame=tool_frame, **WIPE_MOUNT
        ),
    )
    with world.modify_world():
        world.add_kinematic_structure_entity(kinematic_structure_entity=sponge_body)
        world.add_connection(connection=connection)
    return sponge_body
