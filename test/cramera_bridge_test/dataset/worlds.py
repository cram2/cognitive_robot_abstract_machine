"""
Small worlds built from native CRAM classes for the tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy
import PIL.Image
import trimesh
from typing_extensions import Dict, List, Tuple

from cramera_bridge.performing import TaskContext
from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.collision_checking.collision_rules import (
    AvoidExternalCollisions,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.minimal_robot import MinimalRobot
from semantic_digital_twin.robots.pr2 import PR2
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Vector3Dimensional,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    Connection6DoF,
    FixedConnection,
    ScrewAxisConnection,
)
from semantic_digital_twin.world_description.degree_of_freedom import (
    DegreeOfFreedomLimits,
)
from semantic_digital_twin.world_description.geometry import (
    Box,
    Color,
    Cylinder,
    Mesh,
    Scale,
    Texture,
)
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

MESHES = Path(__file__).parent / "meshes"
"""
The mesh files the test worlds use.
"""

CUP_MESH = MESHES / "cup.obj"
"""
An OBJ mesh with a material library beside it.
"""

ROS_PACKAGE_NAME = "cramera_test_objects"
"""
The name of the ROS package the ``ros_package`` fixture writes the cup's mesh into.
"""

PACKAGED_CUP = f"package://{ROS_PACKAGE_NAME}/objects/{CUP_MESH.name}"
"""
The ``package://`` reference to the cup's mesh in :data:`ROS_PACKAGE_NAME`.
"""

ROBOT_NAMES = ("carrier", "refiller")
"""
The names of the robots of :class:`TwoRobots`, in the order they perform their plans.
"""

# %% kitchen


@dataclass
class KitchenWorld:
    """
    A world with a fixed table, a cylinder milk carton, a mesh cup and a frame without
    shapes, the last three held by six degrees of freedom.
    """

    world: World
    """
    The world.
    """

    root: Body
    """
    The world's root, ``map``.
    """

    table: Body
    """
    A box fixed to the root.
    """

    milk: Body
    """
    A free cylinder standing on the table.
    """

    cup: Body
    """
    A free body drawn from :data:`CUP_MESH`.
    """

    frame: Body
    """
    A free body without any shapes.
    """

    milk_connection: Connection6DoF
    """
    The connection holding the milk.
    """

    @classmethod
    def build(cls) -> KitchenWorld:
        """
        :return: A new kitchen world.
        """
        world = World()
        root = Body(name=PrefixedName(name="map"))
        table = Body(
            name=PrefixedName(name="table", prefix="kitchen"),
            visual=ShapeCollection(
                shapes=[
                    Box(
                        scale=Scale(x=1.0, y=0.6, z=0.05),
                        color=Color.from_red_green_blue(red=0.6, green=0.4, blue=0.2),
                    )
                ]
            ),
        )
        milk = Body(
            name=PrefixedName(name="milk", prefix="kitchen"),
            visual=ShapeCollection(
                shapes=[
                    Cylinder(
                        width=0.06,
                        height=0.2,
                        color=Color.from_red_green_blue(
                            red=0.2, green=0.4, blue=0.8, opacity=0.5
                        ),
                    )
                ]
            ),
        )
        cup = Body(
            name=PrefixedName(name="cup", prefix="kitchen"),
            visual=ShapeCollection(shapes=[Mesh(filename=str(CUP_MESH))]),
        )
        frame = Body(name=PrefixedName(name="frame", prefix="kitchen"))
        with world.modify_world():
            world.add_kinematic_structure_entity(kinematic_structure_entity=root)
            world.add_connection(
                connection=FixedConnection(
                    parent=root,
                    child=table,
                    parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        x=1.0, y=0.0, z=0.75
                    ),
                )
            )
            milk_connection = Connection6DoF.create_with_dofs(
                parent=root, child=milk, world=world
            )
            world.add_connection(connection=milk_connection)
            world.add_connection(
                connection=Connection6DoF.create_with_dofs(
                    parent=root, child=cup, world=world
                )
            )
            world.add_connection(
                connection=Connection6DoF.create_with_dofs(
                    parent=root, child=frame, world=world
                )
            )
        milk_connection.origin = (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=1.0, y=0.1, z=0.9, reference_frame=root
            )
        )
        return cls(
            world=world,
            root=root,
            table=table,
            milk=milk,
            cup=cup,
            frame=frame,
            milk_connection=milk_connection,
        )


# %% textured surfaces

BRICKS_TEXTURE = Path(__file__).parent / "textures" / "bricks.png"
"""
A small texture image.
"""

UV_MAPPED_MESH = MESHES / "uv_mapped" / "panel.obj"
"""
An OBJ mesh with texture coordinates but no material library, as MuJoCo scenes ship
them.
"""


@dataclass
class TexturedWorld:
    """
    A world with a textured wall, a textured panel whose texture its mesh file does not
    name, and the same panel without a texture, each fixed to the root.
    """

    world: World
    """
    The world.
    """

    wall: Body
    """
    A box carrying :data:`BRICKS_TEXTURE`, repeated per meter.
    """

    panel: Body
    """
    A body drawn from :data:`UV_MAPPED_MESH` with :data:`BRICKS_TEXTURE` applied.
    """

    bare_panel: Body
    """
    A body drawn from :data:`UV_MAPPED_MESH` alone.
    """

    tiled_floor: Body
    """
    Two triangles side by side, drawn from mesh files that carry :data:`BRICKS_TEXTURE`
    themselves, each repeating it three times across.
    """

    @staticmethod
    def tile(x: float) -> Mesh:
        """
        :param x: Where the tile sits along the body's x axis.
        :return: A triangle written with :data:`BRICKS_TEXTURE`, repeated three times.
        """
        return Mesh.from_trimesh(
            mesh=trimesh.Trimesh(
                vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                faces=[[0, 1, 2]],
                process=False,
            ),
            uv=numpy.array([[0.0, 0.0], [3.0, 0.0], [0.0, 3.0]]),
            texture_file_path=str(BRICKS_TEXTURE),
            origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=x),
        )

    @classmethod
    def build(cls) -> TexturedWorld:
        """
        :return: A new textured world.
        """
        world = World()
        root = Body(name=PrefixedName(name="map"))
        wall = Body(
            name=PrefixedName(name="wall", prefix="kitchen"),
            visual=ShapeCollection(
                shapes=[
                    Box(
                        scale=Scale(x=2.0, y=0.1, z=1.0),
                        texture=Texture(
                            file_path=str(BRICKS_TEXTURE),
                            repeat=(3.0, 3.0),
                            uniform=True,
                        ),
                    )
                ]
            ),
        )
        panel = Body(
            name=PrefixedName(name="panel", prefix="kitchen"),
            visual=ShapeCollection(
                shapes=[
                    Mesh.from_file(
                        file_path=str(UV_MAPPED_MESH),
                        texture_file_path=str(BRICKS_TEXTURE),
                    )
                ]
            ),
        )
        bare_panel = Body(
            name=PrefixedName(name="bare_panel", prefix="kitchen"),
            visual=ShapeCollection(shapes=[Mesh(filename=str(UV_MAPPED_MESH))]),
        )
        tiled_floor = Body(
            name=PrefixedName(name="tiled_floor", prefix="kitchen"),
            visual=ShapeCollection(shapes=[cls.tile(0.0), cls.tile(2.0)]),
        )
        with world.modify_world():
            world.add_kinematic_structure_entity(kinematic_structure_entity=root)
            for body in (wall, panel, bare_panel, tiled_floor):
                world.add_connection(
                    connection=FixedConnection(parent=root, child=body)
                )
        return cls(
            world=world,
            wall=wall,
            panel=panel,
            bare_panel=bare_panel,
            tiled_floor=tiled_floor,
        )


@dataclass(frozen=True)
class WrittenSurface:
    """
    A binary glTF file holding one textured surface, read back.
    """

    path: Path
    """
    The file.
    """

    def mesh(self) -> trimesh.Trimesh:
        """
        :return: The file's only mesh.
        """
        [mesh] = trimesh.load_scene(str(self.path)).geometry.values()
        return mesh

    def image(self) -> numpy.ndarray:
        """
        :return: The pixels of the mesh's texture.
        """
        return numpy.asarray(
            self.mesh().visual.material.baseColorTexture.convert("RGB")
        )

    @staticmethod
    def pixels_of(image_file: Path) -> numpy.ndarray:
        """
        :param image_file: An image file.
        :return: Its pixels.
        """
        return numpy.asarray(PIL.Image.open(image_file).convert("RGB"))


# %% robot


@dataclass
class RobotWorld:
    """
    A PR2 parsed from its URDF, standing in the world's root.
    """

    world: World
    """
    The world.
    """

    robot: PR2
    """
    The robot's annotation.
    """

    @classmethod
    def build(cls) -> RobotWorld:
        """
        :return: A new world holding a PR2.
        """
        world = URDFParser.from_file(file_path=PR2.get_ros_file_path()).create_world()
        return cls(world=world, robot=PR2.from_world(world=world))


# %% robots of several plans


@dataclass
class TwoRobots:
    """
    Two bodiless robots standing in a world of their own, each to perform a plan of its
    own; the world a publisher shows does not hold them.
    """

    world: World
    """
    The robots' world.
    """

    robots: List[MinimalRobot]
    """
    The robots, named after :data:`ROBOT_NAMES`.
    """

    @classmethod
    def build(cls) -> TwoRobots:
        """
        :return: A new world holding the two robots.
        """
        world = World()
        root = Body(name=PrefixedName(name="map"))
        bases = [
            Body(name=PrefixedName(name="base", prefix=name)) for name in ROBOT_NAMES
        ]
        with world.modify_world():
            world.add_kinematic_structure_entity(kinematic_structure_entity=root)
            for base in bases:
                world.add_connection(
                    connection=FixedConnection(parent=root, child=base)
                )
        robots = [
            MinimalRobot(name=PrefixedName(name=name), root=base)
            for name, base in zip(ROBOT_NAMES, bases)
        ]
        with world.modify_world():
            for robot in robots:
                world.add_semantic_annotation(semantic_annotation=robot)
        return cls(world=world, robots=robots)

    def context(self, robot: MinimalRobot) -> TaskContext:
        """
        :param robot: One of the robots.
        :return: The context of a plan the robot performs.
        """
        return TaskContext(world=self.world, robot=robot)


# %% collision checks

OBSTACLE_PLACES: Dict[str, Tuple[float, float]] = {
    "near": (0.21, 0.0),
    "close": (0.0, 0.25),
    "clear": (-0.32, 0.0),
    "far": (0.0, -0.7),
}
"""
Where each obstacle of :class:`CollidingBoxes` stands: a centimetre from the arm, five
centimetres, twelve, and so far that no check reports it.
"""

LIFT_HEIGHT = 1.0
"""
How high the arm can be lifted, in metres: well clear of every obstacle.
"""

BOX_SIZE = 0.2
"""
The edge of the arm and of each obstacle, in metres.
"""

VIOLATED_DISTANCE = 0.02
"""
The distance below which :class:`CollidingBoxes`' rule is violated.
"""

BUFFER_ZONE_DISTANCE = 0.1
"""
The distance below which a pair is within the buffer zone of that rule.
"""


@dataclass
class CollidingBoxes:
    """
    A robot whose box arm moves on a controlled prismatic joint, among four fixed boxes
    placed by :data:`OBSTACLE_PLACES`, so collision checks report each kind of contact.
    """

    world: World
    """
    The world.
    """

    robot: MinimalRobot
    """
    The robot.
    """

    arm: Body
    """
    The robot's only body with a shape.
    """

    lift: ScrewAxisConnection
    """
    The prismatic joint raising the arm.
    """

    obstacles: Dict[str, Body]
    """
    The obstacles by their names.
    """

    @classmethod
    def build(cls) -> CollidingBoxes:
        """
        :return: A new world of boxes whose collisions are not avoided yet.
        """
        world = World()
        root = Body(name=PrefixedName(name="map"))
        base = Body(name=PrefixedName(name="base", prefix="robot"))
        arm = Body(
            name=PrefixedName(name="arm", prefix="robot"),
            collision=cls.box(),
            visual=cls.box(),
        )
        obstacles = {
            name: Body(
                name=PrefixedName(name=name, prefix="room"),
                collision=cls.box(),
                visual=cls.box(),
            )
            for name in OBSTACLE_PLACES
        }
        with world.modify_world():
            world.add_kinematic_structure_entity(kinematic_structure_entity=root)
            world.add_connection(connection=FixedConnection(parent=root, child=base))
            lift = ScrewAxisConnection.create_with_dofs(
                world=world,
                parent=base,
                child=arm,
                screw_axis=ScrewAxisConnection.create_prismatic_screw_axis(
                    axis=Vector3Dimensional.Z()
                ),
                dof_limits=DegreeOfFreedomLimits.from_position_range_and_speed(
                    lower_position=0.0, upper_position=LIFT_HEIGHT, maximum_speed=1.0
                ),
            )
            world.add_connection(connection=lift)
            for name, (x, y) in OBSTACLE_PLACES.items():
                world.add_connection(
                    connection=FixedConnection(
                        parent=root,
                        child=obstacles[name],
                        parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                            x=x, y=y, z=0.0
                        ),
                    )
                )
        robot = MinimalRobot(name=PrefixedName(name="robot"), root=base)
        with world.modify_world():
            world.set_dofs_has_hardware_interface(
                dofs=list(world.degrees_of_freedom), value=True
            )
            world.add_semantic_annotation(semantic_annotation=robot)
        return cls(world=world, robot=robot, arm=arm, lift=lift, obstacles=obstacles)

    @staticmethod
    def box() -> ShapeCollection:
        """
        :return: A cube of :data:`BOX_SIZE`.
        """
        return ShapeCollection(
            shapes=[Box(scale=Scale(x=BOX_SIZE, y=BOX_SIZE, z=BOX_SIZE))]
        )

    def avoid_collisions(self) -> None:
        """
        Keep the arm away from every obstacle under one rule.
        """
        with self.world.modify_world():
            self.world.collision_manager.add_default_rule(
                rule=AvoidExternalCollisions(
                    robot=self.robot,
                    buffer_zone_distance=BUFFER_ZONE_DISTANCE,
                    violated_distance=VIOLATED_DISTANCE,
                )
            )
        self.world.collision_manager.update_collision_matrix()

    def check(self) -> None:
        """
        Check collisions, as a motion avoiding them does every tick.
        """
        self.world.collision_manager.compute_collisions()
