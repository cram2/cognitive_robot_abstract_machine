"""
A predefined kitchen environment and the parts it is built from, such as its window walls and sofa.
"""

from __future__ import annotations

# %% Imports
from semantic_digital_twin.world_description.connections import ScrewAxisConnection
from dataclasses import dataclass, field
from pathlib import Path
from enum import StrEnum
from typing_extensions import cast

import trimesh

import numpy as np

from krrood.patterns.float_enumeration import FloatEnum

from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.semantic_annotations.semantic_annotations import Room, Floor
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Aperture,
    Table,
    Sofa,
    TrashCan,
    Fridge,
    CounterTop,
    Wall,
    Cabinet,
    Cupboard,
    ShelfLayer,
    Door,
    Handle,
    DiningTable,
    Leg,
    Drawer,
    Desk,
    Sink,
    Dishwasher,
    Cooktop,
    Oven,
    WallPanel,
    KitchenIsland,
)
from semantic_digital_twin.specifications.connections import (
    ScrewAxisConnectionSpecification,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
    RegionSpecification,
)
from semantic_digital_twin.specifications.semantic_annotations import (
    SemanticAnnotationWithRootSpecification,
)
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
    Vector3Dimensional,
)
from semantic_digital_twin.utils import create_cache_dir
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.degree_of_freedom import (
    DegreeOfFreedomLimits,
)
from semantic_digital_twin.world_description.geometry import (
    Box,
    Scale,
    Mesh,
)
from krrood_image.color import Color, NamedColor
from semantic_digital_twin.world_description.geometry import Cylinder
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body, Region
from semantic_digital_twin.world_source import WorldSource


# %% Articulation limits
class MaximumSpeed(FloatEnum):
    """
    The speed limits of the kitchen's movable parts.
    """

    HINGED_DOOR = np.pi / 2
    """
    Angular speed limit of a hinged door in rad/s.

    Taken from the revolute joint limits of the apartment description in
    ``iai_apartment``, which uses this value for every one of its hinged doors.
    """

    DRAWER = 0.5
    """
    Linear speed limit of a drawer in m/s.

    Taken from the prismatic joint limits of the apartment description in
    ``iai_apartment``.
    """


# %% Wall parts
class WindowWallPart(StrEnum):
    """
    Named bodies and window bays in the predefined kitchen wall.
    """

    WALL = "north_wall"
    """
    Main enclosing wall with window apertures.
    """
    CHANNEL = "north_wall_cable_channel"
    """
    Surface-mounted service channel near the floor.
    """
    LOWER_STRIP = "north_wall_lower_strip"
    """
    Exposed surface beneath the channel.
    """
    FIRST_WINDOW = "north_window_0"
    """
    Window bay beside the kitchen run.
    """
    SECOND_WINDOW = "north_window_1"
    """
    Middle window bay along the wall.
    """
    THIRD_WINDOW = "north_window_2"
    """
    Window bay toward the curved room corner.
    """


class WindowWallResource(StrEnum):
    """
    Cache categories for generated wall geometry.
    """

    GEOMETRY = "kitchen_window_wall"
    """
    Persistent generated meshes for the measured wall strips.
    """


# %% Surface measurements
@dataclass(kw_only=True)
class WallProfile:
    """
    A face coordinate varying linearly along the wall in root coordinates.
    """

    coordinate_at_reference: float
    """
    Face coordinate at the reference position in metres.
    """
    along_wall_slope: float = 0.0
    """
    Coordinate change per metre along root Y.
    """
    reference_y: float = -1.0
    """
    Along-wall reference position in metres.
    """

    def coordinate_at(self, *, along_wall_y: float) -> float:
        """
        Return the face coordinate at an along-wall position.
        """
        return self.coordinate_at_reference + self.along_wall_slope * (
            along_wall_y - self.reference_y
        )


@dataclass(kw_only=True)
class WallStrip:
    """
    A solid wall-mounted strip bounded by fitted front, top and bottom faces.
    """

    front: WallProfile
    """
    Root X coordinate of the exposed face.
    """
    top: WallProfile
    """
    Root Z coordinate of the top face.
    """
    bottom: WallProfile
    """
    Root Z coordinate of the bottom face.
    """

    def create_in_world(
        self,
        *,
        world: World,
        name: WindowWallPart,
        wall: KitchenWindowWall,
    ) -> WallPanel:
        """
        Add a closed collision and visual solid backed by the wall plane.
        """
        vertices = [
            (depth_x, along_wall_y, height_z)
            for along_wall_y in (wall.start_y, wall.end_y)
            for depth_x in (
                self.front.coordinate_at(along_wall_y=along_wall_y),
                wall.interior_x,
            )
            for height_z in (
                self.bottom.coordinate_at(along_wall_y=along_wall_y),
                self.top.coordinate_at(along_wall_y=along_wall_y),
            )
        ]
        mesh = Mesh.from_trimesh(
            mesh=trimesh.points.PointCloud(vertices).convex_hull,
            directory=wall.geometry_directory,
        )
        specification = SemanticAnnotationWithRootSpecification(
            name=name,
            semantic_annotation_type=WallPanel,
            root_specification=BodySpecification(
                name=None, shapes=ShapeCollection(shapes=[mesh])
            ),
        )
        return specification.spawn(world=world)


# %% Window recesses
@dataclass(kw_only=True)
class WindowRecess:
    """
    An observed window bay with a sill and a closed recessed panel.
    """

    name: WindowWallPart
    """
    Stable name of the window bay.
    """
    start_y: float
    """
    First opening edge along root Y in metres.
    """
    end_y: float
    """
    Last opening edge along root Y in metres.
    """
    sill_top: float
    """
    Sill top above the registered floor in metres.
    """
    opening_top: float = 2.960
    """
    Upper recess boundary above the floor in metres.
    """

    def add_to_wall(
        self, *, world: World, wall: Wall, model: KitchenWindowWall
    ) -> None:
        """
        Cut the window recess and add its sill and closed collision panel.
        """
        depth = model.panel_front_x + model.backing_thickness - model.interior_x
        opening_height = self.opening_top - self.sill_top
        center_y = (self.start_y + self.end_y) / 2
        width = self.end_y - self.start_y
        aperture = Aperture.create_with_new_region_in_world(
            name=f"{self.name}_opening",
            world=world,
            world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=model.interior_x + depth / 2,
                y=center_y,
                z=(self.sill_top + self.opening_top) / 2,
            ),
            scale=Scale(x=depth * 2, y=width, z=opening_height),
        )
        wall.add(part=aperture)
        window_panel = WallPanel.create_with_new_body_in_world(
            name=f"{self.name}_panel",
            world=world,
            world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=model.panel_front_x + model.panel_thickness / 2,
                y=center_y,
                z=(self.sill_top + self.opening_top) / 2,
            ),
            scale=Scale(x=model.panel_thickness, y=width, z=opening_height),
        )
        for shape in window_panel.root.visual.shapes:
            shape.color = Color(hue=0.55, saturation=0.75, value=0.9, opacity=0.3)
        sill_depth = model.panel_front_x + model.panel_thickness - model.sill_front_x
        WallPanel.create_with_new_body_in_world(
            name=f"{self.name}_sill",
            world=world,
            world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=model.sill_front_x + sill_depth / 2,
                y=center_y,
                z=self.sill_top - model.sill_thickness / 2,
            ),
            scale=Scale(x=sill_depth, y=width, z=model.sill_thickness),
        )


# %% Window wall construction
@dataclass(kw_only=True)
class KitchenWindowWall:
    """
    The lab's window wall with recessed bays and projecting lower features.
    """

    interior_x: float = 4.986
    """
    Observed main room-facing wall plane in metres.
    """
    start_y: float = -2.510
    """
    Existing wall endpoint beside the kitchen run in metres.
    """
    end_y: float = 5.580
    """
    Wall endpoint overlapping the existing curved corner in metres.
    """
    height: float = 3.0
    """
    Retained nominal wall height in metres.
    """
    panel_front_x: float = 5.129
    """
    Observed window-assembly depth used for closed collision panels in metres.
    """
    backing_thickness: float = 0.05
    """
    Nominal wall material behind the window-assembly plane in metres.
    """
    panel_thickness: float = 0.01
    """
    Nominal closed window-panel thickness in metres.
    """
    sill_front_x: float = 4.945
    """
    Observed roomward sill edge in metres.
    """
    sill_thickness: float = 0.02
    """
    Approximate sill slab thickness in metres.
    """
    windows: tuple[WindowRecess, ...] = field(
        default_factory=lambda: (
            WindowRecess(
                name=WindowWallPart.FIRST_WINDOW,
                start_y=-2.370,
                end_y=-0.205,
                sill_top=0.619,
            ),
            WindowRecess(
                name=WindowWallPart.SECOND_WINDOW,
                start_y=0.374,
                end_y=2.542,
                sill_top=0.615,
            ),
            WindowRecess(
                name=WindowWallPart.THIRD_WINDOW,
                start_y=3.124,
                end_y=5.300,
                sill_top=0.611,
            ),
        )
    )
    """
    Observed window-bay boundaries and sill levels.
    """
    cable_channel: WallStrip = field(
        default_factory=lambda: WallStrip(
            front=WallProfile(
                coordinate_at_reference=4.92004270, along_wall_slope=-0.004738043
            ),
            top=WallProfile(
                coordinate_at_reference=0.24908890, along_wall_slope=-0.002023020
            ),
            bottom=WallProfile(
                coordinate_at_reference=0.08430169, along_wall_slope=-0.002697850
            ),
        )
    )
    """
    Fitted channel faces extended along the wall.
    """
    lower_strip_front: WallProfile = field(
        default_factory=lambda: WallProfile(
            coordinate_at_reference=4.94318739, along_wall_slope=-0.004332790
        )
    )
    """
    Observed face of the exposed strip below the channel.
    """
    geometry_directory: Path = field(
        default_factory=lambda: create_cache_dir(WindowWallResource.GEOMETRY)
    )
    """
    Persistent directory for generated collision and visual meshes.
    """

    def create_in_world(self, *, world: World) -> Wall:
        """
        Add the windowed wall and its fixed surface-mounted features.
        """
        depth = self.panel_front_x + self.backing_thickness - self.interior_x
        wall = Wall.create_with_new_body_in_world(
            name=WindowWallPart.WALL,
            world=world,
            world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=self.interior_x + depth / 2,
                y=(self.start_y + self.end_y) / 2,
            ),
            scale=Scale(x=depth, y=self.end_y - self.start_y, z=self.height),
        )
        for window in self.windows:
            window.add_to_wall(world=world, wall=wall, model=self)
        self.cable_channel.create_in_world(
            world=world, name=WindowWallPart.CHANNEL, wall=self
        )
        lower_strip = WallStrip(
            front=self.lower_strip_front,
            top=self.cable_channel.bottom,
            bottom=WallProfile(coordinate_at_reference=0.0),
        )
        lower_strip.create_in_world(
            world=world, name=WindowWallPart.LOWER_STRIP, wall=self
        )
        return wall


# %% Sofa surface measurements
@dataclass(kw_only=True)
class SofaProfilePoint:
    """
    A depth and floor-relative height on an upholstered side profile.
    """

    depth: float
    """
    Coordinate along the sofa's local depth axis.
    """
    height: float
    """
    Height above the room floor.
    """


@dataclass(kw_only=True)
class SofaProfile:
    """
    A convex upholstery profile extruded across a specified width interval.
    """

    points: list[SofaProfilePoint]
    """
    Observed profile corners in depth and floor-relative height.
    """

    def create_mesh(
        self, *, minimum_width: float, maximum_width: float, origin_height: float
    ) -> trimesh.Trimesh:
        """
        Create a closed solid expressed relative to the sofa body origin.
        """
        vertices = [
            (point.depth, width, point.height - origin_height)
            for width in (minimum_width, maximum_width)
            for point in self.points
        ]
        return trimesh.points.PointCloud(vertices).convex_hull


class SofaResource(StrEnum):
    """
    Persistent geometry resource category for the kitchen sofa.
    """

    GEOMETRY = "kitchen_sofa"


@dataclass(kw_only=True)
class KitchenSofa:
    """
    A sofa with two seat cushions, two back cushions and solid armrests.
    """

    origin_height: float = 0.34
    """
    Retained sofa body origin height above the floor.
    """
    width: float = 1.68
    """
    Retained outer width across the armrests.
    """
    depth: float = 0.94
    """
    Retained base depth, excluding the observed front cushion overhang.
    """
    base_height: float = 0.29
    """
    Top of the conservative solid lower frame.
    """
    back_support_front: float = 0.20
    """
    Front of the conservative backing beneath the back cushions.
    """
    back_support_height: float = 0.40
    """
    Top of the conservative backing beneath the back cushions.
    """
    arm_width: float = 0.14
    """
    Width of each armrest.
    """
    cushion_gap: float = 0.012
    """
    Separation between the two seat and back cushions.
    """
    seat_surface_depth: float = 0.40
    """
    Depth of the semantic seating support patch.
    """
    seat_surface_width_margin: float = 0.05
    """
    Inset of the seating support patch from each inner arm face.
    """
    seat_surface_center_depth: float = -0.12
    """
    Centre of the seating support patch along the sofa depth axis.
    """
    seat_surface_height: float = 0.435
    """
    Floor-relative height of the seating support patch centre.
    """
    seat_surface_slope: float = 0.075
    """
    Seating support height decrease per metre toward the back.
    """
    seat_surface_thickness: float = 0.005
    """
    Thickness of the virtual seating support region.
    """
    geometry_directory: Path = field(
        default_factory=lambda: create_cache_dir(SofaResource.GEOMETRY)
    )
    """
    Persistent directory for the sofa's generated visual and collision mesh.
    """
    seat: SofaProfile = field(
        default_factory=lambda: SofaProfile(
            points=[
                SofaProfilePoint(depth=-0.50, height=0.28),
                SofaProfilePoint(depth=-0.50, height=0.35),
                SofaProfilePoint(depth=-0.48, height=0.41),
                SofaProfilePoint(depth=-0.44, height=0.44),
                SofaProfilePoint(depth=-0.36, height=0.453),
                SofaProfilePoint(depth=-0.25, height=0.444),
                SofaProfilePoint(depth=-0.15, height=0.435),
                SofaProfilePoint(depth=-0.05, height=0.428),
                SofaProfilePoint(depth=0.05, height=0.421),
                SofaProfilePoint(depth=0.18, height=0.406),
                SofaProfilePoint(depth=0.20, height=0.28),
            ]
        )
    )
    """
    Rounded front and gently sloping upper surface of each seat cushion.
    """
    arm: SofaProfile = field(
        default_factory=lambda: SofaProfile(
            points=[
                SofaProfilePoint(depth=-0.47, height=0.10),
                SofaProfilePoint(depth=-0.47, height=0.59),
                SofaProfilePoint(depth=-0.455, height=0.64),
                SofaProfilePoint(depth=-0.42, height=0.665),
                SofaProfilePoint(depth=-0.30, height=0.670),
                SofaProfilePoint(depth=0.20, height=0.675),
                SofaProfilePoint(depth=0.40, height=0.660),
                SofaProfilePoint(depth=0.47, height=0.62),
                SofaProfilePoint(depth=0.47, height=0.06),
                SofaProfilePoint(depth=-0.43, height=0.06),
            ]
        )
    )
    """
    Armrest silhouette below the adjacent island worktop.
    """
    left_back: SofaProfile = field(
        default_factory=lambda: SofaProfile(
            points=[
                SofaProfilePoint(depth=0.12, height=0.40),
                SofaProfilePoint(depth=0.092, height=0.50),
                SofaProfilePoint(depth=0.093, height=0.55),
                SofaProfilePoint(depth=0.108, height=0.60),
                SofaProfilePoint(depth=0.130, height=0.65),
                SofaProfilePoint(depth=0.149, height=0.70),
                SofaProfilePoint(depth=0.168, height=0.75),
                SofaProfilePoint(depth=0.197, height=0.80),
                SofaProfilePoint(depth=0.230, height=0.83),
                SofaProfilePoint(depth=0.270, height=0.842),
                SofaProfilePoint(depth=0.300, height=0.838),
                SofaProfilePoint(depth=0.335, height=0.82),
                SofaProfilePoint(depth=0.350, height=0.78),
                SofaProfilePoint(depth=0.385, height=0.65),
                SofaProfilePoint(depth=0.425, height=0.28),
            ]
        )
    )
    """
    Higher back cushion over the negative-width seating half.
    """
    right_back: SofaProfile = field(
        default_factory=lambda: SofaProfile(
            points=[
                SofaProfilePoint(depth=0.077, height=0.40),
                SofaProfilePoint(depth=0.080, height=0.50),
                SofaProfilePoint(depth=0.090, height=0.55),
                SofaProfilePoint(depth=0.111, height=0.60),
                SofaProfilePoint(depth=0.136, height=0.65),
                SofaProfilePoint(depth=0.168, height=0.70),
                SofaProfilePoint(depth=0.220, height=0.75),
                SofaProfilePoint(depth=0.280, height=0.79),
                SofaProfilePoint(depth=0.320, height=0.806),
                SofaProfilePoint(depth=0.345, height=0.80),
                SofaProfilePoint(depth=0.370, height=0.76),
                SofaProfilePoint(depth=0.400, height=0.65),
                SofaProfilePoint(depth=0.425, height=0.28),
            ]
        )
    )
    """
    Lower, more reclined back cushion over the positive-width seating half.
    """

    def create_in_world(
        self, *, world: World, root_T_sofa: HomogeneousTransformationMatrix3Dimensional
    ) -> Sofa:
        """
        Add a semantic sofa with a watertight upholstery envelope and seat support.
        """
        base = trimesh.creation.box(extents=(self.depth, self.width, self.base_height))
        base.apply_translation((0, 0, self.base_height / 2 - self.origin_height))
        meshes = [base]
        inner_width = self.width / 2 - self.arm_width
        backing = trimesh.creation.box(
            extents=(
                self.depth / 2 - self.back_support_front,
                2 * inner_width,
                self.back_support_height - self.base_height,
            )
        )
        backing.apply_translation(
            (
                (self.depth / 2 + self.back_support_front) / 2,
                0,
                (self.back_support_height + self.base_height) / 2 - self.origin_height,
            )
        )
        meshes.append(backing)
        for minimum, maximum in (
            (-self.width / 2, -inner_width),
            (inner_width, self.width / 2),
        ):
            meshes.append(
                self.arm.create_mesh(
                    minimum_width=minimum,
                    maximum_width=maximum,
                    origin_height=self.origin_height,
                )
            )
        for minimum, maximum, back in (
            (-inner_width, -self.cushion_gap / 2, self.left_back),
            (self.cushion_gap / 2, inner_width, self.right_back),
        ):
            meshes.append(
                self.seat.create_mesh(
                    minimum_width=minimum,
                    maximum_width=maximum,
                    origin_height=self.origin_height,
                )
            )
            meshes.append(
                back.create_mesh(
                    minimum_width=minimum,
                    maximum_width=maximum,
                    origin_height=self.origin_height,
                )
            )
        envelope = trimesh.boolean.union(meshes, engine="manifold")
        shape = Mesh.from_trimesh(
            mesh=envelope,
            directory=self.geometry_directory,
        )
        shape.color = NamedColor.BEIGE.color
        seat_surface = RegionSpecification.box(
            name="sofa_seat_surface",
            scale=Scale(
                x=self.seat_surface_depth,
                y=2 * (inner_width - self.seat_surface_width_margin),
                z=self.seat_surface_thickness,
            ),
            parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=self.seat_surface_center_depth,
                z=self.seat_surface_height - self.origin_height,
                pitch=np.arctan(self.seat_surface_slope),
            ),
        )
        specification = SemanticAnnotationWithRootSpecification(
            name="sofa",
            semantic_annotation_type=Sofa,
            root_specification=BodySpecification(
                name=None,
                shapes=ShapeCollection(shapes=[shape]),
                child_specifications=[seat_surface],
            ),
        )
        sofa = specification.spawn(world=world, parent_T_self=root_T_sofa)
        sofa.add_supporting_surface(
            region=cast(
                Region,
                world.get_kinematic_structure_entity_by_name(name=seat_surface.name),
            )
        )
        return sofa


# %% Measured kitchen geometry
@dataclass(kw_only=True)
class KitchenMeasurements:
    """
    Kitchen dimensions and placements in the registered model root frame.
    """

    wall_interior_y: float = -2.480
    """
    Observed interior plane behind the kitchen run in metres.
    """
    refrigerator_wall_interior_x: float = 0.0315
    """
    Observed interior plane beside the refrigerator in metres.
    """
    refrigerator_return_interior_y: float = -1.4812
    """
    Observed kitchen-facing plane of the short wall return in metres.
    """
    refrigerator_wall_thickness: float = 0.05
    """
    Nominal thickness of the refrigerator-side wall and return in metres.
    """
    refrigerator_return_left_x: float = -0.29
    """
    Nominal return endpoint toward the adjacent wall along root X in metres.
    """
    refrigerator_depth: float = 0.581
    """
    Refrigerator corpus depth under the flush-back constraint in metres.
    """
    counter_cabinet_depth: float = 0.586
    """
    Counter corpus depth under the flush-back constraint in metres.
    """
    counter_worktop_depth: float = 0.590
    """
    Worktop depth between the wall and observed front edge in metres.
    """
    oven_tower_depth: float = 0.599
    """
    Oven tower depth under the flush-back constraint in metres.
    """
    oven_left_drawer_outward_offset: float = 0.010
    """
    Left oven-side drawer mounting correction toward the room in metres.
    """
    oven_right_drawer_outward_offset: float = 0.012
    """
    Right oven-side drawer mounting correction toward the room in metres.
    """
    island_center_x: float = 3.52835439
    """
    Measured island corpus centre along root X in metres.
    """
    island_center_y: float = 0.46312429
    """
    Measured island corpus centre along root Y in metres.
    """
    island_yaw: float = np.pi / 2 + np.radians(0.3315143615)
    """
    Measured island orientation about the root vertical axis in radians.
    """
    sofa_center_x: float = 3.70718969
    """
    Fitted sofa centre along root X in metres.
    """
    sofa_center_y: float = 1.23349163
    """
    Fitted sofa centre along root Y under the island-clearance constraint in metres.
    """
    sofa_yaw: float = 4.719151098618833
    """
    Fitted sofa orientation about the root vertical axis in radians.
    """
    window_wall: KitchenWindowWall = field(default_factory=KitchenWindowWall)
    """
    Observed oven-side wall recesses and surface-mounted features.
    """
    sofa_shape: KitchenSofa = field(default_factory=KitchenSofa)
    """
    Observed seat, backrest and armrest surfaces of the sofa.
    """


# %% Environment construction
@dataclass(kw_only=True)
class KitchenEnvironment(WorldSource):
    """
    The kitchen together with its neighbouring rooms: their walls, the furniture and the
    rooms' floor areas.
    """

    measurements: KitchenMeasurements = field(default_factory=KitchenMeasurements)
    """
    Observed kitchen geometry with the existing flush-back construction constraint.
    """

    def create_world(self) -> World:
        world = World.create_with_root_body(root_body_name="root")

        self._build_environment_walls(world=world)
        self._build_environment_furniture(world=world)
        self._build_environment_rooms(world=world)

        return world

    @staticmethod
    def _door_hinge_specification(
        *,
        axis: Vector3Dimensional,
        hinge_T_door: HomogeneousTransformationMatrix3Dimensional,
        lower_angle: float = 0.0,
        upper_angle: float = np.pi / 2,
    ) -> ScrewAxisConnectionSpecification:
        """
        Specify a hinge that swings a door about the axis between the two angles.

        :param axis: The axis the door swings about, in the hinge frame.
        :param hinge_T_door: The pose of the door's centre relative to its hinge.
        :param lower_angle: The angle the door can close to, in rad.
        :param upper_angle: The angle the door can open to, in rad.
        """
        return ScrewAxisConnectionSpecification(
            screw_axis=ScrewAxisConnection.create_revolute_screw_axis(axis=axis),
            dof_limits=DegreeOfFreedomLimits.from_position_range_and_speed(
                lower_position=lower_angle,
                upper_position=upper_angle,
                maximum_speed=MaximumSpeed.HINGED_DOOR.value,
            ),
            connection_T_child=hinge_T_door,
        )

    @staticmethod
    def _drawer_slide_specification(
        *, travel: float
    ) -> ScrewAxisConnectionSpecification:
        """
        Specify a slide that pulls a drawer out of the front of its cabinet.

        :param travel: How far the drawer can be pulled out, in m.
        """
        return ScrewAxisConnectionSpecification(
            screw_axis=ScrewAxisConnection.create_prismatic_screw_axis(
                axis=Vector3Dimensional.NEGATIVE_X()
            ),
            dof_limits=DegreeOfFreedomLimits.from_position_range_and_speed(
                lower_position=0.0,
                upper_position=travel,
                maximum_speed=MaximumSpeed.DRAWER.value,
            ),
        )

    def _build_environment_walls(self, *, world: World) -> None:
        """
        Builds and configures the environment walls for a given world.
        """
        root = world.root

        north_west_wall = Cylinder(width=1.53, height=3.00)
        shape_geometry = ShapeCollection(shapes=[north_west_wall])
        north_west_wall_body = Body(
            name=PrefixedName(name="north_west_wall_body"),
            collision=shape_geometry,
            visual=shape_geometry,
        )

        root_C_north_west_wall = FixedConnection(
            parent=root,
            child=north_west_wall_body,
            parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=4.924, y=6.295, z=1.50
            ),
        )

        with world.modify_world():
            refrigerator_wall_start_y = self.measurements.wall_interior_y - 0.025
            refrigerator_wall_length = (
                self.measurements.refrigerator_return_interior_y
                - refrigerator_wall_start_y
            )
            south_wall1 = Wall.create_with_new_body_in_world(
                world=world,
                name="south_wall1",
                world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=self.measurements.refrigerator_wall_interior_x
                    - self.measurements.refrigerator_wall_thickness / 2,
                    y=refrigerator_wall_start_y + refrigerator_wall_length / 2,
                ),
                scale=Scale(
                    x=self.measurements.refrigerator_wall_thickness,
                    y=refrigerator_wall_length,
                    z=3.00,
                ),
            )

            south_wall2 = Wall.create_with_new_body_in_world(
                world=world,
                name="south_wall2",
                world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=(
                        self.measurements.refrigerator_return_left_x
                        + self.measurements.refrigerator_wall_interior_x
                    )
                    / 2,
                    y=self.measurements.refrigerator_return_interior_y
                    + self.measurements.refrigerator_wall_thickness / 2,
                    yaw=np.pi / 2,
                ),
                scale=Scale(
                    x=self.measurements.refrigerator_wall_thickness,
                    y=self.measurements.refrigerator_wall_interior_x
                    - self.measurements.refrigerator_return_left_x,
                    z=3.00,
                ),
            )

            south_wall3 = Wall.create_with_new_body_in_world(
                world=world,
                name="south_wall3",
                world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=-0.29, y=-0.9925
                ),
                scale=Scale(x=0.05, y=1.085, z=1.00),
            )

            south_wall4 = Wall.create_with_new_body_in_world(
                world=world,
                name="south_wall4",
                world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=-0.145, y=-0.45, yaw=np.pi / 2
                ),
                scale=Scale(x=0.05, y=0.29, z=1.00),
            )

            south_wall5 = Wall.create_with_new_body_in_world(
                world=world,
                name="south_wall5",
                world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=-0.145, y=0.45, yaw=np.pi / 2
                ),
                scale=Scale(x=0.05, y=0.29, z=1.00),
            )

            south_wall6 = Wall.create_with_new_body_in_world(
                world=world,
                name="south_wall6",
                world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=-0.29025, y=1.80
                ),
                scale=Scale(x=0.05, y=2.75, z=1.00),
            )

            south_wall7 = Wall.create_with_new_body_in_world(
                world=world,
                name="south_wall7",
                world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=-0.29025, y=5.16
                ),
                scale=Scale(x=0.05, y=2.27, z=1.00),
            )

            east_wall = Wall.create_with_new_body_in_world(
                world=world,
                name="east_wall",
                world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=self.measurements.window_wall.interior_x / 2,
                    y=self.measurements.wall_interior_y - 0.025,
                    yaw=np.pi / 2,
                ),
                scale=Scale(x=0.05, y=self.measurements.window_wall.interior_x, z=3.00),
            )

            middle_wall = Wall.create_with_new_body_in_world(
                world=world,
                name="middle_wall",
                world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=2.20975, y=5.00
                ),
                scale=Scale(x=0.05, y=2.67, z=1.00),
            )

            west_wall = Wall.create_with_new_body_in_world(
                world=world,
                name="west_wall",
                world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=1.9345, y=6.32, yaw=np.pi / 2
                ),
                scale=Scale(x=0.05, y=4.449, z=3.00),
            )

            self.measurements.window_wall.create_in_world(world=world)

            world.add_connection(connection=root_C_north_west_wall)

    def _build_environment_furniture(self, *, world: World) -> None:
        """
        Adds furniture items and room layouts to the scene graph.
        """
        standard_handle_depth = 0.068
        standard_handle_width = 0.015

        with world.modify_world():
            # %% Trash can
            trash_can = TrashCan.get_annotation_specification(
                name="trash_can",
                root_specification=TrashCan.get_default_root_kinematic_structure_entity_specification(
                    scale=Scale(x=0.30, y=0.30, z=0.40), wall_thickness=0.02
                ),
            ).spawn(
                world=world,
                parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=0.416, y=5.5, z=0.2
                ),
            )
            for shape in trash_can.root.visual.shapes:
                shape.color = NamedColor.GRAY.color

            # %% Refrigerator
            fridge_length, fridge_width = self.measurements.refrigerator_depth, 0.60
            fridge_front_width = 0.595
            fridge_drawer_floor_gap = 0.145
            fridge_drawer_height = 0.354
            fridge_drawer_door_gap = 0.003
            fridge_door_height = 0.965
            fridge_door_top_gap = 0.008
            fridge_top_plate_height = 0.025
            fridge_top_gap_facing_setback = 0.023
            fridge_base_facing_setback = 0.07
            fridge_base_facing_thickness = 0.02
            fridge_height = (
                fridge_drawer_floor_gap
                + fridge_drawer_height
                + fridge_drawer_door_gap
                + fridge_door_height
                + fridge_door_top_gap
                + fridge_top_plate_height
            )
            south_wall_inner_surface_x = 0.025
            fridge_wall_gap = 0.478
            fridge_counter_boundary_x = (
                south_wall_inner_surface_x + fridge_wall_gap + fridge_width
            )
            fridge_center_x = fridge_counter_boundary_x - fridge_width / 2
            fridge_pose = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=fridge_center_x,
                y=self.measurements.wall_interior_y + fridge_length / 2,
                z=fridge_height / 2,
                yaw=-np.pi / 2,
            )

            refrigerator = Fridge.get_annotation_specification(
                name="refrigerator",
                root_specification=Fridge.get_default_root_kinematic_structure_entity_specification(
                    scale=Scale(x=fridge_length, y=fridge_width, z=fridge_height),
                    wall_thickness=0.02,
                ),
            ).spawn(world=world, parent_T_self=fridge_pose)
            for shape in refrigerator.root.visual.shapes:
                shape.color = NamedColor.GRAY.color

            door_thickness = 0.02
            fridge_top_plate = WallPanel.create_with_new_body_in_world(
                world=world,
                name="fridge_top_plate",
                world_root_T_self=fridge_pose
                @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=-fridge_length / 2,
                    z=fridge_height / 2 - fridge_top_plate_height / 2,
                ),
                scale=Scale(
                    x=door_thickness,
                    y=fridge_width,
                    z=fridge_top_plate_height,
                ),
            )
            for shape in fridge_top_plate.root.visual.shapes:
                shape.color = NamedColor.GRAY.color
            refrigerator.add_object(stored_object=fridge_top_plate)

            fridge_top_gap_facing = WallPanel.create_with_new_body_in_world(
                world=world,
                name="fridge_top_gap_facing",
                world_root_T_self=fridge_pose
                @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=-fridge_length / 2 + fridge_top_gap_facing_setback,
                    z=(
                        fridge_height / 2
                        - fridge_top_plate_height
                        - fridge_door_top_gap / 2
                    ),
                ),
                scale=Scale(
                    x=door_thickness,
                    y=fridge_width,
                    z=fridge_door_top_gap,
                ),
            )
            for shape in fridge_top_gap_facing.root.visual.shapes:
                shape.color = NamedColor.GRAY.color
            refrigerator.add_object(stored_object=fridge_top_gap_facing)

            hinge_local_pose = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=-fridge_length / 2,
                y=-fridge_front_width / 2,
                z=(
                    -fridge_height / 2
                    + fridge_drawer_floor_gap
                    + fridge_drawer_height
                    + fridge_drawer_door_gap
                    + fridge_door_height / 2
                ),
            )
            hinge_world_pose = fridge_pose @ hinge_local_pose
            hinge_T_fridge_door = (
                HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    y=fridge_front_width / 2
                )
            )

            fridge_door = Door.create_with_new_body_in_world(
                world=world,
                name="fridge_door",
                world_root_T_self=hinge_world_pose @ hinge_T_fridge_door,
                parent_connection_specification=self._door_hinge_specification(
                    axis=Vector3Dimensional.Z(), hinge_T_door=hinge_T_fridge_door
                ),
                scale=Scale(
                    x=door_thickness,
                    y=fridge_front_width,
                    z=fridge_door_height,
                ),
            )
            for shape in fridge_door.root.visual.shapes:
                shape.color = NamedColor.WHITE.color
            refrigerator.add(part=fridge_door)

            drawer_depth = 0.5
            drawer_world_pose = (
                fridge_pose
                @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=(-fridge_length / 2 - door_thickness / 2 + drawer_depth / 2),
                    z=(
                        -fridge_height / 2
                        + fridge_drawer_floor_gap
                        + fridge_drawer_height / 2
                    ),
                )
            )
            fridge_drawer = Drawer.create_with_new_body_in_world(
                world=world,
                name="fridge_drawer",
                world_root_T_self=drawer_world_pose,
                parent_connection_specification=self._drawer_slide_specification(
                    travel=0.5
                ),
                scale=Scale(
                    x=drawer_depth,
                    y=fridge_front_width,
                    z=fridge_drawer_height,
                ),
            )

            for shape in fridge_drawer.root.visual.shapes:
                shape.color = NamedColor.WHITE.color
            refrigerator.add(part=fridge_drawer)

            fridge_base_facing = WallPanel.create_with_new_body_in_world(
                world=world,
                name="fridge_base_facing",
                world_root_T_self=drawer_world_pose
                @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=(
                        -drawer_depth / 2
                        + fridge_base_facing_setback
                        + fridge_base_facing_thickness / 2
                    ),
                    z=(-fridge_drawer_height / 2 - fridge_drawer_floor_gap / 2),
                ),
                scale=Scale(
                    x=fridge_base_facing_thickness,
                    y=fridge_width,
                    z=fridge_drawer_floor_gap,
                ),
            )
            for shape in fridge_base_facing.root.visual.shapes:
                shape.color = NamedColor.GRAY.color
            refrigerator.add_object(stored_object=fridge_base_facing)

            fridge_door_handle_length = 0.855
            door_handle_world_pose = (
                hinge_world_pose
                @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=-door_thickness / 2,
                    y=fridge_front_width - 0.041,
                )
            )
            fridge_door_handle = Handle.get_annotation_specification(
                name="fridge_door_handle",
                root_specification=Handle.get_default_root_kinematic_structure_entity_specification(
                    scale=Scale(
                        x=standard_handle_depth,
                        y=standard_handle_width,
                        z=fridge_door_handle_length,
                    ),
                    thickness=standard_handle_width,
                ),
            ).spawn(
                world=world,
                parent_T_self=door_handle_world_pose,
            )
            for shape in fridge_door_handle.root.visual.shapes:
                shape.color = NamedColor.GRAY.color
            fridge_door.add(part=fridge_door_handle)

            drawer_handle_world_pose = (
                drawer_world_pose
                @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=-drawer_depth / 2,
                    z=fridge_drawer_height / 2 - 0.044,
                    roll=np.pi / 2,
                )
            )
            fridge_drawer_handle = Handle.get_annotation_specification(
                name="fridge_drawer_handle",
                root_specification=Handle.get_default_root_kinematic_structure_entity_specification(
                    scale=Scale(
                        x=standard_handle_depth,
                        y=standard_handle_width,
                        z=0.5,
                    ),
                    thickness=standard_handle_width,
                ),
            ).spawn(
                world=world,
                parent_T_self=drawer_handle_world_pose,
            )
            for shape in fridge_drawer_handle.root.visual.shapes:
                shape.color = NamedColor.GRAY.color
            fridge_drawer.add(part=fridge_drawer_handle)

            # %% Kitchen counter
            counter_top_length = 2.044
            counter_top_depth = self.measurements.counter_worktop_depth
            counter_cabinet_depth = self.measurements.counter_cabinet_depth
            counter_top_surface_height = 0.85
            counter_top_thickness = 0.026
            counter_base_facing_height = 0.099
            counter_base_facing_setback = 0.07
            counter_cabinet_height = (
                counter_top_surface_height
                - counter_top_thickness
                - counter_base_facing_height
            )
            counter_top_center_x = fridge_counter_boundary_x + counter_top_length / 2
            root_T_counter_cabinets = (
                HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=counter_top_center_x,
                    y=self.measurements.wall_interior_y + counter_cabinet_depth / 2,
                    z=counter_base_facing_height + counter_cabinet_height / 2,
                    yaw=-np.pi / 2,
                )
            )
            root_T_counter_top = (
                HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=counter_top_center_x,
                    y=self.measurements.wall_interior_y + counter_top_depth / 2,
                    z=counter_top_surface_height - counter_top_thickness / 2,
                    yaw=-np.pi / 2,
                )
            )

            counter_top = CounterTop.create_with_new_body_in_world(
                world=world,
                name="counter_top",
                world_root_T_self=root_T_counter_top,
                scale=Scale(
                    x=counter_top_depth,
                    y=counter_top_length,
                    z=counter_top_thickness,
                ),
            )
            for shape in counter_top.root.visual.shapes:
                shape.color = NamedColor.BEIGE.color

            counter_base_facing = WallPanel.create_with_new_body_in_world(
                world=world,
                name="counter_base_facing",
                world_root_T_self=root_T_counter_cabinets
                @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=-counter_cabinet_depth / 2 + counter_base_facing_setback,
                    z=-counter_cabinet_height / 2 - counter_base_facing_height / 2,
                ),
                scale=Scale(
                    x=0.02,
                    y=counter_top_length,
                    z=counter_base_facing_height,
                ),
            )
            for shape in counter_base_facing.root.visual.shapes:
                shape.color = NamedColor.GRAY.color
            counter_top.add_object(stored_object=counter_base_facing)

            sink_width, sink_depth, sink_fridge_gap = 0.86, 0.50, 0.115
            counter_top_sink_y = (
                fridge_center_x
                + fridge_width / 2
                + sink_fridge_gap
                + sink_width / 2
                - counter_top_center_x
            )
            sink = Sink.create_with_new_body_in_world(
                world=world,
                name="sink",
                world_root_T_self=root_T_counter_top
                @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    y=counter_top_sink_y, z=counter_top_thickness / 2 + 0.005
                ),
                scale=Scale(x=sink_depth, y=sink_width, z=0.005),
            )
            for shape in sink.root.visual.shapes:
                shape.color = NamedColor.BLACK.color
            counter_top.add(part=sink)

            module_1_width, module_2_width = 0.60, 0.60
            module_3_width = counter_top_length - module_1_width - module_2_width
            module_3_handle_length = 0.705
            module_1_front_width = 0.595
            module_1_face_plate_height = 0.143
            module_1_door_thickness = 0.02
            module_1_door_gap = 0.005
            module_1_door_height = (
                counter_cabinet_height - module_1_face_plate_height - module_1_door_gap
            )
            module_1_door_center_height = (
                module_1_door_height - counter_cabinet_height
            ) / 2
            module_1_handle_width = standard_handle_width
            module_1_handle_top_inset = 0.044
            module_2_door_gap = 0.005
            module_2_door_height = counter_cabinet_height - module_2_door_gap

            # Module 1: Cabinet
            module_1_pose = (
                root_T_counter_cabinets
                @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    y=-counter_top_length / 2 + module_1_width / 2
                )
            )
            module_1_cabinet = Cabinet.get_annotation_specification(
                name="module_1_cabinet",
                root_specification=Cabinet.get_default_root_kinematic_structure_entity_specification(
                    scale=Scale(
                        x=counter_cabinet_depth,
                        y=module_1_width,
                        z=counter_cabinet_height,
                    ),
                    wall_thickness=0.02,
                ),
            ).spawn(world=world, parent_T_self=module_1_pose)
            for shape in module_1_cabinet.root.visual.shapes:
                shape.color = NamedColor.GRAY.color

            module_1_face_plate = WallPanel.create_with_new_body_in_world(
                world=world,
                name="module_1_face_plate",
                world_root_T_self=module_1_pose
                @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=-counter_cabinet_depth / 2 + module_1_door_thickness / 2,
                    z=(counter_cabinet_height - module_1_face_plate_height) / 2,
                ),
                scale=Scale(
                    x=module_1_door_thickness,
                    y=module_1_front_width,
                    z=module_1_face_plate_height,
                ),
            )
            for shape in module_1_face_plate.root.visual.shapes:
                shape.color = NamedColor.WHITE.color

            module_1_hinge_world_pose = (
                module_1_pose
                @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=-counter_cabinet_depth / 2 + module_1_door_thickness / 2,
                    y=-module_1_front_width / 2,
                    z=module_1_door_center_height,
                )
            )
            hinge_T_module_1_door = (
                HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    y=module_1_front_width / 2
                )
            )
            module_1_door = Door.create_with_new_body_in_world(
                world=world,
                name="module_1_door",
                world_root_T_self=module_1_hinge_world_pose @ hinge_T_module_1_door,
                parent_connection_specification=self._door_hinge_specification(
                    axis=Vector3Dimensional.Z(), hinge_T_door=hinge_T_module_1_door
                ),
                scale=Scale(
                    x=module_1_door_thickness,
                    y=module_1_front_width,
                    z=module_1_door_height,
                ),
            )
            for shape in module_1_door.root.visual.shapes:
                shape.color = NamedColor.WHITE.color
            module_1_cabinet.add(part=module_1_door)

            module_1_handle = Handle.get_annotation_specification(
                name="module_1_handle",
                root_specification=Handle.get_default_root_kinematic_structure_entity_specification(
                    scale=Scale(
                        x=standard_handle_depth,
                        y=module_1_handle_width,
                        z=module_1_front_width - 0.06,
                    ),
                    thickness=standard_handle_width,
                ),
            ).spawn(
                world=world,
                parent_T_self=module_1_hinge_world_pose
                @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=-module_1_door_thickness / 2,
                    y=module_1_front_width / 2,
                    z=(
                        module_1_door_height / 2
                        - module_1_handle_top_inset
                        - module_1_handle_width / 2
                    ),
                    roll=np.pi / 2,
                ),
            )
            for shape in module_1_handle.root.visual.shapes:
                shape.color = NamedColor.GRAY.color
            module_1_door.add(part=module_1_handle)

            # Module 2: Dishwasher
            module_2_door_thickness = 0.02
            module_2_pose = (
                root_T_counter_cabinets
                @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    y=-counter_top_length / 2 + module_1_width + module_2_width / 2
                )
            )
            dishwasher = Dishwasher.get_annotation_specification(
                name="dishwasher",
                root_specification=Dishwasher.get_default_root_kinematic_structure_entity_specification(
                    scale=Scale(
                        x=counter_cabinet_depth,
                        y=module_2_width,
                        z=counter_cabinet_height,
                    ),
                    wall_thickness=0.02,
                ),
            ).spawn(world=world, parent_T_self=module_2_pose)
            for shape in dishwasher.root.visual.shapes:
                shape.color = NamedColor.GRAY.color

            module_2_hinge_world_pose = (
                module_2_pose
                @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=-counter_cabinet_depth / 2 + module_2_door_thickness / 2,
                    z=-counter_cabinet_height / 2,
                )
            )
            hinge_T_module_2_door = (
                HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    z=module_2_door_height / 2
                )
            )
            module_2_door = Door.create_with_new_body_in_world(
                world=world,
                name="dishwasher_door",
                world_root_T_self=module_2_hinge_world_pose @ hinge_T_module_2_door,
                parent_connection_specification=self._door_hinge_specification(
                    axis=Vector3Dimensional.NEGATIVE_Y(),
                    hinge_T_door=hinge_T_module_2_door,
                ),
                scale=Scale(
                    x=module_2_door_thickness,
                    y=module_2_width,
                    z=module_2_door_height,
                ),
            )
            for shape in module_2_door.root.visual.shapes:
                shape.color = NamedColor.WHITE.color
            dishwasher.add(part=module_2_door)

            module_2_handle = Handle.get_annotation_specification(
                name="dishwasher_handle",
                root_specification=Handle.get_default_root_kinematic_structure_entity_specification(
                    scale=Scale(
                        x=standard_handle_depth,
                        y=standard_handle_width,
                        z=module_2_width - 0.06,
                    ),
                    thickness=standard_handle_width,
                ),
            ).spawn(
                world=world,
                parent_T_self=module_2_hinge_world_pose
                @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=-module_2_door_thickness / 2,
                    z=module_2_door_height - 0.03,
                    roll=np.pi / 2,
                ),
            )
            for shape in module_2_handle.root.visual.shapes:
                shape.color = NamedColor.GRAY.color
            module_2_door.add(part=module_2_handle)

            # Module 3: Cabinet with Drawers
            module_3_pose = (
                root_T_counter_cabinets
                @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    y=counter_top_length / 2 - module_3_width / 2
                )
            )
            module_3_cabinet = Cabinet.get_annotation_specification(
                name="module_3_cabinet",
                root_specification=Cabinet.get_default_root_kinematic_structure_entity_specification(
                    scale=Scale(
                        x=counter_cabinet_depth,
                        y=module_3_width,
                        z=counter_cabinet_height,
                    ),
                    wall_thickness=0.02,
                ),
            ).spawn(world=world, parent_T_self=module_3_pose)
            for shape in module_3_cabinet.root.visual.shapes:
                shape.color = NamedColor.GRAY.color
            counter_top.add_object(stored_object=module_3_cabinet)

            drawer_heights = [
                counter_cabinet_height * 0.4,
                counter_cabinet_height * 0.4,
                counter_cabinet_height * 0.2,
            ]
            drawer_face_heights = [0.287, 0.287, 0.143]
            module_3_drawer_depth = 0.30
            drawer_bottom_height = -counter_cabinet_height / 2
            for drawer_index, (height, face_height) in enumerate(
                zip(drawer_heights, drawer_face_heights)
            ):
                drawer_center_height = drawer_bottom_height + height / 2
                drawer_pose = (
                    module_3_pose
                    @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        x=-counter_cabinet_depth / 2 + module_3_drawer_depth / 2,
                        z=drawer_center_height,
                    )
                )
                drawer = Drawer.create_with_new_body_in_world(
                    world=world,
                    name=f"counter_drawer_{drawer_index}",
                    world_root_T_self=drawer_pose,
                    parent_connection_specification=self._drawer_slide_specification(
                        travel=0.25
                    ),
                    scale=Scale(
                        x=module_3_drawer_depth,
                        y=module_3_width - 0.04,
                        z=face_height,
                    ),
                )

                for shape in drawer.root.visual.shapes:
                    shape.color = NamedColor.WHITE.color
                module_3_cabinet.add(part=drawer)

                handle_pose = (
                    drawer_pose
                    @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        x=-module_3_drawer_depth / 2,
                        z=face_height / 2 - (0.049, 0.050, 0.054)[drawer_index],
                        roll=np.pi / 2,
                    )
                )
                handle = Handle.get_annotation_specification(
                    name=f"counter_drawer_{drawer_index}_handle",
                    root_specification=Handle.get_default_root_kinematic_structure_entity_specification(
                        scale=Scale(
                            x=standard_handle_depth,
                            y=standard_handle_width,
                            z=module_3_handle_length,
                        ),
                        thickness=standard_handle_width,
                    ),
                ).spawn(world=world, parent_T_self=handle_pose)
                for shape in handle.root.visual.shapes:
                    shape.color = NamedColor.GRAY.color
                drawer.add(part=handle)
                drawer_bottom_height += height

            # %% Oven tower
            oven_width, oven_depth = 1.20, self.measurements.oven_tower_depth
            oven_base_facing_height = 0.145
            oven_side_drawer_height = 1.324
            oven_side_drawer_top_gap = 0.008
            oven_top_plate_height = 0.025
            oven_top_gap_facing_setback = 0.023
            oven_height = (
                oven_base_facing_height
                + oven_side_drawer_height
                + oven_side_drawer_top_gap
                + oven_top_plate_height
            )
            counter_tower_gap = 0.001
            tower_center_x = (
                fridge_counter_boundary_x
                + counter_top_length
                + counter_tower_gap
                + oven_width / 2
            )
            tower_pose = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=tower_center_x,
                y=self.measurements.wall_interior_y + oven_depth / 2,
                z=oven_height / 2,
                yaw=-np.pi / 2,
            )
            tower = Cupboard.get_annotation_specification(
                name="oven_tower",
                root_specification=Cupboard.get_default_root_kinematic_structure_entity_specification(
                    scale=Scale(x=oven_depth, y=oven_width, z=oven_height),
                    wall_thickness=0.02,
                ),
            ).spawn(world=world, parent_T_self=tower_pose)
            for shape in tower.root.visual.shapes:
                shape.color = NamedColor.GRAY.color

            center_width, side_width = 0.60, 0.30
            side_drawer_width = 0.294
            center_front_width = 0.595
            center_door_thickness = 0.02
            center_handle_length = 0.505
            center_drawer_depth = 0.30
            center_cabinet_door_height = 0.577
            center_cabinet_drawer_gap = 0.002
            center_drawer_height = 0.143
            center_oven_height = (
                oven_side_drawer_height
                - center_cabinet_door_height
                - center_cabinet_drawer_gap
                - center_drawer_height
            )
            oven_panel_thickness = 0.02
            oven_base_facing_setback = 0.07

            oven_base_facing = WallPanel.create_with_new_body_in_world(
                world=world,
                name="oven_base_facing",
                world_root_T_self=tower_pose
                @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=(
                        -oven_depth / 2
                        + oven_base_facing_setback
                        + oven_panel_thickness / 2
                    ),
                    z=-oven_height / 2 + oven_base_facing_height / 2,
                ),
                scale=Scale(
                    x=oven_panel_thickness,
                    y=oven_width,
                    z=oven_base_facing_height,
                ),
            )
            for shape in oven_base_facing.root.visual.shapes:
                shape.color = NamedColor.GRAY.color
            tower.add_object(stored_object=oven_base_facing)

            oven_top_plate = WallPanel.create_with_new_body_in_world(
                world=world,
                name="oven_top_plate",
                world_root_T_self=tower_pose
                @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=-oven_depth / 2,
                    z=oven_height / 2 - oven_top_plate_height / 2,
                ),
                scale=Scale(
                    x=oven_panel_thickness,
                    y=oven_width,
                    z=oven_top_plate_height,
                ),
            )
            for shape in oven_top_plate.root.visual.shapes:
                shape.color = NamedColor.GRAY.color
            tower.add_object(stored_object=oven_top_plate)

            oven_top_gap_facing = WallPanel.create_with_new_body_in_world(
                world=world,
                name="oven_top_gap_facing",
                world_root_T_self=tower_pose
                @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=-oven_depth / 2 + oven_top_gap_facing_setback,
                    z=(
                        oven_height / 2
                        - oven_top_plate_height
                        - oven_side_drawer_top_gap / 2
                    ),
                ),
                scale=Scale(
                    x=oven_panel_thickness,
                    y=oven_width,
                    z=oven_side_drawer_top_gap,
                ),
            )
            for shape in oven_top_gap_facing.root.visual.shapes:
                shape.color = NamedColor.GRAY.color
            tower.add_object(stored_object=oven_top_gap_facing)

            # Side Drawers
            for side in [-1, 1]:
                side_name = "left" if side == -1 else "right"
                side_drawer_pose = (
                    tower_pose
                    @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        x=-(
                            self.measurements.oven_left_drawer_outward_offset
                            if side == -1
                            else self.measurements.oven_right_drawer_outward_offset
                        ),
                        y=side * (center_width / 2 + side_width / 2),
                        z=(
                            -oven_height / 2
                            + oven_base_facing_height
                            + oven_side_drawer_height / 2
                        ),
                    )
                )
                drawer = Drawer.create_with_new_body_in_world(
                    world=world,
                    name=f"oven_side_drawer_{side_name}",
                    world_root_T_self=side_drawer_pose,
                    parent_connection_specification=self._drawer_slide_specification(
                        travel=0.25
                    ),
                    scale=Scale(
                        x=oven_depth,
                        y=side_drawer_width,
                        z=oven_side_drawer_height,
                    ),
                )

                for shape in drawer.root.visual.shapes:
                    shape.color = NamedColor.WHITE.color
                tower.add(part=drawer)

                handle_pose = (
                    side_drawer_pose
                    @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        x=-oven_depth / 2,
                        y=0.008,
                    )
                )
                handle = Handle.get_annotation_specification(
                    name=f"oven_side_handle_{side_name}",
                    root_specification=Handle.get_default_root_kinematic_structure_entity_specification(
                        scale=Scale(
                            x=standard_handle_depth,
                            y=standard_handle_width,
                            z=oven_side_drawer_height - 0.08,
                        ),
                        thickness=standard_handle_width,
                    ),
                ).spawn(world=world, parent_T_self=handle_pose)
                for shape in handle.root.visual.shapes:
                    shape.color = NamedColor.GRAY.color
                drawer.add(part=handle)

            # Center: Bottom Cabinet
            cabinet_pose = (
                tower_pose
                @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    z=(
                        -oven_height / 2
                        + oven_base_facing_height
                        + center_cabinet_door_height / 2
                    )
                )
            )
            oven_cabinet_hinge_world_pose = (
                cabinet_pose
                @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=-oven_depth / 2, y=center_front_width / 2
                )
            )
            hinge_T_oven_cabinet_door = (
                HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    y=-center_front_width / 2
                )
            )
            oven_cabinet_door = Door.create_with_new_body_in_world(
                world=world,
                name="oven_cabinet_door",
                world_root_T_self=oven_cabinet_hinge_world_pose
                @ hinge_T_oven_cabinet_door,
                parent_connection_specification=self._door_hinge_specification(
                    axis=Vector3Dimensional.Z(), hinge_T_door=hinge_T_oven_cabinet_door
                ),
                scale=Scale(
                    x=center_door_thickness,
                    y=center_front_width,
                    z=center_cabinet_door_height,
                ),
            )
            for shape in oven_cabinet_door.root.visual.shapes:
                shape.color = NamedColor.WHITE.color
            tower.add(part=oven_cabinet_door)

            oven_cabinet_handle = Handle.get_annotation_specification(
                name="oven_cabinet_handle",
                root_specification=Handle.get_default_root_kinematic_structure_entity_specification(
                    scale=Scale(
                        x=standard_handle_depth,
                        y=standard_handle_width,
                        z=center_handle_length,
                    ),
                    thickness=standard_handle_width,
                ),
            ).spawn(
                world=world,
                parent_T_self=oven_cabinet_hinge_world_pose
                @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=-center_door_thickness / 2,
                    y=-center_front_width / 2,
                    z=center_cabinet_door_height / 2 - 0.048,
                    roll=np.pi / 2,
                ),
            )
            for shape in oven_cabinet_handle.root.visual.shapes:
                shape.color = NamedColor.GRAY.color
            oven_cabinet_door.add(part=oven_cabinet_handle)

            # Center: Middle Drawer
            drawer_pose = (
                tower_pose
                @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=(
                        -oven_depth / 2
                        - center_door_thickness / 2
                        + center_drawer_depth / 2
                    ),
                    z=(
                        -oven_height / 2
                        + oven_base_facing_height
                        + center_cabinet_door_height
                        + center_cabinet_drawer_gap
                        + center_drawer_height / 2
                    ),
                )
            )
            drawer = Drawer.create_with_new_body_in_world(
                world=world,
                name="oven_center_drawer",
                world_root_T_self=drawer_pose,
                parent_connection_specification=self._drawer_slide_specification(
                    travel=0.25
                ),
                scale=Scale(
                    x=center_drawer_depth,
                    y=center_front_width,
                    z=center_drawer_height,
                ),
            )

            for shape in drawer.root.visual.shapes:
                shape.color = NamedColor.WHITE.color
            tower.add(part=drawer)

            oven_center_drawer_handle = Handle.get_annotation_specification(
                name="oven_center_drawer_handle",
                root_specification=Handle.get_default_root_kinematic_structure_entity_specification(
                    scale=Scale(
                        x=standard_handle_depth,
                        y=standard_handle_width,
                        z=center_handle_length,
                    ),
                    thickness=standard_handle_width,
                ),
            ).spawn(
                world=world,
                parent_T_self=drawer_pose
                @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=-center_drawer_depth / 2,
                    z=center_drawer_height / 2 - 0.045,
                    roll=np.pi / 2,
                ),
            )
            for shape in oven_center_drawer_handle.root.visual.shapes:
                shape.color = NamedColor.GRAY.color
            drawer.add(part=oven_center_drawer_handle)

            # Center: Oven (Top)
            oven_pose = (
                tower_pose
                @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    z=(
                        -oven_height / 2
                        + oven_base_facing_height
                        + center_cabinet_door_height
                        + center_cabinet_drawer_gap
                        + center_drawer_height
                        + center_oven_height / 2
                    )
                )
            )
            oven = Oven.create_with_new_body_in_world(
                world=world,
                name="oven",
                world_root_T_self=oven_pose,
                scale=Scale(x=oven_depth, y=center_width, z=center_oven_height),
            )
            for shape in oven.root.visual.shapes:
                shape.color = NamedColor.GRAY.color
            tower.add_object(stored_object=oven)

            oven_hinge_world_pose = (
                oven_pose
                @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=-oven_depth / 2, z=-center_oven_height / 2
                )
            )
            hinge_T_oven_door = (
                HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    z=center_oven_height / 2
                )
            )
            oven_door = Door.create_with_new_body_in_world(
                world=world,
                name="oven_door",
                world_root_T_self=oven_hinge_world_pose @ hinge_T_oven_door,
                parent_connection_specification=self._door_hinge_specification(
                    axis=Vector3Dimensional.NEGATIVE_Y(), hinge_T_door=hinge_T_oven_door
                ),
                scale=Scale(x=0.02, y=center_width, z=center_oven_height),
            )
            for shape in oven_door.root.visual.shapes:
                shape.color = NamedColor.WHITE.color
            oven.add(part=oven_door)

            oven_handle_width = 0.025
            oven_handle_top_inset = 0.13  # Measured from the top edge of the oven.
            oven_handle = Handle.get_annotation_specification(
                name="oven_handle",
                root_specification=Handle.get_default_root_kinematic_structure_entity_specification(
                    scale=Scale(
                        x=0.04,
                        y=oven_handle_width,
                        z=center_handle_length,
                    ),
                    thickness=0.02,
                ),
            ).spawn(
                world=world,
                parent_T_self=oven_hinge_world_pose
                @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=-0.02,
                    z=(
                        center_oven_height
                        - oven_handle_top_inset
                        - oven_handle_width / 2
                    ),
                    roll=np.pi / 2,
                ),
            )
            for shape in oven_handle.root.visual.shapes:
                shape.color = NamedColor.GRAY.color
            oven_door.add(part=oven_handle)

            # %% Sideboard / kitchen island
            sideboard_length, sideboard_width, sideboard_height = 2.250, 0.597, 0.825
            sideboard_top_length, sideboard_top_width = 2.447, 0.796
            sideboard_top_thickness = 0.026
            sideboard_top_left_overhang = 0.098
            sideboard_top_back_overhang = 0.104
            sideboard_top_right_overhang = (
                sideboard_top_length - sideboard_length - sideboard_top_left_overhang
            )
            sideboard_top_front_overhang = (
                sideboard_top_width - sideboard_width - sideboard_top_back_overhang
            )
            sideboard_top_x_offset = (
                sideboard_top_back_overhang - sideboard_top_front_overhang
            ) / 2
            sideboard_top_y_offset = (
                sideboard_top_left_overhang - sideboard_top_right_overhang
            ) / 2
            sideboard_cooktop_width = 0.572
            sideboard_cooktop_depth = 0.502
            sideboard_cooktop_right_gap = 0.139
            sideboard_cooktop_front_gap = 0.145
            sideboard_cooktop_x_offset = (
                sideboard_top_x_offset
                - sideboard_top_width / 2
                + sideboard_cooktop_front_gap
                + sideboard_cooktop_depth / 2
            )
            sideboard_cooktop_y_offset = (
                sideboard_top_y_offset
                - sideboard_top_length / 2
                + sideboard_cooktop_right_gap
                + sideboard_cooktop_width / 2
            )
            sideboard_base_facing_height = 0.099
            sideboard_base_facing_setback = 0.07
            sideboard_front_panel_thickness = 0.02
            sideboard_corpus_wall_thickness = 0.02
            sideboard_drawer_height = 0.288
            sideboard_drawer_depth = 0.4
            sideboard_drawer_face_plate_gap = 0.001
            sideboard_upper_face_plate_height = 0.142
            sideboard_upper_face_plate_top_gap = (
                sideboard_height
                - sideboard_base_facing_height
                - 2 * sideboard_drawer_height
                - sideboard_drawer_face_plate_gap
                - sideboard_upper_face_plate_height
            )
            sideboard_outer_margin = 0.025
            sideboard_outer_column_width = 0.595
            sideboard_middle_column_width = 0.994
            sideboard_column_gap = (
                sideboard_length
                - 2 * sideboard_outer_margin
                - 2 * sideboard_outer_column_width
                - sideboard_middle_column_width
            ) / 2
            sideboard_column_widths = [
                sideboard_outer_column_width,
                sideboard_middle_column_width,
                sideboard_outer_column_width,
            ]
            sideboard_column_y_offsets = [
                -sideboard_middle_column_width / 2
                - sideboard_column_gap
                - sideboard_outer_column_width / 2,
                0,
                sideboard_middle_column_width / 2
                + sideboard_column_gap
                + sideboard_outer_column_width / 2,
            ]
            sideboard_pose = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=self.measurements.island_center_x,
                y=self.measurements.island_center_y,
                z=sideboard_height / 2,
                yaw=self.measurements.island_yaw,
            )

            kitchen_island = KitchenIsland.create_with_new_body_in_world(
                world=world,
                name="kitchen_island",
                world_root_T_self=sideboard_pose,
            )

            sideboard = CounterTop.create_with_new_body_in_world(
                world=world,
                name="sideboard",
                world_root_T_self=sideboard_pose
                @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=sideboard_top_x_offset,
                    y=sideboard_top_y_offset,
                    z=sideboard_height / 2 + sideboard_top_thickness / 2,
                ),
                scale=Scale(
                    x=sideboard_top_width,
                    y=sideboard_top_length,
                    z=sideboard_top_thickness,
                ),
            )
            for shape in sideboard.root.visual.shapes:
                shape.color = NamedColor.WHITE.color

            sideboard_cabinet = Cabinet.get_annotation_specification(
                name="sideboard_cabinet",
                root_specification=Cabinet.get_default_root_kinematic_structure_entity_specification(
                    scale=Scale(
                        x=sideboard_width, y=sideboard_length, z=sideboard_height
                    ),
                    wall_thickness=sideboard_corpus_wall_thickness,
                ),
            ).spawn(world=world, parent_T_self=sideboard_pose)
            for shape in sideboard_cabinet.root.visual.shapes:
                shape.color = NamedColor.WHITE.color

            kitchen_island.add(part=sideboard_cabinet)
            kitchen_island.add(part=sideboard)

            sideboard_base_facing = WallPanel.create_with_new_body_in_world(
                world=world,
                name="sideboard_base_facing",
                world_root_T_self=sideboard_pose
                @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=(
                        -sideboard_width / 2
                        + sideboard_base_facing_setback
                        + sideboard_front_panel_thickness / 2
                    ),
                    z=(-sideboard_height / 2 + sideboard_base_facing_height / 2),
                ),
                scale=Scale(
                    x=sideboard_front_panel_thickness,
                    y=sideboard_length - sideboard_corpus_wall_thickness,
                    z=sideboard_base_facing_height,
                ),
            )
            for shape in sideboard_base_facing.root.visual.shapes:
                shape.color = NamedColor.GRAY.color
            sideboard_cabinet.add_object(stored_object=sideboard_base_facing)

            sideboard_cooktop = Cooktop.create_with_new_body_in_world(
                world=world,
                name="sideboard_cooktop",
                world_root_T_self=sideboard_pose
                @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=sideboard_cooktop_x_offset,
                    y=sideboard_cooktop_y_offset,
                    z=sideboard_height / 2 + sideboard_top_thickness + 0.0025,
                ),
                scale=Scale(
                    x=sideboard_cooktop_depth,
                    y=sideboard_cooktop_width,
                    z=0.005,
                ),
            )
            for shape in sideboard_cooktop.root.visual.shapes:
                shape.color = NamedColor.BLACK.color
            sideboard.add_object(stored_object=sideboard_cooktop)

            sideboard_drawer_bottom_height = (
                -sideboard_height / 2 + sideboard_base_facing_height
            )
            z_offsets = [
                sideboard_drawer_bottom_height + sideboard_drawer_height / 2,
                sideboard_drawer_bottom_height + 3 * sideboard_drawer_height / 2,
            ]

            for column_index, (width, y_offset) in enumerate(
                zip(sideboard_column_widths, sideboard_column_y_offsets)
            ):
                upper_face_plate = WallPanel.create_with_new_body_in_world(
                    world=world,
                    name=f"sideboard_upper_face_plate_{column_index}",
                    world_root_T_self=sideboard_pose
                    @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        x=(-sideboard_width / 2 + sideboard_front_panel_thickness / 2),
                        y=y_offset,
                        z=(
                            sideboard_height / 2
                            - sideboard_upper_face_plate_top_gap
                            - sideboard_upper_face_plate_height / 2
                        ),
                    ),
                    scale=Scale(
                        x=sideboard_front_panel_thickness,
                        y=width,
                        z=sideboard_upper_face_plate_height,
                    ),
                )
                for shape in upper_face_plate.root.visual.shapes:
                    shape.color = NamedColor.WHITE.color
                sideboard_cabinet.add_object(stored_object=upper_face_plate)

                for row_index, z_offset in enumerate(z_offsets):
                    drawer_id = f"sideboard_drawer_{column_index}_{row_index}"
                    drawer_pose = (
                        sideboard_pose
                        @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                            x=-sideboard_width / 2 + sideboard_drawer_depth / 2,
                            y=y_offset,
                            z=z_offset,
                        )
                    )

                    drawer = Drawer.create_with_new_body_in_world(
                        world=world,
                        name=drawer_id,
                        world_root_T_self=drawer_pose,
                        parent_connection_specification=self._drawer_slide_specification(
                            travel=0.25
                        ),
                        scale=Scale(
                            x=sideboard_drawer_depth,
                            y=width,
                            z=sideboard_drawer_height,
                        ),
                    )

                    for shape in drawer.root.visual.shapes:
                        shape.color = NamedColor.WHITE.color
                    sideboard_cabinet.add(part=drawer)

                    handle_pose = (
                        drawer_pose
                        @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                            x=-sideboard_drawer_depth / 2,
                            z=sideboard_drawer_height / 2
                            - ((0.039, 0.038), (0.045, 0.039), (0.045, 0.041))[
                                column_index
                            ][row_index],
                            roll=np.pi / 2,
                        )
                    )
                    handle = Handle.get_annotation_specification(
                        name=f"{drawer_id}_handle",
                        root_specification=Handle.get_default_root_kinematic_structure_entity_specification(
                            scale=Scale(
                                x=standard_handle_depth,
                                y=standard_handle_width,
                                z=width - 0.1,
                            ),
                            thickness=standard_handle_width,
                        ),
                    ).spawn(world=world, parent_T_self=handle_pose)
                    for shape in handle.root.visual.shapes:
                        shape.color = NamedColor.GRAY.color
                    drawer.add(part=handle)

            # %% Sofa
            self.measurements.sofa_shape.create_in_world(
                world=world,
                root_T_sofa=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=self.measurements.sofa_center_x,
                    y=self.measurements.sofa_center_y,
                    z=self.measurements.sofa_shape.origin_height,
                    yaw=self.measurements.sofa_yaw,
                ),
            )

            # %% Coffee table
            self._build_coffee_table(world=world)

            # %% Cupboard
            cupboard_scale = Scale(x=0.43, y=0.80, z=2.02)
            cupboard_pose = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=4.55, y=4.72, z=1.01
            )
            cupboard = Cupboard.get_annotation_specification(
                name="cupboard",
                root_specification=Cupboard.get_default_root_kinematic_structure_entity_specification(
                    scale=cupboard_scale, wall_thickness=0.02
                ),
            ).spawn(world=world, parent_T_self=cupboard_pose)

            shelf_scale = Scale(x=0.40, y=0.76, z=0.02)
            for i, z in enumerate([-0.5, 0.5]):
                shelf = ShelfLayer.create_with_new_body_in_world(
                    world=world,
                    name=f"cupboard_shelf_{i}",
                    world_root_T_self=cupboard_pose
                    @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(z=z),
                    scale=shelf_scale,
                )
                for shape in shelf.root.visual.shapes:
                    shape.color = NamedColor.WHITE.color
                cupboard.add_object(stored_object=shelf)

            cupboard_door_height, cupboard_door_width = 1.055, 0.40
            cupboard_door_z_relative = -(cupboard_scale.z / 2) + (
                cupboard_door_height / 2
            )
            cupboard_door_x_relative = -(cupboard_scale.x / 2) - 0.01
            cupboard_door_scale = Scale(
                x=0.02, y=cupboard_door_width, z=cupboard_door_height
            )

            for i, (side, limits, y_off) in enumerate(
                [("left", [0.0, np.pi / 2], -0.40), ("right", [-np.pi / 2, 0.0], 0.40)]
            ):
                hinge_pose = (
                    cupboard_pose
                    @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        x=cupboard_door_x_relative, y=y_off, z=cupboard_door_z_relative
                    )
                )
                hinge_T_door = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    y=0.2 if side == "left" else -0.2
                )
                door = Door.create_with_new_body_in_world(
                    world=world,
                    name=f"cupboard_door_{side}",
                    world_root_T_self=hinge_pose @ hinge_T_door,
                    parent_connection_specification=self._door_hinge_specification(
                        axis=Vector3Dimensional.Z(),
                        hinge_T_door=hinge_T_door,
                        lower_angle=limits[0],
                        upper_angle=limits[1],
                    ),
                    scale=cupboard_door_scale,
                )
                for shape in door.root.visual.shapes:
                    shape.color = NamedColor.WHITE.color
                cupboard.add(part=door)

                handle = Handle.get_annotation_specification(
                    name=f"cupboard_handle_{side}",
                    root_specification=Handle.get_default_root_kinematic_structure_entity_specification(
                        scale=Scale(x=0.04, y=0.04, z=0.04),
                        thickness=0.02,
                    ),
                ).spawn(
                    world=world,
                    parent_T_self=hinge_pose
                    @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        x=-0.03,
                        y=0.15 if side == "left" else -0.15,
                        roll=np.pi / 2,
                    ),
                )
                for shape in handle.root.visual.shapes:
                    shape.color = NamedColor.GRAY.color
                door.add(part=handle)

            # %% Desk
            desk_length, desk_width, desk_height = 0.60, 1.20, 0.75
            desk_color = NamedColor.WHITE.color
            desk_plate_thickness = 0.03
            desk_pose = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=0.05, y=1.28, z=desk_height
            )
            desk = Desk.create_with_new_body_in_world(
                world=world,
                name="desk",
                world_root_T_self=desk_pose,
                scale=Scale(x=desk_length, y=desk_width, z=desk_plate_thickness),
            )
            for shape in desk.root.visual.shapes:
                shape.color = desk_color

            leg_scale = Scale(x=0.04, y=0.04, z=desk_height - desk_plate_thickness)
            x_offset, y_offset, z_position = (
                (desk_length / 2) - 0.02,
                (desk_width / 2) - 0.02,
                -(desk_plate_thickness / 2) - (leg_scale.z / 2),
            )
            for i, (sx, sy) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
                leg = Leg.create_with_new_body_in_world(
                    world=world,
                    name=f"desk_leg_{i}",
                    world_root_T_self=desk_pose
                    @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        x=sx * x_offset, y=sy * y_offset, z=z_position
                    ),
                    scale=leg_scale,
                )
                for shape in leg.root.visual.shapes:
                    shape.color = desk_color
                desk.add(part=leg)

            # %% Modular cooking table
            (
                cooking_table_length,
                cooking_table_depth,
                cooking_table_height,
                cooking_table_thickness,
            ) = (1.75, 0.64, 0.71, 0.04)
            cooking_table_pose = (
                HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=1.28, y=5.99, z=cooking_table_height
                )
            )
            cooking_table = Table.create_with_new_body_in_world(
                world=world,
                name="cooking_table",
                world_root_T_self=cooking_table_pose,
                scale=Scale(
                    x=cooking_table_length,
                    y=cooking_table_depth,
                    z=cooking_table_thickness,
                ),
            )
            for shape in cooking_table.bodies[0].visual.shapes:
                shape.color = NamedColor.BEIGE.color

            cooking_table_cooktop = Cooktop.create_with_new_body_in_world(
                world=world,
                name="cooktop",
                world_root_T_self=cooking_table_pose
                @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    z=cooking_table_thickness / 2 + 0.005
                ),
                scale=Scale(x=0.5, y=0.5, z=0.01),
            )
            for shape in cooking_table_cooktop.root.visual.shapes:
                shape.color = NamedColor.BLACK.color
            cooking_table.add_object(stored_object=cooking_table_cooktop)

            cooking_table_bottom = ShelfLayer.create_with_new_body_in_world(
                world=world,
                name="cooking_table_bottom",
                world_root_T_self=cooking_table_pose
                @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    z=-cooking_table_height + cooking_table_thickness
                ),
                scale=Scale(
                    x=cooking_table_length,
                    y=cooking_table_depth,
                    z=cooking_table_thickness,
                ),
            )
            for shape in cooking_table_bottom.root.visual.shapes:
                shape.color = NamedColor.BEIGE.color
            cooking_table.add_object(stored_object=cooking_table_bottom)

            module_width = (cooking_table_length - 0.60) / 2
            for side in [-1, 1]:
                side_name = "left" if side == -1 else "right"
                module_pose = (
                    cooking_table_pose
                    @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        x=side * (0.265 + module_width / 2),
                        z=-cooking_table_height / 2 + cooking_table_thickness,
                        yaw=1.5708,
                    )
                )
                mod = Cupboard.create_with_new_body_in_world(
                    name=f"cooking_mod_{side_name}",
                    world=world,
                    world_root_T_self=module_pose,
                    scale=Scale(
                        x=module_width,
                        y=cooking_table_depth,
                        z=cooking_table_height - 2 * cooking_table_thickness,
                    ),
                )
                for shape in mod.bodies[0].visual.shapes:
                    shape.color = NamedColor.BEIGE.color
                cooking_table.add_object(stored_object=mod)

                drawer_pose = (
                    module_pose
                    @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(z=0.2)
                )
                drawer = Drawer.create_with_new_body_in_world(
                    world=world,
                    name=f"cooking_drawer_{side_name}",
                    world_root_T_self=drawer_pose,
                    parent_connection_specification=self._drawer_slide_specification(
                        travel=0.40
                    ),
                    scale=Scale(
                        x=module_width - 0.04, y=cooking_table_depth - 0.02, z=0.18
                    ),
                )

                for shape in drawer.root.visual.shapes:
                    shape.color = NamedColor.BEIGE.color
                mod.add(part=drawer)

                handle_pose = (
                    drawer_pose
                    @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        x=-module_width / 2 + 0.02, roll=np.pi / 2
                    )
                )
                handle = Handle.get_annotation_specification(
                    name=f"cooking_drawer_handle_{side_name}",
                    root_specification=Handle.get_default_root_kinematic_structure_entity_specification(
                        scale=Scale(x=0.04, y=0.04, z=module_width / 3),
                        thickness=0.02,
                    ),
                ).spawn(world=world, parent_T_self=handle_pose)
                for shape in handle.root.visual.shapes:
                    shape.color = NamedColor.GRAY.color
                drawer.add(part=handle)

            # %% Dining table
            (
                dining_table_length,
                dining_table_width,
                dining_table_height,
                dining_table_plate_thickness,
            ) = (0.73, 1.18, 0.76, 0.04)
            dining_table_pose = (
                HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=2.59975, y=5.705, z=dining_table_height
                )
            )
            dining_table = DiningTable.create_with_new_body_in_world(
                world=world,
                name="dining_table",
                world_root_T_self=dining_table_pose,
                scale=Scale(
                    x=dining_table_length,
                    y=dining_table_width,
                    z=dining_table_plate_thickness,
                ),
            )
            for shape in dining_table.root.visual.shapes:
                shape.color = NamedColor.BEIGE.color

            leg_scale = Scale(
                x=0.06, y=0.06, z=dining_table_height - dining_table_plate_thickness
            )
            x_offset, y_offset, z_position = (
                (dining_table_length / 2) - 0.03,
                (dining_table_width / 2) - 0.03,
                -(dining_table_plate_thickness / 2) - (leg_scale.z / 2),
            )
            for i, (sx, sy) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
                leg = Leg.create_with_new_body_in_world(
                    world=world,
                    name=f"dining_table_leg_{i}",
                    world_root_T_self=dining_table_pose
                    @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        x=sx * x_offset, y=sy * y_offset, z=z_position
                    ),
                    scale=leg_scale,
                )
                for shape in leg.root.visual.shapes:
                    shape.color = NamedColor.BEIGE.color
                dining_table.add(part=leg)

    def _build_coffee_table(self, *, world: World) -> None:
        """
        Builds a refined coffee table with a middle shelf and a closed front.

        This design uses a white, front-closed structure with a floor plate to match the
        physical appearance of the coffee table in the target environment. It is
        constructed from multiple boxes to allow for detailed semantic labeling of its
        components (shelf, floor, walls).
        """
        length, width, height = 0.37, 0.91, 0.44
        thick, color = 0.02, NamedColor.WHITE.color
        pose = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=4.22, y=2.621, z=height, yaw=np.pi
        )

        table = Table.create_with_new_body_in_world(
            world=world,
            name="coffee_table",
            world_root_T_self=pose,
            scale=Scale(x=length, y=width, z=thick),
        )
        for shape in table.bodies[0].visual.shapes:
            shape.color = color

        shelf = ShelfLayer.create_with_new_body_in_world(
            world=world,
            name="coffee_table_shelf",
            world_root_T_self=pose
            @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(z=-height / 2),
            scale=Scale(x=length, y=width, z=0.01),
        )
        for shape in shelf.root.visual.shapes:
            shape.color = color
        table.add_object(stored_object=shelf)

        floor = ShelfLayer.create_with_new_body_in_world(
            world=world,
            name="coffee_table_floor",
            world_root_T_self=pose
            @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                z=-height + thick / 2
            ),
            scale=Scale(x=length, y=width, z=thick),
        )
        for shape in floor.root.visual.shapes:
            shape.color = color
        table.add_object(stored_object=floor)

        for i, y_direction in enumerate([-1, 1]):
            side_wall_body = Body(
                name=PrefixedName(name=f"coffee_table_wall_short_{i}_body")
            )
            side_wall_box = Box(scale=Scale(x=length, y=thick, z=height), color=color)
            side_wall_box.origin = (
                HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    reference_frame=side_wall_body
                )
            )
            side_wall_geometry = ShapeCollection(
                shapes=[side_wall_box], reference_frame=side_wall_body
            )
            side_wall_body.collision, side_wall_body.visual = (
                side_wall_geometry,
                side_wall_geometry,
            )
            world.add_connection(
                connection=FixedConnection(
                    parent=table.root,
                    child=side_wall_body,
                    parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        y=y_direction * (width / 2 - thick / 2), z=-height / 2
                    ),
                )
            )

        wall_length = width / 3
        for side in [-1, 1]:
            side_name = "left" if side == -1 else "right"
            long_wall_body = Body(
                name=PrefixedName(name=f"coffee_table_wall_long_{side_name}_body")
            )
            long_wall_box = Box(
                scale=Scale(x=thick, y=wall_length, z=height), color=color
            )
            long_wall_box.origin = (
                HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    reference_frame=long_wall_body
                )
            )
            long_wall_geometry = ShapeCollection(
                shapes=[long_wall_box], reference_frame=long_wall_body
            )
            long_wall_body.collision, long_wall_body.visual = (
                long_wall_geometry,
                long_wall_geometry,
            )
            world.add_connection(
                connection=FixedConnection(
                    parent=table.root,
                    child=long_wall_body,
                    parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        x=side * (length / 2 - thick / 2),
                        y=width / 2 - wall_length / 2,
                        z=-height / 2,
                    ),
                )
            )

    def _build_environment_rooms(self, *, world: World) -> None:
        """
        Annotates the floor area of every room.
        """
        room_annotations = []

        with world.modify_world():
            kitchen_floor_polytope = [
                Point3Dimensional(0, 0, 0),
                Point3Dimensional(0, 3.334, 0),
                Point3Dimensional(5.214, 3.334, 0),
                Point3Dimensional(5.214, 0, 0),
            ]

            living_room_floor_polytope = [
                Point3Dimensional(0, 0, 0),
                Point3Dimensional(0, 2.801, 0),
                Point3Dimensional(5.214, 2.801, 0),
                Point3Dimensional(5.214, 0, 0),
            ]

            bed_room_floor_polytope = [
                Point3Dimensional(0, 0, 0),
                Point3Dimensional(0, 2.67, 0.0),
                Point3Dimensional(2.50, 2.67, 0.0),
                Point3Dimensional(2.50, 0, 0.0),
            ]

            office_floor_polytope = [
                Point3Dimensional(0, 0, 0),
                Point3Dimensional(0, 2.67, 0),
                Point3Dimensional(2.705, 2.67, 0),
                Point3Dimensional(2.705, 0, 0),
            ]

            kitchen_floor = Floor.create_with_new_body_from_polytope_in_world(
                name="kitchen_floor",
                world=world,
                floor_polytope=kitchen_floor_polytope,
                world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=2.317, y=-0.843
                ),
            )
            kitchen = Room(floor=kitchen_floor, name=PrefixedName(name="kitchen"))
            room_annotations.append(kitchen)

            living_room_floor = Floor.create_with_new_body_from_polytope_in_world(
                name="living_room_floor",
                world=world,
                floor_polytope=living_room_floor_polytope,
                world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=2.317, y=2.2245
                ),
            )
            living_room = Room(
                floor=living_room_floor, name=PrefixedName(name="living_room")
            )
            room_annotations.append(living_room)

            bed_room_floor = Floor.create_with_new_body_from_polytope_in_world(
                name="bed_room_floor",
                world=world,
                floor_polytope=bed_room_floor_polytope,
                world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=0.96, y=4.96
                ),
            )
            bed_room = Room(floor=bed_room_floor, name=PrefixedName(name="bed_room"))
            room_annotations.append(bed_room)

            office_floor = Floor.create_with_new_body_from_polytope_in_world(
                name="office_floor",
                world=world,
                floor_polytope=office_floor_polytope,
                world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=3.5625, y=4.96
                ),
            )
            office = Room(floor=office_floor, name=PrefixedName(name="office"))
            room_annotations.append(office)

            world.add_semantic_annotations(semantic_annotations=room_annotations)
