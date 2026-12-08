"""
World descriptor for RoboKudo.

This module provides classes for describing a world with predefined objects and regions.
It builds semantic_digital_twin entities into a shared World instance.
"""

from __future__ import annotations

from robokudo.exceptions import ObjectGeometryMissing, RegionParentMissing

# %% Imports
from dataclasses import dataclass, field
from pathlib import Path

from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.robot_parts import Camera
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import Connection6DoF
from semantic_digital_twin.world_description.geometry import (
    Box,
    Cylinder,
    Mesh,
    Scale,
)
from krrood_image.color import Color
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import (
    Body,
    Region,
    SemanticAnnotation,
)
from typing_extensions import Any

# %% Camera definitions


@dataclass(kw_only=True)
class ObjectSpec:
    """
    Data structure to define typical object properties for predefined objects.

    Will be consumed by BaseWorldDescriptor.build_objects to create a world and the
    corresponding connections.
    """

    name: str
    pose: HomogeneousTransformationMatrix3Dimensional
    """
    The pose of the object in its parent's frame.
    """

    mesh_path: Path | None = None
    box_scale: Scale | None = None
    cylinder_width: float | None = None
    cylinder_height: float | None = None
    center_mesh: bool = True
    color: Color = field(
        default_factory=lambda: Color.from_red_green_blue(
            red=0.1, green=0.2, blue=0.8, opacity=1.0
        )
    )
    """
    The color of the object's shapes.
    """


@dataclass(kw_only=True)
class RegionSpec:
    """
    Data structure to define typical properties for predefined regions.

    Will be consumed by BaseWorldDescriptor.build_regions to create regions and their
    connections.
    """

    name: str
    pose: HomogeneousTransformationMatrix3Dimensional
    """
    The pose of the object in its parent's frame.
    """

    box_scale: Scale
    parent_name: str | None = None
    color: Color = field(default_factory=Color)


@dataclass(kw_only=True)
class CameraPlacement:
    """
    Describe a standalone camera and its pose relative to a parent body.
    """

    camera: Camera
    """
    Camera annotation whose optical root will be attached to the parent.
    """

    parent_T_camera: HomogeneousTransformationMatrix3Dimensional
    """
    Optical-frame pose relative to the selected parent body.
    """


@dataclass(eq=False, kw_only=True)
class PredefinedObject(SemanticAnnotation):
    """
    Marks a body as one of the objects a world descriptor places in the world.
    """

    body: Body = field(default=None)


class BaseWorldDescriptor:
    """
    Base class for describing a world with predefined objects and regions.
    """

    def __init__(
        self,
        world: World | None = None,
        root_name: str = "descriptor_world_root",
        root_prefix: str | None = "world",
    ) -> None:
        """
        Initialize a world descriptor.

        :param world: Optional shared World instance. If not provided, a new World is
            created.
        :param root_name: Name of the root body if a new root must be created.
        :param root_prefix: Prefix for the root body name (None for no prefix).
        """
        self.world = world if world is not None else World()

        if self.world.is_empty():
            root = Body(name=PrefixedName(name=root_name, prefix=root_prefix))
            with self.world.modify_world():
                self.world.add_body(body=root)

    @staticmethod
    def _center_mesh_origin(*, mesh: Mesh) -> None:
        """
        Shift mesh origin to the center of its local bounding box.
        """
        bb = mesh.local_frame_bounding_box
        center_x = (bb.min_x + bb.max_x) / 2
        center_y = (bb.min_y + bb.max_y) / 2
        center_z = (bb.min_z + bb.max_z) / 2
        mesh.origin = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=-center_x, y=-center_y, z=-center_z, roll=0, pitch=0, yaw=0
        )

    def build_objects(
        self, *, root: Body, specs: list[Any]
    ) -> dict[str, Connection6DoF]:
        """
        Create bodies, connections, annotations, and poses from object specs.
        """
        connections: dict[str, Connection6DoF] = {}

        with self.world.modify_world():
            for spec in specs:
                shapes: list[Any] = []
                collision: ShapeCollection

                if spec.mesh_path is not None:
                    mesh = Mesh(
                        origin=HomogeneousTransformationMatrix3Dimensional(),
                        filename=str(spec.mesh_path),
                    )
                    if spec.center_mesh:
                        self._center_mesh_origin(mesh=mesh)
                    box = mesh.local_frame_bounding_box.to_box()
                    shapes = [box, mesh]
                    collision = ShapeCollection(shapes=[box])
                else:
                    if spec.box_scale is not None:
                        box = Box(scale=spec.box_scale, color=spec.color)
                        shapes = [box]
                        collision = ShapeCollection(shapes=[box])
                    elif (
                        spec.cylinder_width is not None
                        and spec.cylinder_height is not None
                    ):
                        cylinder = Cylinder(
                            width=float(spec.cylinder_width),
                            height=float(spec.cylinder_height),
                            color=spec.color,
                        )
                        shapes = [cylinder]
                        collision = ShapeCollection(shapes=[cylinder])
                    else:
                        raise ObjectGeometryMissing(object_name=spec.name)

                body = Body(
                    name=PrefixedName(name=spec.name),
                    visual=ShapeCollection(shapes=shapes),
                    collision=collision,
                )
                connection = Connection6DoF.create_with_dofs(
                    parent=root, child=body, world=self.world
                )
                self.world.add_connection(connection=connection)
                self.world.add_semantic_annotation(
                    semantic_annotation=PredefinedObject(body=body)
                )
                connections[spec.name] = connection

        # Set origins in a separate modification block so FK is compiled first
        with self.world.modify_world():
            for spec in specs:
                connections[spec.name].origin = spec.pose

        return connections

    def build_regions(
        self, *, root: Body, specs: list[RegionSpec]
    ) -> dict[str, Connection6DoF]:
        """
        Create regions and connections from region specs.
        """
        connections: dict[str, Connection6DoF] = {}

        with self.world.modify_world():
            for spec in specs:
                box = Box(scale=spec.box_scale, color=spec.color)
                region = Region(name=PrefixedName(name=spec.name))
                area = ShapeCollection()
                area.reference_frame = region
                area.append(shape=box)
                region.area = area

                parent = root
                if spec.parent_name is not None:
                    parent_candidates = self.world.get_bodies_by_name(
                        name=spec.parent_name
                    )
                    if len(parent_candidates) == 0:
                        raise RegionParentMissing(
                            region_name=spec.name, parent_name=spec.parent_name
                        )
                    parent = parent_candidates[0]

                connection = Connection6DoF.create_with_dofs(
                    parent=parent, child=region, world=self.world
                )
                self.world.add_connection(connection=connection)
                connections[spec.name] = connection

        # Set origins in a separate modification block so FK is compiled first
        with self.world.modify_world():
            for spec in specs:
                connections[spec.name].origin = spec.pose

        return connections

    def build_camera(self, *, parent: Body, placement: CameraPlacement) -> Camera:
        """
        Attach and register the supplied camera at its parent-relative optical pose.

        :param parent: Body to which the detached optical root is attached.
        :param placement: Camera annotation and its optical pose relative to the parent.
        :return: The supplied camera annotation registered in this descriptor's world.
        """
        camera = placement.camera
        with self.world.modify_world():
            connection = Connection6DoF.create_with_dofs(
                parent=parent,
                child=camera.root,
                world=self.world,
            )
            self.world.add_connection(connection=connection)
            self.world.add_semantic_annotation(semantic_annotation=camera)

        with self.world.modify_world():
            connection.origin = HomogeneousTransformationMatrix3Dimensional(
                data=placement.parent_T_camera,
                reference_frame=parent,
                child_frame=camera.root,
            )
        return camera

    def get_predefined_object_bodies(self) -> list[Body]:
        """
        Get list of pre-defined objects.
        """
        predefined_object_annotations = self.world.get_semantic_annotations_by_type(
            semantic_annotation_type=PredefinedObject
        )
        return list(
            [
                predefined_object.body
                for predefined_object in predefined_object_annotations
            ]
        )
