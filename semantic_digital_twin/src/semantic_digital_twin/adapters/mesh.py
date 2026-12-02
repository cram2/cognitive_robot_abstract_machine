"""
Parsers of mesh files into worlds, one per file format.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from semantic_digital_twin.world_description.geometry import Mesh
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body
from semantic_digital_twin.world_source import WorldSource


@dataclass
class MeshParser(WorldSource):
    """
    Adapter for mesh files.
    """

    file_path: str
    """
    The path to the mesh file.
    """

    def create_world(self) -> World:
        """
        :return: A world holding a single body shaped by the mesh.
        """
        file_name = os.path.basename(self.file_path)

        mesh_shape = Mesh(
            origin=HomogeneousTransformationMatrix3Dimensional(),
            filename=self.file_path,
        )
        body = Body(
            name=PrefixedName(file_name),
            collision=ShapeCollection([mesh_shape]),
            visual=ShapeCollection([mesh_shape]),
        )

        world = World()
        with world.modify_world():
            world.add_kinematic_structure_entity(body)

        return world


@dataclass
class STLParser(MeshParser):
    pass


@dataclass
class OBJParser(MeshParser):
    pass


@dataclass
class DAEParser(MeshParser):
    pass


@dataclass
class PLYParser(MeshParser):
    pass


@dataclass
class OFFParser(MeshParser):
    pass


@dataclass
class GLBParser(MeshParser):
    pass


@dataclass
class XYZParser(MeshParser):
    pass
