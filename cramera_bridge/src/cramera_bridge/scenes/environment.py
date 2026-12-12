"""
CRAM worlds built around a scene: the steps every scene environment shares.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from typing_extensions import Optional, Sequence

from semantic_digital_twin.adapters.package_resolver import (
    CompositePathResolver,
    FileUriResolver,
    PackageUriResolver,
)
from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.worlds import WorldSpecification
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    Connection6DoF,
    FixedConnection,
)
from semantic_digital_twin.world_description.world_entity import (
    KinematicStructureEntity,
)

# %% environments


@dataclass
class SceneEnvironment(ABC):
    """
    Creates independent CRAM worlds holding a scene, with any requested robots.
    """

    def create_world(self, robots: Sequence[RobotSpecification] = ()) -> World:
        """
        :param robots: The robots to place in the world; none creates only the scene.
        :return: A new world holding the robots and the scene.
        """
        world = WorldSpecification(robots=list(robots)).create_world()
        self.populate(world)
        return world

    @abstractmethod
    def populate(self, world: World) -> None:
        """
        Add the scene to an existing world.

        :param world: The world receiving the scene below its root.
        """

    @staticmethod
    def parse_model(description: Path, prefix: Optional[str]) -> World:
        """
        :param description: A URDF file.
        :param prefix: The prefix of the parsed names; an empty prefix keeps the names
            as the URDF writes them.
        :return: The URDF's links and joints in a world of their own, a mesh named by a
            relative path found beside the URDF, wherever the process runs.
        """
        resolver = CompositePathResolver(
            resolvers=[
                FileUriResolver(base_directory=str(description.parent)),
                PackageUriResolver(),
            ]
        )
        return URDFParser.from_file(
            file_path=str(description), prefix=prefix, path_resolver=resolver
        ).create_world()

    @staticmethod
    def merge_model(
        world: World,
        description: Path,
        prefix: Optional[str],
        root_pose: Optional[HomogeneousTransformationMatrix3Dimensional] = None,
    ) -> KinematicStructureEntity:
        """
        Merge the links and joints of a URDF into a world, its root fixed to the world's
        root, read as :meth:`parse_model` reads it.

        :param world: The world receiving the links.
        :param description: The URDF file.
        :param prefix: The prefix of the merged names; an empty prefix keeps the names
            as the URDF writes them.
        :param root_pose: Where the URDF's root is fixed, the world's origin by default.
        :return: The URDF's root in the world.
        """
        model = SceneEnvironment.parse_model(description, prefix)
        root_identity = model.root.id
        with world.modify_world():
            connection = FixedConnection.create_with_dofs(
                world=world,
                parent=world.root,
                child=model.root,
                parent_T_connection_expression=(
                    root_pose
                    if root_pose is not None
                    else HomogeneousTransformationMatrix3Dimensional()
                ),
            )
            world.merge_world(other=model, root_connection=connection)
        return world.get_kinematic_structure_entity_by_id(entity_id=root_identity)

    @staticmethod
    def merge_free_model(
        world: World,
        description: Path,
        prefix: Optional[str],
        spawn: HomogeneousTransformationMatrix3Dimensional,
    ) -> KinematicStructureEntity:
        """
        Merge the links and joints of a URDF into a world, its root free to move from
        the world's root, read as :meth:`parse_model` reads it.

        :param world: The world receiving the links.
        :param description: The URDF file.
        :param prefix: The prefix of the merged names; an empty prefix keeps the names
            as the URDF writes them.
        :param spawn: Where the URDF's root starts.
        :return: The URDF's root in the world.
        """
        model = SceneEnvironment.parse_model(description, prefix)
        root_identity = model.root.id
        with world.modify_world():
            connection = Connection6DoF.create_with_dofs(
                parent=world.root, child=model.root, world=world
            )
            world.merge_world(other=model, root_connection=connection)
        connection.origin = spawn
        return world.get_kinematic_structure_entity_by_id(entity_id=root_identity)
