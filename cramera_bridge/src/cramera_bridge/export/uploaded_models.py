"""
A model file uploaded to the scene builder, read with the world's parser for its format
and written as a URDF with its meshes, which the builder places like any URDF.
"""

from __future__ import annotations

import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from pxr import Tf
from typing_extensions import List, Mapping, Type

from cramera_bridge.exceptions import ModelWithoutShapes, UnreadableModelFile
from cramera_bridge.export.assets import BundledAssets
from cramera_bridge.export.urdf import URDF_SUFFIX, UrdfDocument
from cramera_protocol.scene_builder import ModelFormat
from krrood.exceptions import DataclassException
from semantic_digital_twin.adapters.package_resolver import (
    CompositePathResolver,
    FileUriResolver,
    PackageUriResolver,
)
from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.adapters.usd.parser import USDParser
from semantic_digital_twin.world import World
from semantic_digital_twin.world_source import WorldModelParser

PARSERS: Mapping[ModelFormat, Type[WorldModelParser]] = MappingProxyType(
    {
        ModelFormat.URDF: URDFParser,
        ModelFormat.USD: USDParser,
        ModelFormat.USDA: USDParser,
        ModelFormat.USDC: USDParser,
        ModelFormat.USDZ: USDParser,
    }
)
"""
The world's parser of each uploadable format.
"""

PARSER_ERRORS = (ElementTree.ParseError, DataclassException, Tf.ErrorException)
"""
What the parsers raise for a file they cannot read: a URDF that is no XML, a description
the world rejects, and a stage USD cannot open.
"""

REASON_LENGTH = 300
"""
How many characters of what the parser reported the refusal keeps; a reference it cannot
resolve lists every place it searched.
"""

MESH_DIRECTORY = "model"
"""
The folder below ``meshes`` an uploaded model's meshes go to.
"""


@dataclass(frozen=True)
class UploadedModelReport:
    """
    What writing an uploaded model wrote.
    """

    urdf: Path
    """
    The written URDF.
    """

    missing: List[str]
    """
    The mesh references that resolved to no file, once each.
    """


@dataclass(frozen=True)
class UploadedModel:
    """
    An uploaded model file of one :class:`ModelFormat`.
    """

    source: Path
    """
    The uploaded file.
    """

    model_format: ModelFormat
    """
    The file's format.
    """

    name: str
    """
    The model's name, which the URDF is written as.
    """

    def write(self, output_directory: Path) -> UploadedModelReport:
        """
        Write every body of the model's world as ``<name>.urdf`` with its meshes.

        :param output_directory: The directory the URDF and its ``meshes`` go to.
        :return: What was written.
        :raises UnreadableModelFile: When the parser cannot read the file.
        :raises ModelWithoutShapes: When the world has no shape.
        """
        world = self.world()
        bodies = world.bodies_topologically_sorted
        if not any(body.visual.shapes or body.collision.shapes for body in bodies):
            raise ModelWithoutShapes(self.name)
        output_directory.mkdir(parents=True, exist_ok=True)
        assets = BundledAssets(bundle_root=output_directory)
        UrdfDocument(world=world, assets=assets, mesh_directory=MESH_DIRECTORY).write(
            bodies, self.name
        )
        assets.work.finish()
        return UploadedModelReport(
            urdf=output_directory / f"{self.name}{URDF_SUFFIX}",
            missing=sorted(set(assets.missing)),
        )

    def world(self) -> World:
        """
        :return: The world the format's parser reads from the file, a relative
            reference found beside the file and a ``package://`` one among the ROS
            packages.
        :raises UnreadableModelFile: When the parser cannot read the file.
        """
        resolver = CompositePathResolver(
            resolvers=[
                FileUriResolver(base_directory=str(self.source.parent)),
                PackageUriResolver(),
            ]
        )
        parser = PARSERS[self.model_format]
        try:
            return parser.from_file(
                file_path=str(self.source.resolve()),
                prefix=self.name,
                path_resolver=resolver,
            ).create_world()
        except PARSER_ERRORS as error:
            reason = " ".join(str(error).split())
            if len(reason) > REASON_LENGTH:
                reason = f"{reason[:REASON_LENGTH]}…"
            raise UnreadableModelFile(self.name, reason) from error
