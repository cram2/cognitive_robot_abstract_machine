"""
The shapes of bodies, with their colors, textures, meshes and scales.
"""

from __future__ import annotations

import hashlib
import itertools
from colorsys import hsv_to_rgb, rgb_to_hsv
import logging
import math
import os
import re
import shutil
import weakref
from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass, field, fields, Field
from enum import StrEnum, auto
from functools import cached_property
from pathlib import Path

import numpy as np
import numpy.typing as npt
import trimesh
import trimesh.exchange.stl
from PIL import Image
from plyfile import PlyData
from trimesh.visual.material import Material, PBRMaterial
from trimesh.visual.texture import TextureVisuals, SimpleMaterial
from typing_extensions import Any, ClassVar, Self, TYPE_CHECKING, TypeVar, Sequence

from krrood.adapters.json_serializer import SubclassJSONSerializer, to_json, from_json
from krrood.bounds import Bounds, BoundsInterface
from krrood.patterns.classproperty import classproperty
from krrood.random_events.interval import SimpleInterval, Bound, closed
from krrood.random_events.product_algebra import SimpleEvent
from semantic_digital_twin.datastructures.variables import SpatialVariables
from semantic_digital_twin.exceptions import MalformedHexColor
from semantic_digital_twin.mixin import HasSimulatorProperties
from krrood_spatial_math.exceptions import ReferenceFrameMismatchError
from krrood_spatial_math.point import Point
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
    Vector3Dimensional,
)
from krrood_spatial_math.spatial_types_2_dimensional import Point2Dimensional
from semantic_digital_twin.world_description.exceptions import (
    InvalidColorChannelCount,
    MeshFileNotPlaceableByAPose,
    TooFewRegionPointsError,
)
from semantic_digital_twin.world_description.mesh_file_storage import (
    MeshFileSources,
    MeshFileStorage,
)

if TYPE_CHECKING:
    from semantic_digital_twin.world_description.world_entity import (
        KinematicStructureEntity,
    )

if TYPE_CHECKING:
    from semantic_digital_twin.world import World
    from semantic_digital_twin.world_description.shape_collection import (
        ShapeCollection,
    )

logger = logging.getLogger(__name__)

# %% Color representation


@dataclass(unsafe_hash=True, kw_only=True)
class Color:
    """
    A color stored in HSV with RGB channel access and independent opacity.

    Channel values are normalized from zero to one. The default color is opaque white.
    Equality and hashing compare the stored hue, saturation, value, and opacity.
    """

    hue: float = 0.0
    """
    Position around the hue wheel, from zero inclusive to one exclusive.
    """

    saturation: float = 0.0
    """
    Color saturation from zero to one inclusive.
    """

    value: float = 1.0
    """
    Color value from zero to one inclusive.
    """

    opacity: float = 1.0
    """
    Opacity from zero to one inclusive.
    """

    def set_rgb(self, *, red: float, green: float, blue: float) -> None:
        """
        Replace the color's RGB channels while preserving opacity.
        """
        self.hue, self.saturation, self.value = rgb_to_hsv(
            float(red), float(green), float(blue)
        )

    @property
    def R(self) -> float:
        """
        Red intensity in the RGB representation.
        """
        return self.to_rgb()[0]

    @property
    def G(self) -> float:
        """
        Green intensity in the RGB representation.
        """
        return self.to_rgb()[1]

    @property
    def B(self) -> float:
        """
        Blue intensity in the RGB representation.
        """
        return self.to_rgb()[2]

    @property
    def A(self) -> float:
        """
        Opacity of the color.
        """
        return self.opacity

    def to_rgba(self) -> tuple[float, float, float, float]:
        """
        Return RGB channels followed by opacity.
        """
        return (*self.to_rgb(), self.opacity)

    def to_rgb(self) -> tuple[float, float, float]:
        """
        Return RGB channels converted from the stored HSV coordinates.
        """
        return hsv_to_rgb(self.hue, self.saturation, self.value)

    @classproperty
    def opencv_maximum_channel_value(cls) -> int:
        """Largest channel value in an 8-bit OpenCV HSV_FULL image."""
        return np.iinfo(np.uint8).max

    @classproperty
    def opencv_hue_channel_count(cls) -> int:
        """Number of hue steps in one turn of an 8-bit OpenCV HSV_FULL image."""
        return cls.opencv_maximum_channel_value + 1

    @classmethod
    def from_opencv_hue_saturation_value_full(
        cls, *, hue: int, saturation: int, value: int
    ) -> Self:
        """Create a color from OpenCV's 8-bit HSV_FULL channels."""
        return cls(
            hue=hue / cls.opencv_hue_channel_count,
            saturation=saturation / cls.opencv_maximum_channel_value,
            value=value / cls.opencv_maximum_channel_value,
        )

    def to_opencv_hue_saturation_value_full(self) -> tuple[int, int, int]:
        """Return OpenCV's 8-bit HSV_FULL channels, excluding opacity."""
        return (
            int(self.hue * self.opencv_hue_channel_count),
            round(self.saturation * self.opencv_maximum_channel_value),
            round(self.value * self.opencv_maximum_channel_value),
        )

    def to_hex(self, *, prefix: str = "#") -> str:
        """
        Return two hexadecimal digits per RGB channel, excluding opacity.
        """
        return prefix + "".join(
            f"{round(channel * 255):02X}" for channel in self.to_rgb()
        )

    @classmethod
    def from_list(cls, *, color: Sequence[float]) -> Self:
        """
        Create a color from three RGB or four RGBA channels.
        """
        if len(color) not in (3, 4):
            raise InvalidColorChannelCount(channel_count=len(color))
        red, green, blue = color[:3]
        if len(color) == 3:
            return cls.from_rgba(red=red, green=green, blue=blue)
        return cls.from_rgba(red=red, green=green, blue=blue, opacity=color[3])

    @classmethod
    def from_rgba(
        cls,
        *,
        red: float = 1.0,
        green: float = 1.0,
        blue: float = 1.0,
        opacity: float = 1.0,
    ) -> Self:
        """
        Create a color from normalized RGB channels and independent opacity.
        """
        color = cls(opacity=float(opacity))
        color.set_rgb(red=red, green=green, blue=blue)
        return color

    @classmethod
    def from_hex(
        cls,
        *,
        hex_color: str,
        prefix: str = "#",
        pattern: str = "(?:[0-9a-fA-F]{2}){3,4}",
    ) -> Self:
        """
        Read RGB or RGBA hexadecimal pairs, with an optional prefix.

        :raises MalformedHexColor: If the supplied text is not hexadecimal color data.
        """
        digits = hex_color.removeprefix(prefix)
        if re.fullmatch(pattern, digits) is None:
            raise MalformedHexColor(hex_color=hex_color)
        return cls.from_list(
            color=[
                int(digits[index : index + 2], 16) / 255
                for index in range(0, len(digits), 2)
            ]
        )

    @classmethod
    def PINK(cls) -> Self:
        """
        Create an opaque pink color.
        """
        return cls.from_rgba(red=1, green=0, blue=1, opacity=1)

    @classmethod
    def BLACK(cls) -> Self:
        """
        Create an opaque black color.
        """
        return cls.from_rgba(red=0, green=0, blue=0, opacity=1)

    @classmethod
    def WHITE(cls) -> Self:
        """
        Create an opaque white color.
        """
        return cls.from_rgba(red=1, green=1, blue=1, opacity=1)

    @classmethod
    def RED(cls) -> Self:
        """
        Create an opaque red color.
        """
        return cls.from_rgba(red=1, green=0, blue=0, opacity=1)

    @classmethod
    def GREEN(cls) -> Self:
        """
        Create an opaque green color.
        """
        return cls.from_rgba(red=0, green=1, blue=0, opacity=1)

    @classmethod
    def BLUE(cls) -> Self:
        """
        Create an opaque blue color.
        """
        return cls.from_rgba(red=0, green=0, blue=1, opacity=1)

    @classmethod
    def YELLOW(cls) -> Self:
        """
        Create an opaque yellow color.
        """
        return cls.from_rgba(red=1, green=1, blue=0, opacity=1)

    @classmethod
    def CYAN(cls) -> Self:
        """
        Create an opaque cyan color.
        """
        return cls.from_rgba(red=0, green=1, blue=1, opacity=1)

    @classmethod
    def MAGENTA(cls) -> Self:
        """
        Create an opaque magenta color.
        """
        return cls.from_rgba(red=1, green=0, blue=1, opacity=1)

    @classmethod
    def GREY(cls) -> Self:
        """
        Create an opaque middle gray color.
        """
        return cls.from_rgba(red=0.5, green=0.5, blue=0.5, opacity=1)

    @classmethod
    def GRAY(cls) -> Self:
        """
        Create an opaque gray color.
        """
        return cls.from_rgba(red=0.498, green=0.498, blue=0.498, opacity=1)

    @classmethod
    def BEIGE(cls) -> Self:
        """
        Create an opaque beige color.
        """
        return cls.from_rgba(red=1, green=0.827, blue=0.6078, opacity=1)

    @classmethod
    def ORANGE(cls) -> Self:
        """
        Create an opaque orange color.
        """
        return cls.from_rgba(red=1, green=0.647, blue=0, opacity=1)


@dataclass(kw_only=True)
class Texture:
    """
    A 2D image texture applied to a geometric primitive's surface (for example a MuJoCo
    box/cylinder/sphere geom's ``material``).

    Mesh shapes carry their own texture as part of their own trimesh visual instead, and
    do not use this.
    """

    file_path: str
    """
    The texture image's file path.
    """

    repeat: tuple[float, float] = (1.0, 1.0)
    """
    How many times the texture tiles across the surface, along each of its two axes.
    """

    uniform: bool = False
    """
    Whether the texture is scaled uniformly across the surface, independent of the
    surface's own size, rather than scaled to fit it.
    """

    def __post_init__(self):
        """
        Normalize :attr:`repeat` to a tuple of floats so a texture stays equal to itself
        across a serialization round-trip, which restores the pair as a list.
        """
        self.repeat = tuple(float(value) for value in self.repeat)


class SurfaceFinish(StrEnum):
    """
    How a surface reflects the light that falls on it.
    """

    MATTE = auto()
    """
    Scatters light evenly in every direction, so the surface shows its own color and
    keeps a sharp boundary against whatever rests on it.
    """

    GLOSSY = auto()
    """
    Scatters light unevenly, so the surface shows its own color under a highlight that
    moves with the viewpoint.
    """

    MIRROR = auto()
    """
    Reflects light directionally, so the surface shows what stands on and above it
    rather than its own color.
    """


class MeshFileFormat(StrEnum):
    """
    A file format meshes are stored in, named by its file extension.
    """

    GLB = auto()
    """
    Binary glTF: per-vertex colours and textures in one file, positions as 32-bit
    floats.
    """

    OBJ = auto()
    """
    Wavefront OBJ, as text: positions rounded to eight decimals, colours without
    alpha, textures in a material and an image file beside it.
    """

    STL = auto()
    """
    Stereolithography: triangles without colours, each with vertices of its own.
    """

    DAE = auto()
    """
    COLLADA.
    """

    PLY = auto()
    """
    Polygon File Format.
    """


@dataclass(kw_only=True)
class _MeshGeometry:
    """
    The geometry a :class:`Mesh` is serialized as, in place of the file it reads.
    """

    vertices: npt.NDArray[np.float64]
    """
    The positions of the vertices, before the mesh's scale is applied.
    """

    faces: npt.NDArray[np.int64]
    """
    The vertex indices of each triangle.
    """

    vertex_colors: npt.NDArray[np.uint8] | None = None
    """
    The RGBA colour of each vertex, or ``None`` for an uncoloured mesh.
    """


class TrimeshMetadataKey(StrEnum):
    """
    A key of the metadata trimesh attaches to a mesh it reads.
    """

    RAW_PLY_FILE = "_ply_raw"
    """
    Every element of the PLY file the mesh was read from, which trimesh copies into
    every mesh cut from it.
    """


@dataclass(kw_only=True)
class Scale:
    """
    Dataclass for storing the scale of geometric objects.
    """

    x: float = 1.0
    """
    The scale in the x direction.
    """

    y: float = 1.0
    """
    The scale in the y direction.
    """

    z: float = 1.0
    """
    The scale in the z direction.
    """

    def __hash__(self):
        return hash((self.x, self.y, self.z))

    def __post_init__(self):
        """
        Make sure the scale values are floats, because ros2 sucks.
        """
        self.x = float(self.x)
        self.y = float(self.y)
        self.z = float(self.z)

    @property
    def volume(self) -> float:
        """
        Volume of the box these extents span.
        """
        return self.x * self.y * self.z

    def to_simple_event(
        self,
        *,
        extend_result_in_direction: Vector3Dimensional | None = None,
        amount: float = 0.0,
    ) -> SimpleEvent:
        """
        :return: The box of this scale centred at the origin, as an event over the spatial
            variables, extended by ``amount`` along ``extend_result_in_direction``.
        """
        simple_event = SimpleEvent.from_data(
            {
                SpatialVariables.x.value: closed(-self.x / 2, self.x / 2),
                SpatialVariables.y.value: closed(-self.y / 2, self.y / 2),
                SpatialVariables.z.value: closed(-self.z / 2, self.z / 2),
            }
        )

        if extend_result_in_direction is not None:
            self._extend_simple_event_in_direction(
                simple_event=simple_event,
                direction=extend_result_in_direction,
                amount=amount,
            )

        return simple_event

    def _extend_simple_event_in_direction(
        self, *, simple_event: SimpleEvent, direction: Vector3Dimensional, amount: float
    ) -> SimpleEvent:
        """
        Extend the inner event in the specified direction to create the container
        opening in that direction.

        :return: The modified inner event with the specified direction extended.
        """
        match direction.to_np().tolist():
            case [1, 0, 0, 0]:
                simple_event[SpatialVariables.x.value] = closed(
                    -self.x / 2, self.x / 2 + amount
                )
            case [0, 1, 0, 0]:
                simple_event[SpatialVariables.y.value] = closed(
                    -self.y / 2, self.y / 2 + amount
                )
            case [0, 0, 1, 0]:
                simple_event[SpatialVariables.z.value] = closed(
                    -self.z / 2, self.z / 2 + amount
                )
            case [-1, 0, 0, 0]:
                simple_event[SpatialVariables.x.value] = closed(
                    -(self.x / 2 + amount), self.x / 2
                )
            case [0, -1, 0, 0]:
                simple_event[SpatialVariables.y.value] = closed(
                    -(self.y / 2 + amount), self.y / 2
                )
            case [0, 0, -1, 0]:
                simple_event[SpatialVariables.z.value] = closed(
                    -(self.z / 2 + amount), self.z / 2
                )

        return simple_event

    def to_bounding_box(self) -> VolumetricBoundingBox:
        """
        :return: The box of this scale centred at the origin of no frame.
        """
        min_point = Point3Dimensional(-self.x / 2, -self.y / 2, -self.z / 2)
        max_point = Point3Dimensional(self.x / 2, self.y / 2, self.z / 2)
        return VolumetricBoundingBox.from_min_max(
            min_point=min_point, max_point=max_point, origin=None
        )

    def to_np(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z])

    @property
    def xy(self) -> Scale:
        """
        This scale with no extent along z.
        """
        return Scale(x=self.x, y=self.y, z=0)


@dataclass(kw_only=True)
class Shape(ABC, SubclassJSONSerializer, HasSimulatorProperties):
    """
    Base class for all shapes in the world.
    """

    origin: HomogeneousTransformationMatrix3Dimensional = field(
        default_factory=HomogeneousTransformationMatrix3Dimensional
    )
    """
    The pose of the shape in its body's frame.
    """

    color: Color = field(default_factory=Color)

    texture: Texture | None = None
    """
    A texture applied to this shape's surface, or ``None`` for a flat ``color``.

    Only meaningful for primitive shapes (:class:`Box`, :class:`Cylinder`,
    :class:`Sphere`); :class:`Mesh` shapes carry their own texture as part of their
    trimesh visual instead.
    """

    finish: SurfaceFinish | None = None
    """
    How this shape's surface takes light, or ``None`` where nobody has stated it.

    ..note:: ``None`` is deliberately distinct from :attr:`SurfaceFinish.MATTE`, so a
        reader deciding how to look at the surface can tell a surface nobody described
        from one described as matte.
    """

    @property
    @abstractmethod
    def volume(self) -> float:
        """
        :return: The volume this shape encloses.

        ..note:: A primitive states the volume of the shape itself rather than of the
            mesh standing in for it, since a mesh only approximates a curved surface
            with a polygonal one and would report less than the shape holds.
        """

    @property
    @abstractmethod
    def local_frame_bounding_box(self) -> VolumetricBoundingBox:
        """
        Returns the bounding box of the shape.
        """

    @property
    @abstractmethod
    def mesh(self) -> trimesh.Trimesh:
        """
        The mesh object of the shape.

        This should be implemented by subclasses.
        """

    def mesh_in_frame(
        self, *, target_frame: KinematicStructureEntity
    ) -> trimesh.Trimesh:
        """
        :param target_frame: The kinematic structure entity to express the mesh
            relative to.
        :return: A copy of :attr:`mesh` transformed from this shape's own frame into
            *target_frame*.
        """
        world = self.origin.reference_frame._world
        world_mesh = self.mesh.copy()
        world_mesh.apply_transform(
            world.transform(
                spatial_object=self.origin, target_frame=target_frame
            ).to_np()
        )
        return world_mesh

    @classmethod
    def _serialized_fields(cls) -> list[Field]:
        """
        The fields a shape carries in its json: everything its constructor takes.
        """
        return [field_ for field_ in fields(cls) if field_.init]

    def to_json(self, **kwargs) -> dict[str, Any]:
        return {
            **super().to_json(**kwargs),
            **{
                field_.name: to_json(getattr(self, field_.name), **kwargs)
                for field_ in self._serialized_fields()
            },
        }

    @classmethod
    def _from_json(cls, *, data: dict[str, Any], **kwargs) -> Self:
        return cls(
            **{
                field_.name: from_json(data[field_.name], **kwargs)
                for field_ in cls._serialized_fields()
                if field_.name in data
            }
        )

    def __eq__(self, other: Shape) -> bool:
        """
        Two shapes are equal when their fields are, a field holding a transformation
        when its matrix is equal in value, whatever frames it names.
        """
        if not isinstance(other, self.__class__):
            return False
        for field_ in fields(self):
            self_value = getattr(self, field_.name)
            other_value = getattr(other, field_.name)
            if isinstance(self_value, HomogeneousTransformationMatrix3Dimensional):
                values_equal = np.allclose(self_value.to_np(), other_value.to_np())
            else:
                values_equal = self_value == other_value
            if not values_equal:
                return False
        return True

    def copy_without_reference_frame(self) -> Self:
        """
        Creates a copy of this shape without the reference frame.
        """
        new_origin = HomogeneousTransformationMatrix3Dimensional(
            self.origin.to_np(),
        )
        shape_props = fields(self)
        new_props = {
            f.name: deepcopy(getattr(self, f.name))
            for f in shape_props
            if f.name not in ["origin"]
        }
        return self.__class__(origin=new_origin, **new_props)

    def as_shape_collection(self) -> ShapeCollection:
        """
        Wraps this shape in a single-element shape collection anchored to its reference
        frame.
        """
        from semantic_digital_twin.world_description.shape_collection import (
            ShapeCollection,
        )

        return ShapeCollection(
            shapes=[self], reference_frame=self.origin.reference_frame
        )

    def recenter_origin(self) -> None:
        """
        Moves the origin so the shape's local-frame bounding box is centered on it.

        The translation is set to the negated bounding-box center while the origin's
        existing rotation is preserved, leaving the shape's geometry symmetric about its
        origin without re-orienting it.
        """
        bounding_box = self.local_frame_bounding_box
        center_x = (bounding_box.min_x + bounding_box.max_x) / 2
        center_y = (bounding_box.min_y + bounding_box.max_y) / 2
        center_z = (bounding_box.min_z + bounding_box.max_z) / 2
        self.origin = (
            HomogeneousTransformationMatrix3Dimensional.from_point_rotation_matrix(
                point=Point3Dimensional(-center_x, -center_y, -center_z),
                rotation_matrix=self.origin.rotation_matrix,
                reference_frame=self.origin.reference_frame,
            )
        )


# %% texture images shared between meshes


@dataclass(kw_only=True)
class DecodedTextureImages:
    """
    The decoded texture images of loaded meshes, one per distinct image content, kept
    only while a mesh uses it.
    """

    images_by_content: weakref.WeakValueDictionary[bytes, Image.Image] = field(
        default_factory=weakref.WeakValueDictionary
    )
    """
    Each image in use, keyed by a digest of its mode, size, palette, transparent colour
    and pixels.
    """

    def share_textures(self, *, material: Material) -> None:
        """
        Replaces every texture image of the material with the image in use that has the
        same content, so meshes painted with one texture hold it once. A material that
        is neither a :class:`SimpleMaterial` nor a :class:`PBRMaterial` stays as it is.

        :param material: The material of a loaded mesh, changed in place.
        """
        if isinstance(material, SimpleMaterial):
            material.image = self.image_in_use(image=material.image)
            return
        if not isinstance(material, PBRMaterial):
            return
        material.baseColorTexture = self.image_in_use(image=material.baseColorTexture)
        material.metallicRoughnessTexture = self.image_in_use(
            image=material.metallicRoughnessTexture
        )
        material.normalTexture = self.image_in_use(image=material.normalTexture)
        material.emissiveTexture = self.image_in_use(image=material.emissiveTexture)
        material.occlusionTexture = self.image_in_use(image=material.occlusionTexture)

    def image_in_use(self, *, image: Image.Image | None) -> Image.Image | None:
        """
        :param image: A decoded texture image, or ``None`` for a texture slot the
            material leaves empty.
        :return: The image in use with the content of ``image``, which becomes that
            image if none is in use yet; ``None`` if ``image`` is ``None``.
        """
        if image is None:
            return None
        content = hashlib.sha1(image.tobytes())
        # a palette image's pixels are palette indices, so equal pixels can differ in colour
        content.update(
            f"{image.mode}{image.size}{image.getpalette()}"
            f"{image.info.get('transparency')}".encode()
        )
        return self.images_by_content.setdefault(content.digest(), image)


# %% meshes


@dataclass(eq=False, kw_only=True)
class Mesh(Shape):
    """
    Abstract mesh class.

    Subclasses must provide a `mesh` property returning a trimesh.Trimesh.
    """

    decoded_texture_images: ClassVar[DecodedTextureImages] = DecodedTextureImages()
    """
    The texture images every mesh loaded in this process shares.
    """

    scale: Scale = field(default_factory=Scale)
    """
    Scale of the mesh.
    """

    filename: str = ""
    """
    Filename of the mesh.
    """

    file_T_mesh: HomogeneousTransformationMatrix3Dimensional = field(
        default_factory=HomogeneousTransformationMatrix3Dimensional
    )
    """
    The mesh's own frame in the coordinates its file stores the vertices in; the
    vertices are taken relative to it before :attr:`scale` stretches them along its
    axes. MJCF describes it by a mesh's ``refpos`` and ``refquat``.
    """

    @property
    def file_origin(self) -> HomogeneousTransformationMatrix3Dimensional:
        """
        Where to place the file's vertices, once :attr:`scale` stretched them along the
        file's axes, for them to lie where this mesh lies, relative to the frame
        :attr:`origin` is given in.

        :raises MeshFileNotPlaceableByAPose: If the mesh is turned within its file and
            scaled unevenly.
        """
        file_T_mesh = self.file_T_mesh.to_np()
        mesh_R_file = file_T_mesh[:3, :3].T
        scale = self.scale.to_np()
        if not np.allclose(mesh_R_file, np.eye(3)) and not np.allclose(scale, scale[0]):
            raise MeshFileNotPlaceableByAPose(file_name=self.filename, scale=scale)
        mesh_T_scaled_file = np.eye(4)
        mesh_T_scaled_file[:3, :3] = mesh_R_file
        mesh_T_scaled_file[:3, 3] = -scale * (mesh_R_file @ file_T_mesh[:3, 3])
        return HomogeneousTransformationMatrix3Dimensional(
            self.origin.to_np() @ mesh_T_scaled_file,
            reference_frame=self.origin.reference_frame,
        )

    @property
    def volume(self) -> float:
        """
        :return: The volume the mesh's surface encloses, which is meaningful only for a
            watertight mesh.
        """
        return self.mesh.volume

    @property
    def local_frame_bounding_box(self) -> VolumetricBoundingBox:
        """
        Returns the local bounding box of the mesh.

        The bounding box is axis-aligned and centered at the origin.
        """
        return VolumetricBoundingBox.from_mesh(mesh=self.mesh, origin=self.origin)

    @staticmethod
    def _load_in_meters(*, filename: str, process: bool = True) -> trimesh.Trimesh:
        """
        Load a mesh file, converting its coordinates to meters when the file declares
        the unit they are written in.

        A file that declares no unit is read as it is written, because there is nothing to
        convert from.

        ..note:: The scale a renderer applies on top of this must stay free of the
            conversion. RViz is handed the file itself and converts its units again.

        :param filename: The path of the mesh file.
        :param process: Whether trimesh merges vertices and drops degenerate faces.
        :return: The loaded mesh, measured in meters, without a copy of the raw file.
        """
        scene = trimesh.load_scene(filename, process=process)
        placements = [scene.graph[node] for node in scene.graph.nodes_geometry]
        # Merging the scene into one mesh copies even a file's only mesh twice, and
        # trimesh converts the colours of every copy, so a lone mesh in place is taken
        # as it is.
        if (
            len(placements) == 1
            and np.allclose(placements[0][0], np.eye(4))
            and isinstance(scene.geometry[placements[0][1]], trimesh.Trimesh)
        ):
            mesh = scene.geometry[placements[0][1]]
        else:
            mesh = scene.to_mesh()
        mesh.metadata.pop(TrimeshMetadataKey.RAW_PLY_FILE, None)
        if mesh.units is not None:
            mesh.convert_units("meters")
        return mesh

    @classmethod
    def _serialized_fields(cls) -> list[Field]:
        """
        A mesh carries its package URI or its geometry, in its own frame, rather than the
        file it was read from, which the process reading the json may not have.
        """
        return [
            field_
            for field_ in super()._serialized_fields()
            if field_.name not in ("filename", "file_T_mesh")
        ]

    def to_json(self, **kwargs) -> dict[str, Any]:
        """
        A mesh whose file lies in a ROS package is written as its :attr:`package_uri`
        and without its geometry, which the reader resolves in its own install.
        """
        package_uri = self.package_uri
        if package_uri is not None:
            return {
                **super().to_json(**kwargs),
                "package_uri": package_uri,
                "file_T_mesh": to_json(self.file_T_mesh, **kwargs),
            }
        # Serialize the unscaled geometry and the scale separately. This is the same
        # mesh :attr:`mesh` exposes, so a deserialized mesh reproduces the original
        # rather than a differently tessellated version of the same file.
        base_mesh = self.unscaled_mesh
        # Bake materials/textures down to per-vertex colors so the mesh's color
        # survives serialization (e.g. across the ROS world synchronizer).
        if isinstance(base_mesh.visual, TextureVisuals):
            base_mesh.visual = base_mesh.visual.to_color()
        geometry = _MeshGeometry(
            vertices=base_mesh.vertices.view(np.ndarray),
            faces=base_mesh.faces.view(np.ndarray),
            vertex_colors=(
                None
                if base_mesh.visual.kind is None
                else np.asarray(base_mesh.visual.vertex_colors)
            ),
        )
        return {**super().to_json(**kwargs), "mesh": to_json(geometry, **kwargs)}

    @classmethod
    def _from_json(cls, *, data: dict[str, Any], **kwargs: Any) -> Mesh:
        """
        Overrides :meth:`Shape._from_json` to read a mesh either from its package URI or
        from its serialized geometry.
        """
        if "package_uri" in data:
            mesh = super()._from_json(data=data, **kwargs)
            mesh.filename = data["package_uri"]
            mesh.file_T_mesh = from_json(data["file_T_mesh"], **kwargs)
            return mesh
        geometry = from_json(data["mesh"], **kwargs)
        # Recreate the trimesh without processing to preserve exact topology
        mesh = trimesh.Trimesh(
            vertices=geometry.vertices,
            faces=geometry.faces,
            vertex_colors=geometry.vertex_colors,
            process=False,
        )
        return cls.from_trimesh(
            mesh=mesh,
            origin=from_json(data["origin"], **kwargs),
            scale=from_json(data["scale"], **kwargs),
            finish=from_json(data.get("finish"), **kwargs),
        )

    @classmethod
    def add_uv(cls, *, mesh: trimesh.Trimesh, uv: np.ndarray) -> trimesh.Trimesh:
        """
        :return: A copy of ``mesh`` with the texture coordinates ``uv``, one per face
            corner, so each corner of each face gets a vertex of its own.
        """
        faces = mesh.faces
        vertices = mesh.vertices
        # 1. Expand vertices so each face corner gets its own vertex
        vertex_indices_expanded = faces.reshape(-1)  # (F*3,)
        vertices_new = vertices[vertex_indices_expanded]  # (F*3, 3)

        # 2. New faces are just 0..F*3-1 reshaped into triples
        faces_new = np.arange(len(vertices_new), dtype=np.int64).reshape(-1, 3)

        # 3. Create mesh with expanded vertices
        mesh = trimesh.Trimesh(vertices=vertices_new, faces=faces_new, process=False)
        mesh.visual = TextureVisuals(uv=uv)
        return mesh

    @classmethod
    def add_texture(
        cls, *, mesh: trimesh.Trimesh, texture_file_path: str
    ) -> trimesh.Trimesh:
        """
        Paints a UV-mapped mesh with a texture, showing the texture's colours as they
        are.

        :param mesh: The mesh to paint; it carries UV coordinates.
        :param texture_file_path: The texture image.
        :return: ``mesh``, painted.
        """
        image = Image.open(texture_file_path)
        material_name = os.path.splitext(os.path.basename(texture_file_path))[0]
        mesh.visual.material = SimpleMaterial(
            name=material_name, image=image, diffuse=Color().to_rgba()
        )
        return mesh

    def scale_mesh(self, *, scale: Scale) -> trimesh.Trimesh:
        """
        Scales the mesh according to the given scale.

        :param scale: The scale of the mesh.
        :return: A scaled mesh object.
        """
        copy_mesh = deepcopy(self.mesh)
        copy_mesh.apply_scale(scale.to_np())
        return copy_mesh

    @property
    def local_file(self) -> Path:
        """
        The mesh's file on this machine.

        A :attr:`filename` naming a file this machine does not hold is answered by
        whichever registered source claims it, which copies it here first. The material
        and texture files the mesh refers to by name sit beside the answer.
        """
        return MeshFileSources().resolve(uri=self.filename)

    @property
    def package_uri(self) -> str | None:
        """
        The ``package://`` URI of the mesh's file, which every machine resolves in its
        own install, or ``None`` when the file lies in no package's share directory.
        """
        if self.filename.startswith("package://"):
            return self.filename
        parts = self.local_file.parts
        if "share" not in parts[:-2]:
            return None
        share_index = len(parts) - 1 - parts[::-1].index("share")
        return "package://" + "/".join(parts[share_index + 1 :])

    @property
    def stored_mesh(self) -> trimesh.Trimesh:
        """
        The mesh with exactly the vertices and faces its file stores, before this
        shape's scale is applied. Its texture images are shared with every loaded mesh
        painted with the same images.
        """
        mesh = self._load_in_meters(filename=str(self.local_file), process=False)
        if isinstance(mesh.visual, TextureVisuals):
            self.decoded_texture_images.share_textures(material=mesh.visual.material)
        return mesh

    @property
    def unscaled_mesh(self) -> trimesh.Trimesh:
        """
        The mesh :attr:`stored_mesh` describes, in the mesh's own frame
        :attr:`file_T_mesh`, with its duplicate vertices welded unless it is coloured
        per vertex, before this shape's scale is applied.
        """
        mesh = self.stored_mesh
        mesh.apply_transform(np.linalg.inv(self.file_T_mesh.to_np()))
        if mesh.visual.kind != "vertex":
            # Welding duplicate vertices is what makes a mesh watertight, which volume
            # and boolean operations require; formats like STL give every face its own
            # vertices, so unwelded nothing is a volume. Welding groups by position and
            # UV only, so it silently merges vertices that differ just in color --
            # hence it is skipped for per-vertex coloured meshes, whose vertices are
            # already the ones that were serialized.
            mesh.merge_vertices()
        return mesh

    @cached_property
    def mesh(self) -> trimesh.Trimesh:
        """
        The mesh object.
        """
        mesh = self.unscaled_mesh
        mesh.apply_scale(self.scale.to_np())
        # Apply the shape's color only when it was explicitly set, so a mesh's own
        # materials or per-vertex colors (e.g. from a .dae or from serialization)
        # are preserved by default. dye_shapes still works as it sets a color.
        if self.color != Color():
            mesh.visual.vertex_colors = trimesh.visual.color.to_rgba(
                self.color.to_rgba()
            )
        return mesh

    @cached_property
    def is_textured(self) -> bool:
        """
        Whether the mesh's file paints its surface with a texture.

        Answering it leaves :attr:`mesh` unloaded and the textures of the file's parts
        unmerged.
        """
        file_scene = trimesh.load_scene(str(self.local_file), process=False)
        return any(
            isinstance(part.visual, TextureVisuals)
            for part in file_scene.geometry.values()
        )

    @classmethod
    def from_file(
        cls, *, file_path: str, texture_file_path: str | None = None, **kwargs: Any
    ) -> Mesh:
        """
        Create a Mesh from a file path.

        :param file_path: Path to the mesh file.
        :param texture_file_path: Optional path to the texture file.
        :return: Mesh object.
        """
        file_mesh = cls(filename=file_path, **kwargs)
        if texture_file_path is not None:
            file_mesh.mesh = cls.add_texture(
                mesh=file_mesh.mesh, texture_file_path=texture_file_path
            )
        return file_mesh

    @classmethod
    def from_ply_file(
        cls,
        *,
        ply_file_path: str,
        texture_file_path: str | None = None,
        origin: HomogeneousTransformationMatrix3Dimensional | None = None,
        scale: Scale | None = None,
    ) -> Mesh:
        """
        Create a Mesh from a PLY file path and an optional texture file path.

        Ply files are not supported by RViz2, so we need to convert them to OBJ files
        with the textures intact.
        """
        texture_image = Image.open(texture_file_path)
        ply_file = PlyData.read(ply_file_path)
        # Raw data
        vertices = np.stack(
            [ply_file["vertex"]["x"], ply_file["vertex"]["y"], ply_file["vertex"]["z"]],
            axis=-1,
        )

        texture_coordinates = np.stack(
            [ply_file["texcoord"]["s"], ply_file["texcoord"]["t"]], axis=-1
        )

        faces = np.stack([np.array(f["vertex_indices"]) for f in ply_file["face"]])
        texture_coordinate_indices = np.stack(
            [np.array(f["texcoord_indices"]) for f in ply_file["face"]]
        )

        # Build per-vertex UV by unpacking face-corner UVs
        # texture_coordinate_indices[f, c] -> index into texture_coordinates for face f, corner c
        uv_per_corner = texture_coordinates[texture_coordinate_indices]

        vertices_unindexed = vertices[faces.reshape(-1)]
        uv_unindexed = uv_per_corner.reshape(-1, 2)
        faces_new = np.arange(len(vertices_unindexed)).reshape(-1, 3)

        mesh = trimesh.Trimesh(
            vertices=vertices_unindexed,
            faces=faces_new,
            visual=trimesh.visual.TextureVisuals(uv=uv_unindexed, image=texture_image),
        )

        return Mesh.from_trimesh(
            mesh=mesh,
            origin=origin,
            scale=scale,
            file_type=MeshFileFormat.OBJ,
            texture_file_path=texture_file_path,
        )

    @classmethod
    def from_trimesh(
        cls,
        *,
        mesh: trimesh.Trimesh,
        origin: HomogeneousTransformationMatrix3Dimensional | None = None,
        scale: Scale | None = None,
        uv: np.ndarray | None = None,
        texture_file_path: str | None = None,
        directory: Path | None = None,
        file_type: MeshFileFormat = MeshFileFormat.GLB,
        finish: SurfaceFinish | None = None,
    ) -> Mesh:
        """
        Create a Mesh by exporting a trimesh to a file.

        The mesh is written into a directory of its own, so a material or texture written
        beside it cannot collide with another export's.

        ..warning:: Without an explicit directory the file lives only as long as this
            process. Such a path must not be stored in anything that outlives it.

        :param mesh: The mesh to export.
        :param origin: Origin of the mesh.
        :param scale: Scale of the mesh.
        :param uv: UV coordinates to apply before exporting.
        :param texture_file_path: Path of a texture to apply before exporting.
        :param directory: Where to place the mesh's own directory inside of /tmp, defaulting to a root
            that is removed when this process exits.
        :param file_type: Format to export the mesh in.
        :param finish: How the exported mesh's surface takes light.
        :return: Mesh reading from the exported file.
        """
        file_type = file_type.lower()
        if origin is None:
            origin = HomogeneousTransformationMatrix3Dimensional()
        if scale is None:
            scale = Scale()
        if uv is not None:
            mesh = cls.add_uv(mesh=mesh, uv=uv)
        if texture_file_path is not None:
            mesh = cls.add_texture(mesh=mesh, texture_file_path=texture_file_path)

        mesh_directory = (
            MeshFileStorage().allocate_directory()
            if directory is None
            else MeshFileStorage.create_mesh_directory(parent=Path(directory))
        )
        mesh_file_path = mesh_directory / f"{mesh_directory.name}.{file_type}"

        try:
            mesh.export(str(mesh_file_path), file_type=file_type)
        except Exception:
            shutil.rmtree(mesh_directory, ignore_errors=True)
            raise

        return cls(
            origin=origin,
            scale=scale,
            filename=str(mesh_file_path),
            finish=finish,
        )

    @classmethod
    def box(
        cls,
        *,
        extents: tuple[float, float, float] = (1.0, 1.0, 1.0),
        origin: HomogeneousTransformationMatrix3Dimensional | None = None,
        scale: Scale | None = None,
    ) -> Mesh:
        """
        Create a box-shaped Mesh.

        :param extents: Side lengths of the box along x, y, z.
        :param origin: Origin of the mesh.
        :param scale: Scale of the mesh.
        :return: Mesh wrapping a box trimesh.
        """
        return cls.from_trimesh(
            mesh=trimesh.creation.box(extents=extents),
            origin=origin,
            scale=scale,
        )

    @classmethod
    def triangular_prism(
        cls,
        *,
        side: float,
        height: float,
        origin: HomogeneousTransformationMatrix3Dimensional | None = None,
    ) -> Mesh:
        """
        Create an upright prism of equilateral cross-section, its apex pointing along +x.

        The prism is centred on the middle of its bounding box rather than on its
        centroid, so its flat face and its apex stand equally far from its origin.

        :param side: Side of the triangular cross-section.
        :param height: Height of the prism along z.
        :param origin: Origin of the mesh.
        :return: Mesh wrapping the prism.
        """
        circumradius = side / math.sqrt(3)
        inradius = side / (2 * math.sqrt(3))
        outline = np.array(
            [[circumradius, 0.0], [-inradius, side / 2], [-inradius, -side / 2]]
        )
        solid = trimesh.creation.extrude_triangulation(
            vertices=outline, faces=np.array([[0, 1, 2]]), height=height
        )
        solid.apply_translation([-(circumradius - inradius) / 2, 0.0, -height / 2])
        return cls.from_trimesh(mesh=solid, origin=origin)

    @classmethod
    def from_vertices_and_faces(
        cls,
        *,
        vertices: np.ndarray,
        faces: np.ndarray,
        origin: np.ndarray,
        scale: np.ndarray,
        uv: np.ndarray | None = None,
        texture_file_path: str | None = None,
    ) -> Mesh:
        """
        Create a mesh from vertices, faces, origin, and scale.

        :param vertices: Vertices of the mesh.
        :param faces: Faces of the mesh.
        :param origin: Origin of the mesh.
        :param scale: Scale of the mesh.
        :param uv: Optional UV coordinates.
        :return: Mesh object.
        """
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
        return cls.from_trimesh(
            mesh=mesh,
            origin=origin,
            scale=scale,
            uv=uv,
            texture_file_path=texture_file_path,
        )

    @classmethod
    def from_3d_points(
        cls,
        *,
        points_3d: list[Point3Dimensional],
        reference_frame: KinematicStructureEntity | None = None,
        minimum_thickness: float = 0.005,
        singular_value_ratio_tolerance: float = 1e-7,
    ) -> Self:
        """
        Constructs a Region from a list of 3D points by creating a convex hull around
        them. The points are analyzed to determine if they are approximately planar. If
        they are, a minimum thickness is added to ensure the region has a non-zero
        volume.

        :param name: Prefixed name for the region.
        :param points_3d: List of 3D points.
        :param reference_frame: Optional reference frame.
        :param minimum_thickness: Minimum thickness to add if points are near-planar.
        :param singular_value_ratio_tolerance: Tolerance for determining planarity based
            on singular value ratio.
        :return: Region object.
        """
        points = np.asarray([point.to_np()[:3] for point in points_3d], dtype=float)
        points = np.unique(points, axis=0)
        minimum_point_count = 3
        if len(points) < minimum_point_count:
            raise TooFewRegionPointsError(
                unique_point_count=len(points), minimum_point_count=minimum_point_count
            )

        centered_points = points - points.mean(axis=0, keepdims=True)
        assert np.any(centered_points), "Points must not be all identical."

        # We compute the principal axes of the point cloud using SVD.
        # This allows us to reason about the geometric thickness of our point cloud.
        # The axis with the smallest variance, located at the last index if our `principal_axis` is our `normal`
        # indicating the direction of the region's thickness.
        _, variance, principal_axis = np.linalg.svd(
            centered_points, full_matrices=False
        )
        smallest_variance_axis = principal_axis[-1]  # this is our normal
        unit_vector_normal = smallest_variance_axis / np.linalg.norm(
            smallest_variance_axis
        )

        # We compute the thickness, peak-to-peak (max - min), along the normal direction, to get the thickness of
        # the region.
        thickness_in_normal_direction = np.ptp(centered_points @ unit_vector_normal)
        is_near_planar = (
            variance[0] > 0
            and variance[-1] / variance[0] < singular_value_ratio_tolerance
        )
        thickness_padding = (
            minimum_thickness / 2
            if thickness_in_normal_direction < minimum_thickness or is_near_planar
            else 0.0
        )

        # We do not provide any 2d shapes, since they would be very weird to handle with raytracing etc.
        # Thus we decided that in near-planar cases we add a minimum thickness to ensure we get a 3d shape.
        if thickness_padding > 0:
            P_aug = np.vstack(
                [
                    centered_points + thickness_padding * unit_vector_normal,
                    centered_points - thickness_padding * unit_vector_normal,
                ]
            )
        else:
            P_aug = centered_points

        hull = trimesh.points.PointCloud(P_aug).convex_hull
        hull.remove_unreferenced_vertices()
        hull.update_faces(hull.nondegenerate_faces())
        hull.process()

        return cls.from_trimesh(
            mesh=hull,
            origin=HomogeneousTransformationMatrix3Dimensional(
                reference_frame=reference_frame
            ),
        )

    @classmethod
    def project_texture_coordinates(
        cls,
        *,
        mesh: trimesh.Trimesh,
        projection_axis: np.ndarray,
        scale: np.ndarray,
    ) -> trimesh.Trimesh:
        """
        Generate texture coordinates by projecting vertices along an axis and normalizing by scale.
        This prepares the mesh for rendering with a texture map using
        `UV mapping <https://en.wikipedia.org/wiki/UV_mapping>`_.

        :param mesh: The mesh to apply UVs to.
        :param projection_axis: A (3,) array representing the axis to project along (e.g., [0, 0, 1] for Z).
        :param scale: A (3,) array for normalizing the UV coordinates (e.g., dimensions of the box).
        :return: A new mesh with UV coordinates and expanded vertices.
        """
        # Expand vertices for each face corner
        faces = mesh.faces.reshape(-1)
        vertices = mesh.vertices[faces]

        # Identify the two axes perpendicular to the projection axis
        # This is a simplified version for axis-aligned projections (X, Y, or Z)
        axes = np.where(projection_axis == 0)[0]
        if len(axes) != 2:
            # Fallback or more complex logic for non-axis-aligned projections could go here
            axes = [0, 1] if projection_axis[2] != 0 else [0, 2]

        # Calculate UVs by projecting and normalizing
        uv = np.zeros((len(vertices), 2))
        uv[:, 0] = (vertices[:, axes[0]] / scale[axes[0]]) + 0.5
        uv[:, 1] = (vertices[:, axes[1]] / scale[axes[1]]) + 0.5

        return cls.add_uv(mesh=mesh, uv=uv)


@dataclass(eq=False, kw_only=True)
class Sphere(Shape):
    """
    A sphere shape.
    """

    radius: float = 0.5
    """
    Radius of the sphere.
    """

    @property
    def volume(self) -> float:
        return 4.0 / 3.0 * math.pi * self.radius**3

    @property
    def mesh(self) -> trimesh.Trimesh:
        """
        Returns a trimesh object representing the sphere.
        """
        mesh = trimesh.creation.icosphere(subdivisions=2, radius=self.radius)
        mesh.visual.vertex_colors = trimesh.visual.color.to_rgba(self.color.to_rgba())
        return mesh

    @property
    def local_frame_bounding_box(self) -> VolumetricBoundingBox:
        """
        Returns the bounding box of the sphere.
        """
        return VolumetricBoundingBox(
            min_x=-self.radius,
            min_y=-self.radius,
            min_z=-self.radius,
            max_x=self.radius,
            max_y=self.radius,
            max_z=self.radius,
            origin=self.origin,
        )


@dataclass(eq=False, kw_only=True)
class Cylinder(Shape):
    """
    A cylinder shape.
    """

    width: float = 0.5
    height: float = 0.5

    @property
    def radius(self) -> float:
        """
        :return: Radius of the circle the cylinder's width spans.
        """
        return self.width / 2.0

    @property
    def volume(self) -> float:
        return math.pi * self.radius**2 * self.height

    @property
    def mesh(self) -> trimesh.Trimesh:
        """
        Returns a trimesh object representing the cylinder.
        """
        mesh = trimesh.creation.cylinder(
            radius=self.radius, height=self.height, sections=16
        )
        mesh.visual.vertex_colors = trimesh.visual.color.to_rgba(self.color.to_rgba())
        return mesh

    @property
    def local_frame_bounding_box(self) -> VolumetricBoundingBox:
        """
        Returns the bounding box of the cylinder.

        The bounding box is axis-aligned and centered at the origin.
        """
        half_width = self.width / 2
        half_height = self.height / 2
        return VolumetricBoundingBox(
            min_x=-half_width,
            min_y=-half_width,
            min_z=-half_height,
            max_x=half_width,
            max_y=half_width,
            max_z=half_height,
            origin=self.origin,
        )


@dataclass(eq=False, kw_only=True)
class Box(Shape):
    """
    A box shape.

    Pivot point is at the center of the box.
    """

    scale: Scale = field(default_factory=Scale)

    @property
    def volume(self) -> float:
        return self.scale.x * self.scale.y * self.scale.z

    @property
    def mesh(self) -> trimesh.Trimesh:
        """
        Returns a trimesh object representing the box.

        The box is centered at the origin and has the specified scale.
        """
        mesh = trimesh.creation.box(extents=(self.scale.x, self.scale.y, self.scale.z))
        mesh.visual.vertex_colors = trimesh.visual.color.to_rgba(self.color.to_rgba())
        return mesh

    @property
    def local_frame_bounding_box(self) -> VolumetricBoundingBox:
        """
        Returns the local bounding box of the box.

        The bounding box is axis-aligned and centered at the origin.
        """
        half_x = self.scale.x / 2
        half_y = self.scale.y / 2
        half_z = self.scale.z / 2
        return VolumetricBoundingBox(
            min_x=-half_x,
            min_y=-half_y,
            min_z=-half_z,
            max_x=half_x,
            max_y=half_y,
            max_z=half_z,
            origin=self.origin,
        )


@dataclass(kw_only=True)
class CoordinateBounds(Bounds[npt.NDArray[np.float64]]):
    """
    Bounds whose corners are plain coordinate vectors, one coordinate per axis.
    """

    def clip_segment(
        self, *, start: npt.NDArray[np.float64], direction: npt.NDArray[np.float64]
    ) -> SimpleInterval | None:
        """
        Clip the parametrized segment ``start + t * direction`` (``t`` in ``[0, 1]``)
        against this region, using the slab method.

        .. note::
            ``start``/``direction`` are plain arrays rather than :class:`Point3Dimensional`/
            :class:`Vector3Dimensional` on purpose: this runs once per graph node on every
            collision check, and :class:`Point3Dimensional`/:class:`Vector3Dimensional` arithmetic pays a
            symbolic (casadi) cost on every access. Callers should convert to arrays
            once before looping, not per call.

        :param start: The segment's start point.
        :param direction: The vector from the segment's start to its end.
        :return: The sub-interval of ``t`` for which the segment lies inside this
            region, or None if the segment misses it entirely.
        """
        t_min, t_max = 0.0, 1.0
        for coordinate, delta, lower, upper in zip(
            start, direction, self.lower, self.upper
        ):
            if abs(delta) < 1e-12:
                if coordinate < lower or coordinate > upper:
                    return None
                continue
            t_enter = (lower - coordinate) / delta
            t_exit = (upper - coordinate) / delta
            if t_enter > t_exit:
                t_enter, t_exit = t_exit, t_enter
            t_min = max(t_min, t_enter)
            t_max = min(t_max, t_exit)
            if t_min > t_max:
                return None
        return SimpleInterval.from_data(
            lower=t_min, upper=t_max, left=Bound.CLOSED, right=Bound.CLOSED
        )


PointT = TypeVar("PointT", bound=Point)
"""
The point type an :class:`AxisAlignedBox` subclass is asked about --
:class:`~krrood_spatial_math.spatial_types.Point3Dimensional` for a box expressed over
three axes, :class:`~krrood_spatial_math.spatial_types_2_dimensional.Point2Dimensional` for one
expressed over a plane.
"""


@dataclass(eq=False, kw_only=True)
class AxisAlignedBox(BoundsInterface[PointT], ABC):
    """
    Shared behaviour for an axis-aligned box expressed over a fixed set of spatial axes.

    :class:`VolumetricBoundingBox` and :class:`PlanarBoundingBox` differ only in which axes they
    cover -- x, y, z versus x, y. Everything that depends only on that set of axes is
    implemented here once; each subclass keeps its own fields (their count differs) and
    the extras that are genuinely dimension-specific (``bloat``, ``dimensions``,
    ``center``, ...).
    """

    @staticmethod
    def _interval(
        *, minimum: float, maximum: float, origin_component: Any
    ) -> SimpleInterval:
        """
        :param minimum: The lower bound, relative to ``origin_component``.
        :param maximum: The upper bound, relative to ``origin_component``.
        :param origin_component: The origin's coordinate along this axis.
        :return: The absolute interval this axis spans.
        """
        return SimpleInterval.from_data(
            lower=float(origin_component + minimum),
            upper=float(origin_component + maximum),
            left=Bound.CLOSED,
            right=Bound.CLOSED,
        )

    @classmethod
    @abstractmethod
    def axes(cls) -> tuple[SpatialVariables, ...]:
        """
        :return: The spatial axes this box type is expressed over, in a fixed order
            matching :attr:`_ordered_intervals`.
        """
        raise NotImplementedError

    @property
    @abstractmethod
    def _ordered_intervals(self) -> tuple[SimpleInterval, ...]:
        """
        :return: This box's interval along each of :meth:`axes`, in the same order.
        """
        raise NotImplementedError

    @classmethod
    def dimensionality(cls) -> int:
        """
        :return: The number of spatial axes this box type is expressed over.
        """
        return len(cls.axes())

    @abstractmethod
    def contains(self, *, point: PointT) -> bool:
        """
        Check whether this box contains a point.

        :param point: The point to check, in any reference frame.
        :return: True if the box contains the point.
        """
        raise NotImplementedError

    @abstractmethod
    def get_points(self) -> list[PointT]:
        """
        :return: This box's corners, in its own local frame.
        """
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def from_simple_event(
        cls,
        *,
        simple_event: SimpleEvent,
        origin: HomogeneousTransformationMatrix3Dimensional,
    ) -> list[Self]:
        """
        Create a list of bounding boxes from a simple random event.

        :param simple_event: The random event.
        :param origin: The origin of the intersection.
        :return: The list of bounding boxes.
        """
        raise NotImplementedError

    @property
    def simple_event(self) -> SimpleEvent:
        """
        :return: The bounding box as a random event.
        """
        return SimpleEvent.from_data(
            {
                axis.value: interval
                for axis, interval in zip(self.axes(), self._ordered_intervals)
            }
        )

    @property
    def lower(self) -> PointT:
        """
        The corner of this box at the lower end of every axis.
        """
        return self._corner_at(
            coordinates=[interval.lower for interval in self._ordered_intervals]
        )

    @property
    def upper(self) -> PointT:
        """
        The corner of this box at the upper end of every axis.
        """
        return self._corner_at(
            coordinates=[interval.upper for interval in self._ordered_intervals]
        )

    def _corner_at(self, *, coordinates: list[float]) -> PointT:
        """
        :param coordinates: The corner's coordinate along each of :meth:`axes`.
        :return: The corner, in the reference frame of the box's origin.
        """
        point_type = self.get_type_of_generic_parameter(parameter=PointT)
        return point_type(*coordinates, reference_frame=self.origin.reference_frame)

    def to_array_bounds(self) -> CoordinateBounds:
        """
        Express this bounding box's lower and upper corners as plain-float vectors.

        Array-based, not ``Point3Dimensional``-based, for the same reason as
        :meth:`from_array_bounds`: :meth:`~semantic_digital_twin.world_description.graph_of_convex_sets.boxes.GraphOfBoundingBoxes.calculate_connectivity`
        reads these generically across dimensionality, and a 2D box has no ``Point3Dimensional``
        corners of its own.

        :return: The corners, in the same frame as ``origin``.
        """
        intervals = self._ordered_intervals
        lower = np.array([interval.lower for interval in intervals], dtype=np.float64)
        upper = np.array([interval.upper for interval in intervals], dtype=np.float64)
        return CoordinateBounds(lower=lower, upper=upper)

    @classmethod
    def from_array_bounds(
        cls,
        *,
        lower: npt.NDArray[np.float64],
        upper: npt.NDArray[np.float64],
        origin: HomogeneousTransformationMatrix3Dimensional,
    ) -> Self:
        """
        Rebuild a bounding box from the plain-float corners :meth:`to_array_bounds`
        returns.

        Array-based rather than ``Point3Dimensional``-based on purpose:
        :meth:`~semantic_digital_twin.world_description.graph_of_convex_sets.boxes.GraphOfBoundingBoxes.calculate_connectivity`
        uses this to rebuild a box generically across dimensionality, and a 2D box has
        no ``Point3Dimensional`` corners to build from.

        :param lower: The lower corner.
        :param upper: The upper corner.
        :param origin: The origin of the bounding box.
        :return: The bounding box.
        """
        return cls(
            **{f"min_{axis.name}": value for axis, value in zip(cls.axes(), lower)},
            **{f"max_{axis.name}": value for axis, value in zip(cls.axes(), upper)},
            origin=origin,
        )

    def transform_to_origin(
        self, *, reference_T_new_origin: HomogeneousTransformationMatrix3Dimensional
    ) -> Self:
        """
        Transform the bounding box to a different reference frame.

        :param reference_T_new_origin: The origin to express the box relative to.
        :return: The box, re-expressed relative to ``reference_T_new_origin``.
        """
        reference_T_new_origin = HomogeneousTransformationMatrix3Dimensional(
            data=reference_T_new_origin.to_np(),
            reference_frame=reference_T_new_origin.reference_frame,
        )

        new_origin_reference_T_self = self.origin.reference_frame._world.transform(
            spatial_object=self.origin,
            target_frame=reference_T_new_origin.reference_frame,
        )

        self_T_new_pose = reference_T_new_origin.inverse() @ new_origin_reference_T_self

        list_self_T_corner = [
            HomogeneousTransformationMatrix3Dimensional.from_point_rotation_matrix(
                point=corner.to_point_3_dimensional()
                if isinstance(corner, Point2Dimensional)
                else corner
            ).to_np()
            for corner in self.get_points()
        ]

        list_reference_T_corner = [
            self_T_new_pose.to_np() @ self_T_corner
            for self_T_corner in list_self_T_corner
        ]

        dimensionality = len(self.axes())
        list_reference_P_corner = [
            reference_T_corner[:dimensionality, 3:]
            for reference_T_corner in list_reference_T_corner
        ]

        min_corner = np.min(list_reference_P_corner, axis=0).flatten()
        max_corner = np.max(list_reference_P_corner, axis=0).flatten()

        return self.__class__.from_array_bounds(
            lower=min_corner, upper=max_corner, origin=reference_T_new_origin
        )

    def intersection_with(self, *, other: Self) -> Self | None:
        """
        Compute the intersection of two bounding boxes.

        :param other: The other bounding box.
        :return: The intersection of the two bounding boxes or None if they do not
            intersect.
        """
        other_in_same_frame = other.transform_to_origin(
            reference_T_new_origin=self.origin
        )
        result = self.simple_event.intersection_with(
            other=other_in_same_frame.simple_event
        )
        if result.is_empty():
            return None
        return self.__class__.from_simple_event(
            simple_event=result, origin=self.origin
        )[0]


@dataclass(eq=False, kw_only=True)
class VolumetricBoundingBox(AxisAlignedBox[Point3Dimensional]):
    """
    An axis-aligned box in three-dimensional space.
    """

    min_x: float
    """
    The minimum x-coordinate of the bounding box, relative to the origin.
    """

    min_y: float
    """
    The minimum y-coordinate of the bounding box, relative to the origin.
    """

    min_z: float
    """
    The minimum z-coordinate of the bounding box, relative to the origin.
    """

    max_x: float
    """
    The maximum x-coordinate of the bounding box, relative to the origin.
    """

    max_y: float
    """
    The maximum y-coordinate of the bounding box, relative to the origin.
    """

    max_z: float
    """
    The maximum z-coordinate of the bounding box, relative to the origin.
    """

    origin: HomogeneousTransformationMatrix3Dimensional
    """
    The origin of the bounding box.
    """

    def __hash__(self):
        # The hash should be this since comparing those via hash is checking if those are the same and not just equal
        return hash(
            (self.min_x, self.min_y, self.min_z, self.max_x, self.max_y, self.max_z)
        )

    @classmethod
    def axes(cls) -> tuple[SpatialVariables, ...]:
        return (SpatialVariables.x, SpatialVariables.y, SpatialVariables.z)

    @property
    def _ordered_intervals(self) -> tuple[SimpleInterval, ...]:
        return (self.x_interval, self.y_interval, self.z_interval)

    @property
    def x_interval(self) -> SimpleInterval:
        """
        :return: The x interval of the bounding box.
        """
        return self._interval(
            minimum=self.min_x, maximum=self.max_x, origin_component=self.origin.x
        )

    @property
    def y_interval(self) -> SimpleInterval:
        """
        :return: The y interval of the bounding box.
        """
        return self._interval(
            minimum=self.min_y, maximum=self.max_y, origin_component=self.origin.y
        )

    @property
    def z_interval(self) -> SimpleInterval:
        """
        :return: The z interval of the bounding box.
        """
        return self._interval(
            minimum=self.min_z, maximum=self.max_z, origin_component=self.origin.z
        )

    @property
    def scale(self) -> Scale:
        """
        :return: The scale of the bounding box.
        """
        return Scale(x=self.depth, y=self.width, z=self.height)

    @property
    def depth(self) -> float:
        return self.max_x - self.min_x

    @property
    def height(self) -> float:
        return self.max_z - self.min_z

    @property
    def width(self) -> float:
        return self.max_y - self.min_y

    @property
    def volume(self) -> float:
        """
        :return: The volume the bounding box encloses.
        """
        return self.depth * self.width * self.height

    @property
    def dimensions(self) -> list[float]:
        """
        :return: The dimensions of the bounding box as a list [width, depth, height].
        """
        return [self.depth, self.width, self.height]

    @property
    def center(self) -> Point3Dimensional:
        """
        :return: The center point of the bounding box, in the same frame as ``origin``.
        """
        return Point3Dimensional(
            self.x_interval.center(),
            self.y_interval.center(),
            self.z_interval.center(),
            reference_frame=self.origin.reference_frame,
        )

    def bloat(
        self, *, x_amount: float = 0.0, y_amount: float = 0, z_amount: float = 0
    ) -> VolumetricBoundingBox:
        """
        Enlarges the bounding box by a given amount in all dimensions.

        :param x_amount: The amount to adjust minimum and maximum x-coordinates
        :param y_amount: The amount to adjust minimum and maximum y-coordinates
        :param z_amount: The amount to adjust minimum and maximum z-coordinates
        :return: New enlarged bounding box
        """
        return self.__class__(
            min_x=self.min_x - x_amount,
            min_y=self.min_y - y_amount,
            min_z=self.min_z - z_amount,
            max_x=self.max_x + x_amount,
            max_y=self.max_y + y_amount,
            max_z=self.max_z + z_amount,
            origin=self.origin,
        )

    def contains(self, *, point: Point3Dimensional) -> bool:
        """
        Check if the bounding box contains a point.
        """
        point_in_bb = point.reference_frame._world.transform(
            spatial_object=point, target_frame=self.origin.reference_frame
        )
        x, y, z = (float(point_in_bb.x), float(point_in_bb.y), float(point_in_bb.z))
        return self.simple_event.contains(item=(x, y, z))

    @classmethod
    def from_simple_event(
        cls,
        *,
        simple_event: SimpleEvent,
        origin: HomogeneousTransformationMatrix3Dimensional,
    ) -> list[Self]:
        """
        Create a list of bounding boxes from a simple random event.

        :param simple_event: The random event.
        :param origin: The origin of the intersection.
        :return: The list of bounding boxes.
        """
        result = []
        for x, y, z in itertools.product(
            simple_event[SpatialVariables.x.value].simple_sets,
            simple_event[SpatialVariables.y.value].simple_sets,
            simple_event[SpatialVariables.z.value].simple_sets,
        ):
            result.append(
                cls(
                    min_x=x.lower,
                    min_y=y.lower,
                    min_z=z.lower,
                    max_x=x.upper,
                    max_y=y.upper,
                    max_z=z.upper,
                    origin=origin,
                )
            )
        return result

    def enlarge(
        self,
        *,
        min_x: float = 0.0,
        min_y: float = 0,
        min_z: float = 0,
        max_x: float = 0.0,
        max_y: float = 0.0,
        max_z: float = 0.0,
    ):
        """
        Enlarge the axis-aligned bounding box by a given amount in-place.

        :param min_x: The amount to enlarge the minimum x-coordinate
        :param min_y: The amount to enlarge the minimum y-coordinate
        :param min_z: The amount to enlarge the minimum z-coordinate
        :param max_x: The amount to enlarge the maximum x-coordinate
        :param max_y: The amount to enlarge the maximum y-coordinate
        :param max_z: The amount to enlarge the maximum z-coordinate
        """
        self.min_x -= min_x
        self.min_y -= min_y
        self.min_z -= min_z
        self.max_x += max_x
        self.max_y += max_y
        self.max_z += max_z

    def enlarge_all(self, *, amount: float) -> None:
        """
        Enlarge the axis-aligned bounding box in all dimensions by a given amount in-
        place.

        :param amount: The amount to enlarge the bounding box
        """
        self.enlarge(
            min_x=amount,
            min_y=amount,
            min_z=amount,
            max_x=amount,
            max_y=amount,
            max_z=amount,
        )

    @classmethod
    def from_mesh(
        cls,
        *,
        mesh: trimesh.Trimesh,
        origin: HomogeneousTransformationMatrix3Dimensional,
    ) -> Self:
        """
        Create a bounding box from a trimesh object.

        :param mesh: The trimesh object.
        :param origin: The origin of the bounding box.
        :return: The bounding box.
        """
        bounds = mesh.bounds
        return cls(
            min_x=bounds[0][0],
            min_y=bounds[0][1],
            min_z=bounds[0][2],
            max_x=bounds[1][0],
            max_y=bounds[1][1],
            max_z=bounds[1][2],
            origin=origin,
        )

    def get_points(self) -> list[Point3Dimensional]:
        """
        Get the 8 corners of the bounding box as Point3Dimensional objects.

        :return: A list of Point3Dimensional objects representing the corners of the bounding box.
        """
        return [
            Point3Dimensional(x, y, z)
            for x in (self.min_x, self.max_x)
            for y in (self.min_y, self.max_y)
            for z in (self.min_z, self.max_z)
        ]

    @classmethod
    def from_min_max(
        cls,
        *,
        min_point: Point3Dimensional,
        max_point: Point3Dimensional,
        origin: HomogeneousTransformationMatrix3Dimensional,
    ) -> Self:
        """
        Set the axis-aligned bounding box from a minimum and maximum point.

        :param min_point: The minimum point
        :param max_point: The maximum point
        """
        if min_point.reference_frame != max_point.reference_frame:
            raise ReferenceFrameMismatchError(
                expected_frame=min_point.reference_frame,
                actual_frame=max_point.reference_frame,
                context="the maximum corner",
            )
        min_x, min_y, min_z = min_point.to_np()[:3]
        max_x, max_y, max_z = max_point.to_np()[:3]
        return cls(
            min_x=min_x,
            min_y=min_y,
            min_z=min_z,
            max_x=max_x,
            max_y=max_y,
            max_z=max_z,
            origin=origin,
        )

    def to_box(self) -> Box:
        """
        :return: The box this bounding box spans, placed at its origin.
        """
        scale = Scale(
            x=self.max_x - self.min_x,
            y=self.max_y - self.min_y,
            z=self.max_z - self.min_z,
        )
        x = (self.max_x + self.min_x) / 2 + float(self.origin.x)
        y = (self.max_y + self.min_y) / 2 + float(self.origin.y)
        z = (self.max_z + self.min_z) / 2 + float(self.origin.z)
        origin = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=x,
            y=y,
            z=z,
            roll=0,
            pitch=0,
            yaw=0,
            reference_frame=self.origin.reference_frame,
        )
        return Box(origin=origin, scale=scale)

    def __eq__(self, other: VolumetricBoundingBox) -> bool:
        return (
            np.isclose(self.min_x, other.min_x)
            and np.isclose(self.min_y, other.min_y)
            and np.isclose(self.min_z, other.min_z)
            and np.isclose(self.max_x, other.max_x)
            and np.isclose(self.max_y, other.max_y)
            and np.isclose(self.max_z, other.max_z)
            and np.allclose(self.origin, other.origin)
        )


@dataclass(eq=False, kw_only=True)
class PlanarBoundingBox(AxisAlignedBox[Point2Dimensional]):
    """
    An axis-aligned box in the x-y plane, with no z-extent.

    The planar counterpart to :class:`VolumetricBoundingBox`: it represents a floor-plan
    region rather than a volume, for graphs of convex sets that decompose free space
    onto a single navigable plane instead of in three dimensions.
    """

    min_x: float
    """
    The minimum x-coordinate of the bounding box, relative to the origin.
    """

    min_y: float
    """
    The minimum y-coordinate of the bounding box, relative to the origin.
    """

    max_x: float
    """
    The maximum x-coordinate of the bounding box, relative to the origin.
    """

    max_y: float
    """
    The maximum y-coordinate of the bounding box, relative to the origin.
    """

    origin: HomogeneousTransformationMatrix3Dimensional
    """
    The origin of the bounding box.
    """

    def __hash__(self):
        return hash((self.min_x, self.min_y, self.max_x, self.max_y))

    @classmethod
    def axes(cls) -> tuple[SpatialVariables, ...]:
        return (SpatialVariables.x, SpatialVariables.y)

    @property
    def _ordered_intervals(self) -> tuple[SimpleInterval, ...]:
        return (self.x_interval, self.y_interval)

    @property
    def x_interval(self) -> SimpleInterval:
        """
        :return: The x interval of the bounding box.
        """
        return self._interval(
            minimum=self.min_x, maximum=self.max_x, origin_component=self.origin.x
        )

    @property
    def y_interval(self) -> SimpleInterval:
        """
        :return: The y interval of the bounding box.
        """
        return self._interval(
            minimum=self.min_y, maximum=self.max_y, origin_component=self.origin.y
        )

    @property
    def depth(self) -> float:
        return self.max_x - self.min_x

    @property
    def width(self) -> float:
        return self.max_y - self.min_y

    @property
    def dimensions(self) -> list[float]:
        """
        :return: The dimensions of the bounding box as a list [depth, width].
        """
        return [self.depth, self.width]

    @property
    def area(self) -> float:
        """
        :return: The area the bounding box encloses.
        """
        return self.depth * self.width

    @property
    def center(self) -> Point2Dimensional:
        """
        :return: The center of the bounding box, in the same frame as ``origin``.
        """
        return Point2Dimensional(
            self.x_interval.center(),
            self.y_interval.center(),
            reference_frame=self.origin.reference_frame,
        )

    def bloat(
        self, *, x_amount: float = 0.0, y_amount: float = 0.0
    ) -> PlanarBoundingBox:
        """
        Enlarges the bounding box by a given amount in both dimensions.

        :param x_amount: The amount to adjust minimum and maximum x-coordinates
        :param y_amount: The amount to adjust minimum and maximum y-coordinates
        :return: New enlarged bounding box
        """
        return self.__class__(
            min_x=self.min_x - x_amount,
            min_y=self.min_y - y_amount,
            max_x=self.max_x + x_amount,
            max_y=self.max_y + y_amount,
            origin=self.origin,
        )

    def contains(self, *, point: Point2Dimensional) -> bool:
        """
        Check if the bounding box contains a point.
        """
        point_in_box_frame = point.reference_frame._world.transform(
            spatial_object=point, target_frame=self.origin.reference_frame
        )
        x, y = float(point_in_box_frame.x), float(point_in_box_frame.y)
        return self.simple_event.contains(item=(x, y))

    def extrude(self, *, half_height: float) -> VolumetricBoundingBox:
        """
        Extrude this floor-plan box into a 3D slab, centered on the plane it was built
        on.

        :param half_height: Half the thickness of the resulting slab.
        :return: The slab, in the same frame as ``origin``.
        """
        return VolumetricBoundingBox(
            min_x=self.min_x,
            min_y=self.min_y,
            min_z=-half_height,
            max_x=self.max_x,
            max_y=self.max_y,
            max_z=half_height,
            origin=self.origin,
        )

    @classmethod
    def from_simple_event(
        cls,
        *,
        simple_event: SimpleEvent,
        origin: HomogeneousTransformationMatrix3Dimensional,
    ) -> list[Self]:
        """
        Create a list of bounding boxes from a simple random event.

        :param simple_event: The random event.
        :param origin: The origin of the intersection.
        :return: The list of bounding boxes.
        """
        result = []
        for x, y in itertools.product(
            simple_event[SpatialVariables.x.value].simple_sets,
            simple_event[SpatialVariables.y.value].simple_sets,
        ):
            result.append(
                cls(
                    min_x=x.lower,
                    min_y=y.lower,
                    max_x=x.upper,
                    max_y=y.upper,
                    origin=origin,
                )
            )
        return result

    def get_points(self) -> list[Point2Dimensional]:
        """
        Get the 4 corners of the bounding box as ``Point2Dimensional`` objects, in the box's own
        local frame.

        :return: A list of Point2Dimensional objects representing the corners of the bounding box.
        """
        return [
            Point2Dimensional(x, y, reference_frame=self.origin.reference_frame)
            for x in (self.min_x, self.max_x)
            for y in (self.min_y, self.max_y)
        ]

    def __eq__(self, other: PlanarBoundingBox) -> bool:
        return (
            np.isclose(self.min_x, other.min_x)
            and np.isclose(self.min_y, other.min_y)
            and np.isclose(self.max_x, other.max_x)
            and np.isclose(self.max_y, other.max_y)
            and np.allclose(self.origin, other.origin)
        )
