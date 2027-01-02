"""
Collections of shapes and of bounding boxes.
"""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from PIL import Image
from trimesh import Trimesh
from trimesh.util import concatenate
from trimesh.visual.color import linear_to_srgb, srgb_to_linear, to_float
from trimesh.visual.base import Visuals
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals
from typing_extensions import Any, Self, Iterable, Iterator, Generic, TypeVar
from typing_extensions import TYPE_CHECKING

from krrood.adapters.json_serializer import SubclassJSONSerializer, to_json, from_json
from krrood.random_events.product_algebra import Event, SimpleEvent
from semantic_digital_twin.exceptions import MismatchingWorld
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
)
from semantic_digital_twin.world_description.geometry import (
    Shape,
    AxisAlignedBox,
    PointT,
    VolumetricBoundingBox,
)
from krrood_image.color import Color

BoxT = TypeVar("BoxT", bound=AxisAlignedBox)
"""
The bounding-box type a :class:`BoundingBoxCollection` holds --
:class:`VolumetricBoundingBox` for a volumetric collection, :class:`PlanarBoundingBox`
for a planar one.
"""

if TYPE_CHECKING:
    from semantic_digital_twin.world_description.world_entity import (
        KinematicStructureEntity,
    )
    from semantic_digital_twin.world import World

logger = logging.getLogger(__name__)


@dataclass(kw_only=True, frozen=True)
class CombinedShape:
    """
    A shape as it was when it became part of a combined mesh.

    Two equal ones contribute the same mesh at the same place.
    """

    mesh_source: tuple[float | tuple[float, float, float, float] | Trimesh, ...]
    """
    The :attr:`~semantic_digital_twin.world_description.geometry.Shape.mesh_source` of
    the shape.
    """

    origin_values: tuple[float, ...]
    """
    The numbers of the shape's origin, row by row.
    """

    @classmethod
    def from_shape(cls, *, shape: Shape) -> Self:
        """
        :param shape: The shape to remember as it is now.
        """
        return cls(
            mesh_source=shape.mesh_source,
            origin_values=tuple(shape.origin.to_np().ravel().tolist()),
        )


@dataclass(kw_only=True)
class ShapeCollection(SubclassJSONSerializer):
    """
    A collection of shapes.
    """

    shapes: list[Shape] = field(default_factory=list)
    """
    The shapes contained in this collection.
    """

    reference_frame: KinematicStructureEntity | None = None
    """
    Backreference to the kinematic structure entity this collection belongs to.
    """

    _last_combined_mesh: Trimesh | None = field(
        default=None, init=False, repr=False, compare=False
    )
    """
    The mesh :attr:`combined_mesh` returned last, or ``None`` if it was never read.
    """

    _last_combined_shapes: list[CombinedShape] = field(
        default_factory=list, init=False, repr=False, compare=False
    )
    """
    The shapes :attr:`_last_combined_mesh` was combined from, in their order.
    """

    @property
    def world(self) -> World | None:
        """
        The world this collection belongs to.
        """
        if self.reference_frame is not None:
            return self.reference_frame._world
        return None

    def dye_shapes(self, *, color: Color) -> None:
        """
        Dye all shapes in this collection with the given color.

        :param color: The color to dye the shapes with.
        """
        for shape in self.shapes:
            shape.color = color

    def transform_all_shapes_to_own_frame(self):
        """
        Transform all shapes into this collections' frame in-place.
        """
        if self.reference_frame is None:
            return
        for shape in self.shapes:
            self._transform_shape_to_reference_frame(shape=shape)

    def _transform_shape_to_reference_frame(self, *, shape: Shape) -> None:
        """
        Transform ``shape``'s origin into this collection's reference frame in-place.

        A shape without a reference frame adopts the collection's frame. Cross-frame
        transforms are logged; transforming across worlds raises
        :class:`MismatchingWorld`.
        """
        origin_reference_frame = shape.origin.reference_frame
        if origin_reference_frame is None:
            shape.origin.reference_frame = self.reference_frame
            return

        if origin_reference_frame == self.reference_frame:
            return

        if self.reference_frame is None or self.reference_frame._world is None:
            return

        if origin_reference_frame._world != self.reference_frame._world:
            raise MismatchingWorld(
                expected_world=origin_reference_frame._world,
                given_world=self.reference_frame._world,
            )

        logger.warning(
            f"Transformed shape {shape} to {self.reference_frame} since it was in a different "
            f"reference frame than the collection."
        )
        shape.origin = self.reference_frame._world.transform(
            spatial_object=shape.origin,
            target_frame=self.reference_frame,
        )

    def __getitem__(self, index: int) -> Shape:
        return self.shapes[index]

    def __len__(self) -> int:
        return len(self.shapes)

    def __iter__(self) -> Iterator[Shape]:
        return iter(self.shapes)

    def __contains__(self, shape: Shape) -> bool:
        return shape in self.shapes

    def append(self, *, shape: Shape) -> None:
        """
        Appends ``shape``, expressed in this collection's reference frame when the
        collection belongs to a world.
        """
        if self.world is not None:
            self._transform_shape_to_reference_frame(shape=shape)
        self.shapes.append(shape)

    def copy_without_reference_frame(self) -> ShapeCollection:
        """
        Creates a copy of this shape collection without the reference frame.
        """
        return ShapeCollection(
            shapes=[shape.copy_without_reference_frame() for shape in self.shapes]
        )

    @property
    def combined_mesh(self) -> Trimesh:
        """
        All shapes as a single mesh, each placed at its origin.

        It is the same object until a shape is added, removed, moved or changed. Shapes
        painted with the same texture image share it in the combined mesh.

        .. warning:: The combined mesh shares the materials of textured shapes, so
            changing its material in place changes the shape's material too.

        :return: A single Trimesh representing the combined collision geometry.
        """
        combined_shapes = [
            CombinedShape.from_shape(shape=shape) for shape in self.shapes
        ]
        if (
            self._last_combined_mesh is None
            or self._last_combined_shapes != combined_shapes
        ):
            self._last_combined_mesh = self._combine_meshes()
            self._last_combined_shapes = combined_shapes
        return self._last_combined_mesh

    def _combine_meshes(self) -> Trimesh:
        """
        :return: A new mesh made of all shapes, each placed at its origin.
        """
        transformed_meshes = []
        for shape in self.shapes:
            shape_mesh = shape.mesh
            mesh = shape_mesh.copy(include_visual=False)
            mesh.visual = self._combinable_visual(visual=shape_mesh.visual)
            mesh.apply_transform(shape.origin.to_np())
            transformed_meshes.append(mesh)
        if len(transformed_meshes) == 1:
            # trimesh copies a single mesh it is asked to combine, images included
            return transformed_meshes[0]
        return concatenate(transformed_meshes)

    @staticmethod
    def _combinable_visual(*, visual: Visuals) -> Visuals:
        """
        :param visual: The visual of one shape's mesh, left unchanged.
        :return: A visual of the same look that trimesh combines correctly with
            others, sharing the texture images of ``visual`` unless its base colour
            factor tints them.
        """
        if not isinstance(visual, TextureVisuals):
            return visual.copy()
        material = visual.material
        if (
            not isinstance(material, PBRMaterial)
            or material.baseColorFactor is None
            or material.baseColorTexture is None
        ):
            # a copied material copies its images, once per shape
            return TextureVisuals(uv=visual.uv, material=material)
        # trimesh multiplies texels by the factor's 0-255 values when it combines
        # textures into one image, so the texture carries the tint instead of the factor
        tinted_material = PBRMaterial(
            name=material.name,
            emissiveFactor=material.emissiveFactor,
            emissiveTexture=material.emissiveTexture,
            metallicFactor=material.metallicFactor,
            roughnessFactor=material.roughnessFactor,
            normalTexture=material.normalTexture,
            occlusionTexture=material.occlusionTexture,
            baseColorTexture=ShapeCollection._tinted_base_colour_texture(
                material=material
            ),
            metallicRoughnessTexture=material.metallicRoughnessTexture,
            doubleSided=material.doubleSided,
            alphaMode=material.alphaMode,
            alphaCutoff=material.alphaCutoff,
        )
        return TextureVisuals(uv=visual.uv, material=tinted_material)

    @staticmethod
    def _tinted_base_colour_texture(*, material: PBRMaterial) -> Image.Image:
        """
        :param material: A material with both a base colour texture and a base colour
            factor, left unchanged.
        :return: The base colour texture of ``material`` tinted by its base colour
            factor as glTF defines it: the factor scales the texture's linear light and
            its alpha. A white factor returns the texture itself.
        """
        factor = to_float(material.baseColorFactor)
        texture = material.baseColorTexture
        if np.all(factor == 1):
            return texture
        texels = to_float(np.asarray(texture.convert("RGBA")))
        tinted_texels = np.concatenate(
            [
                linear_to_srgb(srgb_to_linear(texels[..., :3]) * factor[:3]),
                texels[..., 3:] * factor[3:],
            ],
            axis=-1,
        )
        return Image.fromarray(
            np.round(tinted_texels * np.iinfo(np.uint8).max).astype(np.uint8)
        )

    def bounding_box_collection_at_origin(
        self, *, origin: HomogeneousTransformationMatrix3Dimensional
    ) -> BoundingBoxCollection:
        """
        Provides the bounding box collection for this entity given a transformation
        matrix as origin.

        :param origin: The origin to express the bounding boxes from.
        :returns: A collection of bounding boxes in world-space coordinates.
        """
        world_bboxes = []

        for shape in self.shapes:
            if shape.origin.reference_frame is None:
                continue
            local_bb: VolumetricBoundingBox = shape.local_frame_bounding_box
            world_bb = local_bb.transform_to_origin(reference_T_new_origin=origin)
            world_bboxes.append(world_bb)

        return BoundingBoxCollection(
            shapes=world_bboxes,
            reference_frame=origin.reference_frame,
        )

    def bounding_box_collection_in_frame(
        self, *, reference_frame: KinematicStructureEntity
    ) -> BoundingBoxCollection:
        """
        Provides the bounding box collection for this entity in the given reference
        frame.

        :param reference_frame: The reference frame to express the bounding boxes in.
        :returns: A collection of bounding boxes in world-space coordinates.
        """
        return self.bounding_box_collection_at_origin(
            origin=HomogeneousTransformationMatrix3Dimensional(
                reference_frame=reference_frame
            )
        )

    def to_json(self, **kwargs) -> dict[str, Any]:
        return {
            **super().to_json(**kwargs),
            "shapes": [to_json(shape, **kwargs) for shape in self.shapes],
        }

    @classmethod
    def _from_json(cls, *, data: dict[str, Any], **kwargs) -> Self:
        """
        The collection belongs to the frame all its shapes are expressed in, which is
        the entity it was written from, such as a body whose shapes are replaced.
        """
        shapes = [from_json(d, **kwargs) for d in data["shapes"]]
        frames = {
            id(shape.origin.reference_frame): shape.origin.reference_frame
            for shape in shapes
        }
        reference_frame = next(iter(frames.values())) if len(frames) == 1 else None
        return cls(shapes=shapes, reference_frame=reference_frame)

    def center_of_mass_in_world(self) -> Point3Dimensional:
        """
        :return: The center of mass of this shape collection in the world coordinate frame.
        """
        # Center of mass in the body's local frame (collision geometry)
        com_local: np.ndarray[np.float64] = self.combined_mesh.center_mass  # (3,)
        # Transform to world frame using the body's global pose
        com = Point3Dimensional(
            x=com_local[0],
            y=com_local[1],
            z=com_local[2],
            reference_frame=self.reference_frame,
        )
        return self.world.transform(spatial_object=com, target_frame=self.world.root)

    @property
    def scale(self):
        """
        The extent of the axis-aligned bounding box of all shapes, in the collection's
        frame.
        """
        return (
            self.bounding_box_collection_at_origin(
                origin=HomogeneousTransformationMatrix3Dimensional(
                    reference_frame=self.reference_frame
                )
            )
            .bounding_box()
            .scale
        )

    @property
    def min_point(self) -> Point3Dimensional:
        """
        The lower corner of the axis-aligned bounds of the combined mesh.
        """
        return Point3Dimensional.from_iterable(
            data=self.combined_mesh.bounds[0], reference_frame=self.reference_frame
        )

    @property
    def max_point(self) -> Point3Dimensional:
        """
        The upper corner of the axis-aligned bounds of the combined mesh.
        """
        return Point3Dimensional.from_iterable(
            data=self.combined_mesh.bounds[1], reference_frame=self.reference_frame
        )


@dataclass(kw_only=True)
class BoundingBoxCollection(Generic[BoxT, PointT], ShapeCollection):
    """
    A collection of axis-aligned bounding boxes, sharing one reference frame.

    Generic over the box type -- :class:`VolumetricBoundingBox` for a volumetric collection,
    :class:`PlanarBoundingBox` for a planar one -- since every operation here depends only
    on the shared :class:`AxisAlignedBox` interface. ``to_shape_collection``/``from_shapes``
    additionally need :meth:`AxisAlignedBox.to_box`, so they are only meaningful for
    a :class:`VolumetricBoundingBox` collection.

    The second parameter is the point type the boxes are asked about. It follows from the
    first, but Python cannot derive one type parameter from another, so both are spelled.
    """

    shapes: list[BoxT] = field(default_factory=list)

    def __post_init__(self):
        if not self.reference_frame:
            raise ValueError("BoundingBoxCollection must have a reference frame.")
        for box in self.bounding_boxes:
            assert box.origin.reference_frame == self.reference_frame, (
                "All bounding boxes must have the same reference frame."
            )

    def __iter__(self) -> Iterator[BoxT]:
        return iter(self.bounding_boxes)

    @property
    def bounding_boxes(self) -> list[BoxT]:
        return self.shapes

    @property
    def event(self) -> Event:
        """
        :return: The bounding boxes as a random event.
        """
        return Event.from_simple_sets(
            *[box.simple_event for box in self.bounding_boxes]
        )

    def contains(self, *, point: PointT) -> bool:
        """
        Check whether a point lies in any of the bounding boxes.

        :param point: The point to check, in any reference frame.
        :return: True if one of the bounding boxes contains the point.
        """
        return any(box.contains(point=point) for box in self.bounding_boxes)

    def merge(self, *, other: Self) -> Self:
        """
        Merge another bounding box collection into this one.

        :param other: The other bounding box collection.
        :return: The merged bounding box collection.
        """
        assert self.reference_frame == other.reference_frame, (
            "The reference frames of the bounding box collections must be the same."
        )
        return type(self)(
            reference_frame=self.reference_frame,
            shapes=self.bounding_boxes + other.bounding_boxes,
        )

    @classmethod
    def merge_all(
        cls,
        *,
        collections: Iterable[BoundingBoxCollection[BoxT, PointT]],
        reference_frame: KinematicStructureEntity,
    ) -> BoundingBoxCollection[BoxT, PointT]:
        """
        Merge a sequence of bounding box collections into one.

        :param collections: The collections to merge, in the given ``reference_frame``.
        :param reference_frame: The reference frame of the result, and of every
            collection in ``collections``.
        :return: The merged collection, empty if ``collections`` is empty.
        """
        result = cls(shapes=[], reference_frame=reference_frame)
        for collection in collections:
            result = result.merge(other=collection)
        return result

    @classmethod
    def from_simple_event(
        cls,
        *,
        box_type: type[BoxT],
        reference_frame: KinematicStructureEntity,
        simple_event: SimpleEvent,
        keep_surface: bool = False,
    ) -> BoundingBoxCollection[BoxT, PointT]:
        """
        Create a collection of bounding boxes from a simple random event.

        :param box_type: The bounding box type to build --
            :class:`VolumetricBoundingBox` for a volumetric collection,
            :class:`PlanarBoundingBox` for a planar one.
        :param reference_frame: The reference frame of the bounding boxes.
        :param simple_event: The random event.
        :param keep_surface: Whether to keep boxes that are infinitely thin.
        :return: The bounding box collection.
        """
        result = []
        for combination in itertools.product(
            *(simple_event[axis.value].simple_sets for axis in box_type.axes())
        ):
            origin_coordinates = np.array(
                [interval.center() for interval in combination]
            )
            lower = (
                np.array([interval.lower for interval in combination])
                - origin_coordinates
            )
            upper = (
                np.array([interval.upper for interval in combination])
                - origin_coordinates
            )
            origin = (
                HomogeneousTransformationMatrix3Dimensional.from_point_rotation_matrix(
                    point=Point3Dimensional.from_iterable(
                        data=_padded_to_3d(origin_coordinates)
                    ),
                    reference_frame=reference_frame,
                )
            )
            box = box_type.from_array_bounds(lower=lower, upper=upper, origin=origin)
            if not keep_surface and any(
                np.isclose(dimension, 0) for dimension in box.dimensions
            ):
                continue
            result.append(box)
        return cls(shapes=result, reference_frame=reference_frame)

    @classmethod
    def from_event(
        cls,
        *,
        box_type: type[BoxT],
        reference_frame: KinematicStructureEntity,
        event: Event,
    ) -> Self:
        """
        Create a collection of bounding boxes from a random event.

        :param box_type: The bounding box type to build.
        :param reference_frame: The reference frame of the bounding boxes.
        :param event: The random event.
        :return: The bounding box collection.
        """
        return cls(
            shapes=[
                box
                for simple_event in event.simple_sets
                for box in cls.from_simple_event(
                    box_type=box_type,
                    reference_frame=reference_frame,
                    simple_event=simple_event,
                ).bounding_boxes
            ],
            reference_frame=reference_frame,
        )

    @classmethod
    def from_shapes(cls, *, shapes: ShapeCollection) -> Self:
        """
        Create a bounding box collection from a list of shapes.

        :param shapes: The list of shapes.
        :return: The bounding box collection.
        """
        if len(shapes) == 0:
            return cls(shapes=[])
        for shape in shapes:
            assert shape.origin.reference_frame == shapes[0].origin.reference_frame, (
                "All shapes must have the same reference frame."
            )

        local_bbs = [shape.local_frame_bounding_box for shape in shapes]
        return cls(
            shapes=[
                bb.transform_to_origin(reference_T_new_origin=bb.origin)
                for bb in local_bbs
            ],
            reference_frame=shapes.reference_frame,
        )

    def to_shape_collection(self) -> ShapeCollection:
        """
        :return: The boxes of this collection as shapes in its reference frame.
        """
        return ShapeCollection(
            shapes=[box.to_box() for box in self.bounding_boxes],
            reference_frame=self.reference_frame,
        )

    def bounding_box(self) -> BoxT:
        """
        :return: The box that contains every bounding box in this collection.
        """
        bounds = [box.to_array_bounds() for box in self.bounding_boxes]
        lower = np.min([bound.lower for bound in bounds], axis=0)
        upper = np.max([bound.upper for bound in bounds], axis=0)
        box_type = type(self.bounding_boxes[0])
        return box_type.from_array_bounds(
            lower=lower,
            upper=upper,
            origin=HomogeneousTransformationMatrix3Dimensional(
                reference_frame=self.reference_frame
            ),
        )


def _padded_to_3d(
    coordinates: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """
    :param coordinates: A 2- or 3-element coordinate array.
    :return: The same coordinates, padded with trailing zeros to 3 elements.
    """
    return np.pad(coordinates, (0, 3 - len(coordinates)))
