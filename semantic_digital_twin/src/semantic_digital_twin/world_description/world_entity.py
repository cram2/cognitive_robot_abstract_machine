"""
The entities a world is made of: its bodies and regions, the connections and actuators
between them, and the semantic annotations that give them meaning.
"""

from __future__ import annotations

import hashlib
import inspect
import uuid
from abc import ABC, abstractmethod
from collections.abc import Iterable
from copy import deepcopy
from dataclasses import MISSING, dataclass, field, Field, replace
from dataclasses import fields
from functools import cached_property
from uuid import UUID, uuid4

import numpy as np
import trimesh
import trimesh.boolean
from typing_extensions import TYPE_CHECKING
from typing_extensions import TypeVar, Any, Self, ClassVar

from krrood.class_diagrams.collection_kind import CollectionKind
from krrood.adapters.json_serializer import (
    DataclassJSONSerializer,
    ReferenceWriter,
    SubclassJSONSerializer,
    to_json,
    from_json,
)
from krrood.class_diagrams.attribute_introspector import DataclassOnlyIntrospector
from krrood.entity_query_language.predicate import Symbol
from krrood.patterns.caching import memoize
from krrood.symbolic_math.symbolic_math import Matrix
from krrood.utils import get_full_class_name
from krrood.patterns.identifier_and_name import HasID, HasName
from krrood_spatial_math.cartesian_frame_3_dimensional import (
    CartesianFrame3Dimensional,
)
from krrood_spatial_math.embedded_plane import EmbeddedPlane
from semantic_digital_twin.adapters.world_entity_kwargs_tracker import (
    WorldEntityReference,
    WorldEntityWithIDKwargsTracker,
)
from semantic_digital_twin.datastructures.joint_state import JointState
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.exceptions import AlreadyBelongsToAWorldError
from krrood_spatial_math.exceptions import ReferenceFrameMismatchError
from semantic_digital_twin.mixin import HasSimulatorProperties, UniqueSimulatorProperty
from semantic_digital_twin.world_description.connection_properties import (
    ServoGains,
    VelocityServoGains,
)
from krrood_spatial_math.spatial_types import (
    GenericSpatialType,
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
    Pose3Dimensional,
    SymbolicSpatialType,
    Vector3Dimensional,
)
from semantic_digital_twin.utils import camel_case_split
from semantic_digital_twin.world_description.exceptions import (
    CollisionShapeIsNotASphereError,
)
from semantic_digital_twin.world_description.geometry import Mesh, Sphere
from semantic_digital_twin.world_description.contact import ContactParameters
from semantic_digital_twin.world_description.inertial_properties import Inertial
from semantic_digital_twin.world_description.shape_collection import (
    ShapeCollection,
    BoundingBoxCollection,
)
from semantic_digital_twin.world_description.world_modification import (
    synchronized_attribute_modification,
)

if TYPE_CHECKING:
    from krrood.adapters.json_serializer import JSON_RETURN_TYPE
    from semantic_digital_twin.world_description.degree_of_freedom import (
        DegreeOfFreedom,
    )
    from semantic_digital_twin.world import World, GenericSemanticAnnotation


@dataclass(eq=False, kw_only=True)
class WorldEntity(Symbol, HasName[PrefixedName]):
    """
    A class representing an entity in the world.

    .. warning::
        The WorldEntity class is not meant to be instantiated directly.
    """

    _world: World | None = field(default=None, repr=False, kw_only=True, hash=False)
    """
    The backreference to the world this entity belongs to.
    """

    _semantic_annotations: set[SemanticAnnotation] = field(
        default_factory=set, init=False, repr=False, hash=False
    )
    """
    The semantic annotations this entity is part of.
    """

    name: PrefixedName = field(default=None, kw_only=True, hash=False)
    """
    The identifier for this world entity.
    """

    def __post_init__(self) -> None:
        """
        Name the entity after its class and hash when it has no name, and add it to the
        world it is given, if any.
        """
        if self.name is None:
            self.name = PrefixedName(name=f"{self.__class__.__name__}_{hash(self)}")
        if self._world is not None:
            self.add_to_world(world=self._world)

    def __eq__(self, other):
        if not isinstance(other, type(self)):
            # NotImplemented (instead of False) lets Python fall back to the
            # other operand's __eq__, so base_instance == subclass_instance
            # still works when the subclass's strict type check fails
            return NotImplemented
        return hash(self) == hash(other)

    def add_to_world(self, *, world: World):
        """
        Register this entity as part of the given world.

        :param world: The world this entity becomes part of.
        :raises AlreadyBelongsToAWorldError: If this entity belongs to another world,
            which has to release it first. Re-registering it would leave it in the
            previous world's lookup table under a world it no longer reports.
        """
        if self._world is not None and self._world is not world:
            raise AlreadyBelongsToAWorldError(
                world=self._world, type_trying_to_add=type(self)
            )
        self._world = world
        world._world_entity_hash_table[hash(self)] = self

    def remove_from_world(self):
        self._world._world_entity_hash_table.pop(hash(self), None)
        self._world = None

    @synchronized_attribute_modification
    def update_name(self, *, name: PrefixedName) -> None:
        """
        Rename this world entity and record the change in the world's modification
        history.

        :param name: The new name for this world entity.
        """
        self.name = name


@dataclass(eq=False, kw_only=True)
class WorldEntityWithID(WorldEntity, SubclassJSONSerializer, HasID):
    """
    A WorldEntity that has a unique identifier.

    .. warning::
        The WorldEntity class is not meant to be instantiated directly.
    """

    id: UUID = field(default_factory=uuid4, kw_only=True)
    """
    A unique identifier for this world entity.
    """

    @cached_property
    def _hash(self):
        return hash(self.id)

    def __hash__(self):
        return self._hash

    def to_json(self, **kwargs) -> dict[str, Any]:
        """
        Like :meth:`SubclassJSONSerializer.to_json`, plus every dataclass field; a world
        entity with an id, alone or in a list or set, is written as its id.
        """
        result = super().to_json(**kwargs)
        introspector = DataclassOnlyIntrospector()
        for field_ in introspector.discover(owner_cls=self.__class__):
            value = getattr(self, field_.public_name)

            if isinstance(value, (list, set)):
                current_result: JSON_RETURN_TYPE = [
                    self._item_to_json(item=item, **kwargs) for item in value
                ]
            else:
                current_result = self._item_to_json(item=value, **kwargs)
            result[field_.public_name] = current_result
        return result

    @classmethod
    def _item_to_json(cls, *, item: Any, **kwargs: Any) -> JSON_RETURN_TYPE:
        """
        Convert an item to JSON format, handling WorldEntityWithID objects by
        serializing their ID.
        """
        if isinstance(item, WorldEntityWithID):
            result = to_json(item.id, **kwargs)
        else:
            result = to_json(item, **kwargs)
        return result

    def _track_object_in_from_json(
        self, *, from_json_kwargs: dict[str, Any]
    ) -> WorldEntityWithIDKwargsTracker:
        """
        Add this object to the WorldEntityWithIDKwargsTracker.

        .. note::
            Always use this when referencing WorldEntityWithID in the current class.
            Call this when the _from_json

        :param from_json_kwargs: The kwargs passed to the _from_json method.
        :return: The instance of WorldEntityWithIDKwargsTracker.
        """
        tracker = WorldEntityWithIDKwargsTracker.from_kwargs(
            from_json_kwargs=from_json_kwargs
        )
        tracker.add(key=self.id, tracked_object=self)
        return tracker

    @classmethod
    def _from_json(cls, *, data: dict[str, Any], **kwargs) -> Self:
        """
        .. warn::

            This will not work if any of the classes' fields have a type UUID or some container of UUID.
            Whenever this happens, the UUIDs are resolved to WorldEntityWithID objects, which leads to undefined
            behavior.
        """
        tracker = WorldEntityWithIDKwargsTracker.from_kwargs(from_json_kwargs=kwargs)

        half_initialized_instance = cls.__new__(cls)
        half_initialized_instance.id = from_json(data["id"], **kwargs)
        if tracker.has(key=half_initialized_instance.id):
            return tracker.get(key=half_initialized_instance.id)
        tracker.add(
            key=half_initialized_instance.id, tracked_object=half_initialized_instance
        )

        fields_ = {f.name: f for f in fields(cls)}

        init_args = {"id": half_initialized_instance.id}
        for k, v in fields_.items():
            if k == "id":
                continue
            if k not in data.keys():
                continue

            current_data = data[k]
            if isinstance(current_data, list):
                if isinstance(v.type, str):
                    type_name = v.type
                else:
                    type_name = v.type.__name__
                if type_name.lower().startswith("set"):
                    container_type = set
                else:
                    container_type = list

                current_result = container_type(
                    [cls._item_from_json(data=data, **kwargs) for data in current_data]
                )
            else:
                current_result = cls._item_from_json(data=current_data, **kwargs)
            init_args[k] = current_result
        half_initialized_instance.__init__(**init_args)
        return half_initialized_instance

    @classmethod
    def _item_from_json(cls, *, data: dict[str, Any], **kwargs: Any) -> Any:
        """
        Rebuild an item that :meth:`_item_to_json` wrote; an item written as an id is
        looked up among the entities tracked in ``kwargs``.
        """
        state = WorldEntityWithIDKwargsTracker.from_kwargs(from_json_kwargs=kwargs)
        obj = from_json(data, **kwargs)

        if isinstance(obj, uuid.UUID):
            obj = from_json(data, **kwargs)
            return state.get(key=obj)
        else:
            return obj

    def copy_for_world(self, *, world: World) -> Self:
        """
        Copy the object, while updating all references to WorldEntityWithID objects,
        including the frames of its spatial types, to point to the new world.

        This assumes that the referenced objects are already in the new world.
        """

        def _resolve_frame(
            frame: CartesianFrame3Dimensional | None, world: World
        ) -> CartesianFrame3Dimensional | None:
            """
            :return: The entity of ``world`` that ``frame`` names, or ``frame`` itself when it is
                no entity.
            """
            if isinstance(frame, KinematicStructureEntity):
                return world.get_kinematic_structure_entity_by_id(entity_id=frame.id)
            return frame

        def _resolve_item(item: Any, world: World) -> Any:
            """
            :return: The counterpart of ``item`` in ``world``.
            """
            if isinstance(item, WorldEntityWithID):
                return world.get_world_entity_with_id_by_id(entity_id=item.id)
            elif isinstance(item, JointState):
                return item.copy_for_world(world=world)
            elif isinstance(item, ShapeCollection | Inertial):
                return item.copy_without_reference_frame()
            elif isinstance(item, SymbolicSpatialType):
                copied = deepcopy(item)
                copied.reference_frame = _resolve_frame(item.reference_frame, world)
                if isinstance(item, HomogeneousTransformationMatrix3Dimensional):
                    copied.child_frame = _resolve_frame(item.child_frame, world)
                return copied
            return deepcopy(item)

        result = {}
        introspector = DataclassOnlyIntrospector()
        for field_ in introspector.discover(owner_cls=self.__class__):
            value = getattr(self, field_.public_name)

            if isinstance(value, CollectionKind.ELEMENT_SEQUENCE.value):
                current_result = value.__class__(
                    [_resolve_item(item, world) for item in value]
                )
            else:
                current_result = _resolve_item(value, world)
            result[field_.public_name] = current_result
        return self.__class__(**result)


@dataclass(kw_only=True)
class ReferencedWorldEntity(SubclassJSONSerializer):
    """
    Stands in a JSON document for a world entity that whoever reads the document already
    has.

    Reading it yields the entity of the reader's world, see
    :class:`WorldEntityWithIDKwargsTracker`.
    """

    id: UUID
    """
    The id of the entity referred to.
    """

    name: PrefixedName
    """
    The name of the entity referred to, which says which entity was meant where it
    cannot be found.
    """

    def to_json(self, **kwargs) -> dict[str, Any]:
        return DataclassJSONSerializer.to_json(instance=self, **kwargs)

    @classmethod
    def _from_json(cls, *, data: dict[str, Any], **kwargs) -> WorldEntityWithID:
        """
        :return: The entity of the reader's world that the reference refers to.
        :raises MissingWorldError: If the keyword arguments carry no world to find the
            entity in.
        :raises WorldEntityWithIDNotInKwargs: If the world holds no entity with the id.
        """
        reference = DataclassJSONSerializer.from_json(data=data, clazz=cls, **kwargs)
        tracker = WorldEntityWithIDKwargsTracker.from_kwargs(from_json_kwargs=kwargs)
        return tracker.get(key=reference.id, name=reference.name)


@dataclass(kw_only=True)
class WorldEntityReferenceWriter(ReferenceWriter[WorldEntityWithID]):
    """
    Writes world entities as :class:`ReferencedWorldEntity`, for documents whose reader
    has the world the entities belong to.
    """

    def write_reference(self, *, obj: WorldEntityWithID) -> dict[str, Any]:
        return ReferencedWorldEntity(id=obj.id, name=obj.name).to_json()


@dataclass(eq=False, kw_only=True)
class WorldEntityWithClassBasedID(WorldEntityWithID):
    """
    A WorldEntity that has a unique identifier based on its class name.

    As a consequence, all instances of a class will have the same ID.
    """

    id: UUID = field(init=False)
    """
    A unique identifier for this world entity.
    """

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls.id = uuid.UUID(
            hex=hashlib.md5(get_full_class_name(cls).encode("utf-8")).hexdigest()
        )


@dataclass(eq=False, kw_only=True)
class WorldEntityWithSimulatorProperties(WorldEntityWithID, HasSimulatorProperties):
    """
    A WorldEntity that has properties relevant for simulation.
    """


@dataclass(eq=False, kw_only=True)
class KinematicStructureEntity(
    WorldEntityWithSimulatorProperties, CartesianFrame3Dimensional[PrefixedName], ABC
):
    """
    An entity that is part of the kinematic structure of the world.
    """

    _world: World | None = field(default=None, repr=False, hash=False, init=False)
    """
    Setting init=False because it should only be set by the World, not during
    initialization.
    """

    index: int | None = field(default=None, init=False)
    """
    The index of the entity in `_world.kinematic_structure`.
    """

    def remove_from_world(self):
        super().remove_from_world()
        self.index = None

    @property
    def space(self) -> World | None:
        """
        The world this entity belongs to, which is the space its frame charts; ``None``
        while it belongs to no world.
        """
        return self._world

    def transform_into_own_frame(
        self, *, value: GenericSpatialType
    ) -> GenericSpatialType:
        return self._world.transform(spatial_object=value, target_frame=self)

    @property
    def z_axis(self) -> Vector3Dimensional:
        return Vector3Dimensional.Z(reference_frame=self)

    @property
    def embedded_plane(self) -> EmbeddedPlane:
        if self._world is None:
            return EmbeddedPlane(frame_3_dimensional=self)
        return self._world.compute_embedded_plane(kinematic_structure_entity=self)

    @property
    @abstractmethod
    def combined_mesh(self) -> trimesh.Trimesh | None:
        """
        Computes the combined mesh of this KinematicStructureEntity.
        """

    @property
    def center_of_mass(self) -> Point3Dimensional:
        """
        Computes the center of mass of this KinematicStructureEntity.
        """
        # Center of mass in the body's local frame (collision geometry)
        com_local: np.ndarray[np.float64] = self.combined_mesh.center_mass  # (3,)
        # Transform to world frame using the body's global pose
        com = Point3Dimensional(
            x=com_local[0],
            y=com_local[1],
            z=com_local[2],
            reference_frame=self,
        )
        world = self._world
        return world.transform(spatial_object=com, target_frame=world.root)

    @property
    def global_transform(self) -> HomogeneousTransformationMatrix3Dimensional:
        """
        Computes the transform of the KinematicStructureEntity in the world frame.

        :return: TransformationMatrix representing the global transform.
        """
        return self._world.compute_forward_kinematics(root=self._world.root, tip=self)

    @property
    def global_pose(self) -> Pose3Dimensional:
        """
        Computes the Pose of the KinematicStructureEntity in the world frame.

        :return: Pose3Dimensional representing the global pose.
        """
        return self._world.compute_forward_kinematics(
            root=self._world.root, tip=self
        ).pose

    @property
    def parent_connection(self) -> Connection:
        """
        Returns the parent connection of this KinematicStructureEntity.
        """
        return self._world.compute_parent_connection(kinematic_structure_entity=self)

    @property
    def child_kinematic_structure_entities(self) -> list[KinematicStructureEntity]:
        """
        Returns the direct child KinematicStructureEntity of this entity.
        """
        return self._world.compute_child_kinematic_structure_entities(
            kinematic_structure_entity=self
        )

    @property
    def parent_kinematic_structure_entity(self) -> KinematicStructureEntity:
        """
        Returns the parent KinematicStructureEntity of this entity.
        """
        return self._world.compute_parent_kinematic_structure_entity(
            kinematic_structure_entity=self
        )

    def get_first_parent_connection_of_type(
        self, *, connection_type: type[GenericConnection]
    ) -> GenericConnection:
        """
        Traverse the chain up until an active connection is found.
        """
        if self == self._world.root:
            raise ValueError(
                f"Cannot get controlled parent connection for root body {self._world.root.name}."
            )
        if isinstance(self.parent_connection, connection_type):
            return self.parent_connection
        return self.parent_connection.parent.get_first_parent_connection_of_type(
            connection_type=connection_type
        )

    @classmethod
    @abstractmethod
    def from_shape_collection(
        cls, *, name: PrefixedName, shape_collection: ShapeCollection
    ) -> Self:
        """
        :return: An entity named ``name`` with the shapes of ``shape_collection``.
        """

    @classmethod
    def from_3d_points(
        cls,
        *,
        name: PrefixedName,
        points_3d: list[Point3Dimensional],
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
        :param minimum_thickness: Minimum thickness to add if points are near-planar.
        :param singular_value_ratio_tolerance: Tolerance for determining planarity based
            on singular value ratio.
        :return: Region object.
        """
        area_mesh = Mesh.from_3d_points(
            points_3d=points_3d,
            minimum_thickness=minimum_thickness,
            singular_value_ratio_tolerance=singular_value_ratio_tolerance,
        )
        return cls.from_shape_collection(
            name=name, shape_collection=ShapeCollection(shapes=[area_mesh])
        )


@dataclass(kw_only=True)
class GravityCompensation(UniqueSimulatorProperty):
    """
    How much of a body's weight a physical simulation carries for it: a link a servo
    drives is carried by that servo in reality, so a simulation compensates its gravity
    rather than making the servo spend torque holding it up.
    """

    fraction: float = 1.0
    """
    The fraction of the body's weight the simulation carries; ``1`` cancels gravity
    exactly.
    """


@dataclass(eq=False, kw_only=True)
class Body(KinematicStructureEntity):
    """
    Represents a body in the world.

    A body is a semantic atom, meaning that it cannot be decomposed into meaningful
    smaller parts.
    """

    visual: ShapeCollection = field(default_factory=ShapeCollection, repr=False)
    """
    List of shapes that represent the visual appearance of the link.

    The poses of the shapes are relative to the link.
    """

    collision: ShapeCollection = field(default_factory=ShapeCollection, repr=False)
    """
    List of shapes that represent the collision geometry of the link.

    The poses of the shapes are relative to the link.
    """

    collision_spheres: ShapeCollection = field(
        default_factory=ShapeCollection, repr=False
    )
    """
    Spheres that approximate :attr:`collision`, relative to the link. Bullet checks a
    body by them in place of :attr:`collision`, with a contact per sphere.

    .. note:: FCL ignores them, a body whose :meth:`has_collision` is false is not
        checked despite them, and they are not updated when :attr:`collision` changes.
    """

    index: int | None = field(default=None, init=False)
    """
    The index of the entity in `_world.kinematic_structure`.
    """

    inertial: Inertial | None = field(default=None, repr=False)
    """
    Inertia properties of the body, or ``None`` if its description gives none.
    """

    def __post_init__(self) -> None:
        """
        Name the body after its id when it has no name, and make it the reference frame of
        its visual and collision shapes and its collision spheres, each expressed in the
        body's own frame, and of a center of mass that states no frame.
        """
        if not self.name:
            self.name = PrefixedName(name=f"body_{self.id}")

        for shapes in (self.visual, self.collision, self.collision_spheres):
            shapes.reference_frame = self
            shapes.transform_all_shapes_to_own_frame()
        if (
            self.inertial is not None
            and self.inertial.center_of_mass.reference_frame is None
        ):
            self.inertial.center_of_mass.reference_frame = self

    @classmethod
    def from_shape_collection(
        cls,
        *,
        name: PrefixedName,
        shape_collection: ShapeCollection,
        visuals_shape_collection: ShapeCollection | None = None,
    ) -> Self:
        if visuals_shape_collection is None:
            visuals_shape_collection = shape_collection
        return cls(
            name=name, collision=shape_collection, visual=visuals_shape_collection
        )

    @synchronized_attribute_modification
    def update_shapes(
        self, *, visual: ShapeCollection, collision: ShapeCollection
    ) -> None:
        """
        Replace the shapes of this body and record the change in the world's
        modification history, so that it is synchronized and can be rolled back.

        :param visual: The shapes that represent how the body looks. Shapes whose origin
            has no reference frame are taken relative to the body; the others are
            expressed relative to it.
        :param collision: The shapes that represent how the body collides, taken like
            ``visual``.
        """
        for shapes in (visual, collision):
            shapes.reference_frame = self
            shapes.transform_all_shapes_to_own_frame()
        self.visual = visual
        self.collision = collision

    @synchronized_attribute_modification
    def update_collision_spheres(self, *, collision_spheres: ShapeCollection) -> None:
        """
        Replace the :attr:`collision_spheres` of this body, recorded in the world's
        modification history like :meth:`update_shapes`.

        :param collision_spheres: Spheres only, taken like the shapes of
            :meth:`update_shapes`.
        :raises CollisionShapeIsNotASphereError: If one of them is not a sphere.
        """
        for shape in collision_spheres:
            if not isinstance(shape, Sphere):
                raise CollisionShapeIsNotASphereError(shape=shape)
        collision_spheres.reference_frame = self
        collision_spheres.transform_all_shapes_to_own_frame()
        self.collision_spheres = collision_spheres

    @property
    def combined_mesh(self) -> trimesh.Trimesh | None:
        """
        Computes the combined mesh of this KinematicStructureEntity.
        """
        if not self.collision:
            return None
        return self.collision.combined_mesh

    def has_collision(
        self, *, volume_threshold: float = 1.001e-6, surface_threshold: float = 0.00061
    ) -> bool:
        """
        Check if collision geometry is mesh or simple shape with volume/surface bigger
        than thresholds.

        :param volume_threshold: Ignore simple geometry shapes with a volume less than
            this (in m^3)
        :param surface_threshold: Ignore simple geometry shapes with a surface area less
            than this (in m^2)
        :return: True if collision geometry is mesh or simple shape exceeding thresholds

        .. note:: A primitive is measured by :attr:`~...geometry.Shape.volume` rather than
            by the volume of the mesh standing in for it, so only a shape that is too
            flat to be caught by volume has to build that mesh for its surface area.
        """
        for shape in self.collision:
            if isinstance(shape, Mesh):
                return True
            if shape.volume > volume_threshold:
                return True
            if shape.mesh.area > surface_threshold:
                return True
        return False

    @property
    def sliding_friction(self) -> float | None:
        """
        :return: The smallest sliding friction the contact parameters of this body's
            collision shapes declare, the least a grasp of it can rely on; ``None`` if
            none declares one.
        """
        frictions = [
            parameters.friction.sliding
            for shape in self.collision
            if (
                parameters := shape.get_simulator_property_of_type(
                    property_type=ContactParameters
                )
            )
            is not None
        ]
        return min(frictions, default=None)

    def get_semantic_annotations_by_type(
        self, *, type_: type[GenericSemanticAnnotation]
    ) -> list[GenericSemanticAnnotation]:
        """
        Returns all semantic annotations of a given type which belong to this body.

        :param type_: The type of semantic annotations to return.
        :returns: A list of semantic annotations of the given type.
        """
        return list(
            filter(lambda sem: isinstance(sem, type_), self._semantic_annotations)
        )


@dataclass(eq=False, kw_only=True)
class Region(KinematicStructureEntity):
    """
    Virtual KinematicStructureEntity representing a semantic region in the world.
    """

    area: ShapeCollection = field(default_factory=ShapeCollection, hash=False)
    """
    The shapes that represent the area of the region.
    """

    def __post_init__(self):
        self.area.reference_frame = self
        self.area.transform_all_shapes_to_own_frame()

    @classmethod
    def from_shape_collection(
        cls, *, name: PrefixedName, shape_collection: ShapeCollection
    ):
        return cls(name=name, area=shape_collection)

    @property
    def combined_mesh(self) -> trimesh.Trimesh | None:
        if not self.area:
            return None
        return self.area.combined_mesh

    def to_json(self, **kwargs) -> dict[str, Any]:
        result = super().to_json(**kwargs)
        result["name"] = to_json(self.name, **kwargs)
        result["area"] = to_json(self.area, **kwargs)
        return result

    @classmethod
    def _from_json(cls, *, data: dict[str, Any], **kwargs: Any) -> Self:
        """
        Rebuild a region from :meth:`to_json`'s output, with the shapes of its area
        expressed in the region's frame.
        """
        result = cls(name=from_json(data["name"]), id=from_json(data["id"]))
        result._track_object_in_from_json(from_json_kwargs=kwargs)
        area = from_json(data["area"], **kwargs)
        for shape in area:
            shape.origin.reference_frame = result
        result.area = area
        return result


GenericKinematicStructureEntity = TypeVar(
    "GenericKinematicStructureEntity", bound=KinematicStructureEntity
)

GenericWorldEntity = TypeVar("GenericWorldEntity", bound=WorldEntity)

TBody = TypeVar("TBody", bound=Body)
"""
A kind of body.
"""

TRegion = TypeVar("TRegion", bound=Region)
"""
A kind of region.
"""


@dataclass(eq=False, kw_only=True)
class SemanticAnnotation(WorldEntityWithSimulatorProperties):
    """
    Represents a semantic annotation on a set of bodies in the world.

    This class can hold references to certain bodies that gain meaning in this context.

    .. seealso::

        Read :ref:`semantic-annotation-design`
        (``semantic_digital_twin/doc/semantic_annotation.md``) before adding or
        changing a semantic annotation.

    .. warning::

        Equality and the hash of semantic annotations are derived from their type and
        :meth:`identifying_entities`, the entities in their required fields, so an
        annotation built separately over the same entities equals one that already
        exists. Never reassign a required field: what an annotation gains later goes
        into fields with a default. Decorate subclasses with ``@dataclass(eq=False)``
        and override :meth:`identifying_entities` instead of ``__eq__``.
    """

    _synonyms: ClassVar[set[str]] = set()
    """
    Additional names that can be used to match this object.
    """

    def __post_init__(self):
        if self.name is None:
            self.name = PrefixedName(
                name=f"{self.__class__.__name__}",
                prefix=self._world.name if self._world is not None else None,
            )

    @classmethod
    @memoize
    def class_name_tokens(cls) -> set[str]:
        """
        :return: Set of tokens from the class name.
        """
        return set(n.lower() for n in camel_case_split(cls.__name__))

    @classmethod
    @memoize
    def _required_field_names(cls) -> tuple[str, ...]:
        """
        :return: The names of the public dataclass fields of this class that have no
            default, so that every annotation is given them when it is created.
        """
        return tuple(
            attribute.public_name
            for attribute in DataclassOnlyIntrospector().discover(owner_cls=cls)
            if attribute.field.default is MISSING
            and attribute.field.default_factory is MISSING
        )

    def identifying_entities(self) -> tuple[WorldEntity, ...]:
        """
        The world entities that, together with its type, make this annotation the one
        it is: equality and the hash are derived from them.

        :return: Every kinematic structure entity and semantic annotation held in the
            required fields of this annotation, the elements of list and set fields one
            by one, those of a set field ordered by their :attr:`id`.
        """
        entities = []
        for field_name in self._required_field_names():
            value = getattr(self, field_name)
            values = value if isinstance(value, (list, set)) else [value]
            field_entities = [
                entity
                for entity in values
                if isinstance(entity, (KinematicStructureEntity, SemanticAnnotation))
            ]
            if isinstance(value, set):
                field_entities.sort(key=lambda entity: entity.id)
            entities.extend(field_entities)
        return tuple(entities)

    def __hash__(self) -> int:
        """
        :return: The hash of the type and the :meth:`identifying_entities`.
        """
        return hash((type(self), self.identifying_entities()))

    def __eq__(self, other: object) -> bool:
        """
        :return: Whether ``other`` is an annotation of the same type with the same
            :meth:`identifying_entities`; an annotation without any is equal only to
            itself.
        """
        if type(other) is not type(self):
            return NotImplemented
        identifying_entities = self.identifying_entities()
        if not identifying_entities:
            return self is other
        return identifying_entities == other.identifying_entities()

    @property
    def kinematic_structure_entities(self) -> list[KinematicStructureEntity]:
        """
        Returns the kinematic structure entities that are part of this semantic
        annotation.

        Do not override this property. If your semantic annotation subclass has a
        specific way of aggregating its kinematic structure entities, override the
        `_kinematic_structure_entities` method instead.

        :returns: A list of kinematic structure entities that are part of this semantic
            annotation.
        """
        visited: set[int] = set()
        return self._kinematic_structure_entities(visited=visited)

    def _kinematic_structure_entities(
        self, *, visited: set[int]
    ) -> list[KinematicStructureEntity]:
        """
        Returns the kinematic structure entities that are part of this semantic
        annotation. This is done by iterating over all fields of the semantic annotation
        and checking if they are kinematic structure entities or lists of kinematic
        structure entities. If a field is a semantic annotation, its kinematic structure
        entities are also added to the result, via the potentially overridden
        `kinematic_structure_entities` property.

        :param visited: A set of ids of semantic annotations that have already been
            visited in the current chain of calls.
        :returns: A list of kinematic structure entities that are part of this semantic
            annotation.
        """
        if id(self) in visited:
            return []
        visited.add(id(self))

        def _resolve_item(item: Any) -> list[KinematicStructureEntity]:
            """
            :return: The kinematic structure entities of ``item``: the item itself if it is
                one, those of a semantic annotation not visited yet, and none otherwise.
            """
            if isinstance(item, KinematicStructureEntity):
                return [item]
            elif isinstance(item, SemanticAnnotation):
                if id(item) in visited:
                    return []
                return item._kinematic_structure_entities(visited=visited)
            else:
                return []

        result = []
        introspector = DataclassOnlyIntrospector()
        for field_ in introspector.discover(owner_cls=self.__class__):
            value = getattr(self, field_.public_name)

            if isinstance(value, CollectionKind.ELEMENT_SEQUENCE.value):
                for item in value:
                    result.extend(_resolve_item(item))
            else:
                result.extend(_resolve_item(value))
        return result

    @property
    def bodies(self) -> list[Body]:
        """
        Returns the bodies that are part of this semantic annotation.
        """
        return [
            body for body in self.kinematic_structure_entities if isinstance(body, Body)
        ]

    @property
    def regions(self) -> list[Region]:
        """
        Returns the regions that are part of this semantic annotation.
        """
        return [
            region
            for region in self.kinematic_structure_entities
            if isinstance(region, Region)
        ]

    @property
    def bodies_with_collision(self) -> list[Body]:
        return [x for x in self.bodies if x.has_collision()]

    @property
    def mass(self) -> float:
        """
        :return: The mass of what the annotation references: the sum of the masses of
            its bodies, the bodies of its parts included. A body that states no inertial
            properties counts as weightless.
        """
        return sum(
            body.inertial.mass
            for body in self._distinct_bodies()
            if body.inertial is not None
        )

    def _distinct_bodies(self) -> list[Body]:
        """
        :return: :attr:`bodies`, each once, told apart by their ids.
        """
        return list({body.id: body for body in self.bodies}.values())

    def bounding_box_collection_at_origin(
        self, *, origin: HomogeneousTransformationMatrix3Dimensional
    ) -> BoundingBoxCollection:
        """
        Returns a bounding box collection that contains the bounding boxes of all bodies
        in this semantic annotation.

        :param reference_frame: The reference frame to express the bounding boxes in.
        :returns: A collection of bounding boxes in world-space coordinates.
        """
        collections = (
            entity.collision.bounding_box_collection_at_origin(origin=origin)
            for entity in self.bodies_with_collision
        )
        return BoundingBoxCollection.merge_all(
            collections=collections, reference_frame=origin.reference_frame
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

    def _referenced_semantic_annotations(
        self,
    ) -> set[SemanticAnnotation]:
        """
        Extract all direct SemanticAnnotation dependencies from a given
        SemanticAnnotation.

        :return: A set of SemanticAnnotations that are referenced by the given
            annotation.
        """
        dependencies = set()
        introspector = DataclassOnlyIntrospector()

        for field_info in introspector.discover(owner_cls=self.__class__):
            value = getattr(self, field_info.public_name)

            if isinstance(value, SemanticAnnotation):
                dependencies.add(value)
            elif isinstance(value, CollectionKind.ELEMENT_SEQUENCE.value):
                for item in value:
                    if isinstance(item, SemanticAnnotation):
                        dependencies.add(item)

        return dependencies


@dataclass(eq=False, kw_only=True)
class Connection(WorldEntityWithSimulatorProperties, ABC):
    """
    Represents a connection between two entities in the world.
    """

    id: UUID = field(init=False)
    """
    The identifier of this connection, derived from the ids of its parent and child.

    Every copy of a connection, in any world, therefore carries the same id.
    """

    _world: World | None = field(default=None, repr=False, hash=False, init=False)
    """
    Setting init=False because it should only be set by the World, not during
    initialization.
    """

    parent: KinematicStructureEntity
    """
    The parent KinematicStructureEntity of the connection.
    """

    child: KinematicStructureEntity
    """
    The child KinematicStructureEntity of the connection.
    """

    parent_T_connection_expression: HomogeneousTransformationMatrix3Dimensional = field(
        default=None
    )
    """
    The constant pose of the connection relative to its parent.

    .. warning:: In a world, change it only through :meth:`update_parent_T_connection`:
        a direct assignment is not recorded, published or rolled back.
    """

    _kinematics: HomogeneousTransformationMatrix3Dimensional = field(
        default_factory=HomogeneousTransformationMatrix3Dimensional, init=False
    )
    """
    The transformation the connection's degrees of freedom add between
    :attr:`parent_T_connection_expression` and :attr:`connection_T_child_expression`.
    """
    connection_T_child_expression: HomogeneousTransformationMatrix3Dimensional = field(
        default=None
    )
    """
    The origin expression of a connection is split into 2 transforms:
    1. parent_T_connection describes the pose of the connection relative to its parent and must be constant.
       It typically describes the fixed part of the origin expression, equivalent to the origin tag in urdf. 
    3. A transformation describing the connection's kinematics.
       For example, how a revolute joint rotate around its axis.
       This is always created by the connection and not should be copied.
    2. connection_T_child describes the pose of the child relative to the connection and must be constant.

    This split is necessary for copying Connections, because they need parent_T_connection as an input parameter and 
    connection_T_child is generated in the __post_init__ method.

    .. warning:: Set it only before the connection is added to a world: a later
        assignment is not recorded, published or rolled back. Replace the connection.
    """

    def __post_init__(self):
        """
        Name the connection and keep its own copies of both constant offsets, given
        between its parent and its child, leaving the offsets it was given unchanged.

        :raises ReferenceFrameMismatchError: If an offset is given in other frames.
        """
        self._derive_id()
        self.name = self.name or self._generate_default_name(
            parent=self.parent, child=self.child
        )

        # If I use default factories, I'd have to complicate the from_json, because I couldn't blindly pass these args
        if self.parent_T_connection_expression is None:
            self.parent_T_connection_expression = (
                HomogeneousTransformationMatrix3Dimensional()
            )
        if self.connection_T_child_expression is None:
            self.connection_T_child_expression = (
                HomogeneousTransformationMatrix3Dimensional()
            )

        if not self.parent_T_connection_expression.is_constant():
            raise RuntimeError(
                f"parent_T_connection must be constant for connection. This one contains free variables: {self.parent_T_connection_expression.free_variables()}"
            )
        if not self.connection_T_child_expression.is_constant():
            raise RuntimeError(
                f"connection_T_child must be constant for connection. This one contains free variables: {self.parent_T_connection_expression.free_variables()}"
            )

        self._validate_parent_T_connection_frame(
            parent_T_connection=self.parent_T_connection_expression, parent=self.parent
        )
        self.parent_T_connection_expression = (
            self.parent_T_connection_expression.copy_with_new_reference_frames(
                new_reference_frame=self.parent,
                new_child_frame=self.parent_T_connection_expression.child_frame,
            )
        )
        if (
            self.connection_T_child_expression.child_frame is not None
            and self.connection_T_child_expression.child_frame != self.child
        ):
            raise ReferenceFrameMismatchError(
                expected_frame=self.child,
                actual_frame=self.connection_T_child_expression.child_frame,
                context=f"child frame of connection_T_child_expression of connection '{self.name}'",
            )

        self.connection_T_child_expression = (
            self.connection_T_child_expression.copy_with_new_reference_frames(
                new_reference_frame=self.connection_T_child_expression.reference_frame,
                new_child_frame=self.child,
            )
        )

    @synchronized_attribute_modification
    def update_parent_T_connection(
        self, *, parent_T_connection: HomogeneousTransformationMatrix3Dimensional
    ) -> None:
        """
        Replace the constant pose of this connection relative to its parent and record
        the change in the world's modification history.

        :param parent_T_connection: The new pose of the connection relative to its
            parent; it must be constant.
        :raises ReferenceFrameMismatchError: If the pose is expressed relative to
            another frame than the parent.
        """
        self._validate_parent_T_connection_frame(
            parent_T_connection=parent_T_connection, parent=self.parent
        )
        self._replace_parent_T_connection(parent_T_connection=parent_T_connection)

    def _replace_parent_T_connection(
        self, *, parent_T_connection: HomogeneousTransformationMatrix3Dimensional
    ) -> None:
        """
        Replace the constant pose of this connection relative to its parent, without
        recording the change or checking the frame it is given in.

        :param parent_T_connection: The new pose of the connection relative to its
            parent; it must be constant.
        """
        self.parent_T_connection_expression = (
            parent_T_connection.copy_with_new_reference_frames(
                new_reference_frame=self.parent,
                new_child_frame=parent_T_connection.child_frame,
            )
        )

    def _change_parent(
        self,
        *,
        new_parent: KinematicStructureEntity,
        parent_T_connection: HomogeneousTransformationMatrix3Dimensional,
    ) -> None:
        """
        Attach this connection to ``new_parent`` at ``parent_T_connection``, keeping
        everything else it was built with. Its :attr:`id` follows the new parent.

        .. warning:: Only the world may call this, since its kinematic structure has to
            move the connection along; use :meth:`World.move_branch` instead.

        :param new_parent: The entity this connection is attached to from now on.
        :param parent_T_connection: The pose of this connection relative to
            ``new_parent``; it must be constant.
        :raises ReferenceFrameMismatchError: If the pose is expressed relative to
            another frame than ``new_parent``.
        """
        self._validate_parent_T_connection_frame(
            parent_T_connection=parent_T_connection, parent=new_parent
        )
        self.parent = new_parent
        self._replace_parent_T_connection(parent_T_connection=parent_T_connection)
        self._derive_id()

    def _derive_id(self) -> None:
        """
        Set :attr:`id` from the ids of :attr:`parent` and :attr:`child`, so a connection
        between the same entities carries the same id in every world.
        """
        self.id = uuid.uuid5(self.parent.id, str(self.child.id))

    def _validate_parent_T_connection_frame(
        self,
        *,
        parent_T_connection: HomogeneousTransformationMatrix3Dimensional,
        parent: KinematicStructureEntity,
    ) -> None:
        """
        :param parent_T_connection: A pose of this connection relative to ``parent``.
        :param parent: The entity this connection is, or is about to be, attached to.
        :raises ReferenceFrameMismatchError: If the pose is expressed relative to
            another frame than ``parent``.
        """
        if (
            parent_T_connection.reference_frame is not None
            and parent_T_connection.reference_frame != parent
        ):
            raise ReferenceFrameMismatchError(
                expected_frame=parent,
                actual_frame=parent_T_connection.reference_frame,
                context=f"parent_T_connection_expression of connection '{self.name}'",
            )

    @classmethod
    def _serialized_fields(cls) -> list[Field]:
        """
        The fields a connection carries in its json.

        Everything its constructor takes, since that is what makes the connection what
        it is; what it computes from those is left out and computed again when it is
        read.
        """
        return [field_ for field_ in fields(cls) if field_.init]

    def to_json(self, **kwargs) -> dict[str, Any]:
        # A connection writes its own fields, so it skips the field dump of
        # WorldEntityWithID.to_json
        result = SubclassJSONSerializer.to_json(self, **kwargs)
        for field_ in self._serialized_fields():
            value = getattr(self, field_.name)
            if isinstance(value, WorldEntityWithID):
                WorldEntityReference(subject=field_.name).write(
                    data=result, identified_object=value
                )
            else:
                result[field_.name] = to_json(value, **kwargs)
        return result

    @classmethod
    def _from_json(cls, *, data: dict[str, Any], **kwargs: Any) -> Self:
        """
        Rebuild a connection from :meth:`to_json`'s output, resolving the world entities it
        references by their ids.
        """
        arguments = {}
        for field_ in cls._serialized_fields():
            reference = WorldEntityReference(subject=field_.name)
            if reference.id_key in data:
                arguments[field_.name] = reference.resolve(data=data, **kwargs)
            elif field_.name in data:
                arguments[field_.name] = from_json(data[field_.name], **kwargs)
        return cls(**arguments)

    @property
    def origin_expression(self) -> HomogeneousTransformationMatrix3Dimensional:
        """
        The expression of the transformation from the parent to the child.
        """
        return (
            self.parent_T_connection_expression
            @ self._kinematics
            @ self.connection_T_child_expression
        )

    @property
    def keeps_child_on_parent_plane(self) -> bool:
        """
        Whether the child's x-y plane lies on the parent's, z-axes pointing the same way,
        in every state of this connection.
        """
        return self.origin_expression.keeps_x_y_plane

    @property
    def reference_origin_expression(
        self,
    ) -> HomogeneousTransformationMatrix3Dimensional:
        """
        The parent-to-child transform at the reference configuration, excluding the
        variable joint :attr:`_kinematics`.

        .. note::
            A simulator must place a body's static frame with this rather than
            :attr:`origin_expression`: the latter depends on the current joint
            state, which the simulator joint would then apply a second time.

        :return: The constant parent-to-child transform with the joint at zero.
        """
        return self.parent_T_connection_expression @ self.connection_T_child_expression

    @property
    def active_dofs(self) -> list[DegreeOfFreedom]:
        return []

    @property
    def passive_dofs(self) -> list[DegreeOfFreedom]:
        return []

    @property
    def controlled_dofs(self) -> list[DegreeOfFreedom]:
        return [dof for dof in self.active_dofs if dof.has_hardware_interface]

    @property
    def is_controlled(self):
        return False

    @property
    def has_hardware_interface(self) -> bool:
        return False

    @classmethod
    def _generate_default_name(
        cls, *, parent: KinematicStructureEntity, child: KinematicStructureEntity
    ) -> PrefixedName:
        """
        :return: The name ``<parent>_T_<child>``, with the prefix of the child's name.
        """
        return PrefixedName(
            name=f"{parent.name.name}_T_{child.name.name}", prefix=child.name.prefix
        )

    def __hash__(self):
        return hash((self.parent, self.child))

    @property
    def origin(self) -> HomogeneousTransformationMatrix3Dimensional:
        """
        :return: The relative transform between the parent and child frame.
        """
        return self._world.compute_forward_kinematics(root=self.parent, tip=self.child)

    @origin.setter
    def origin(self, value):
        raise NotImplementedError(
            f"Origin can not be set for Connection: {self.__class__.__name__}"
        )

    @staticmethod
    def _stack_position_and_quaternion(
        *,
        parent_T_child: HomogeneousTransformationMatrix3Dimensional,
    ) -> Matrix:
        """
        Stack a transform's translation and rotation into a single row.

        :return: A 1x7 matrix of ``[x, y, z, qx, qy, qz, qw]``.
        """
        position = parent_T_child.position[:3]
        orientation = parent_T_child.quaternion
        return Matrix.vstack(list_of_matrices=[position, orientation]).T

    def origin_as_position_quaternion(self) -> Matrix:
        """
        :return: The position and quaternion of :attr:`origin_expression` in one row.
        """
        return self._stack_position_and_quaternion(
            parent_T_child=self.origin_expression
        )

    def reference_origin_as_position_quaternion(self) -> Matrix:
        """
        The reference-configuration origin (see :attr:`reference_origin_expression`) as
        a stacked position and quaternion, so a simulator can place a body's static
        frame independently of the current joint state.

        :return: A 1x7 matrix of ``[x, y, z, qx, qy, qz, qw]``.
        """
        return self._stack_position_and_quaternion(
            parent_T_child=self.reference_origin_expression
        )

    @property
    def dofs(self) -> list[DegreeOfFreedom]:
        """
        Returns the degrees of freedom associated with this connection, active ones
        first.
        """
        return self.active_dofs + self.passive_dofs

    @classmethod
    @abstractmethod
    def create_with_dofs(
        cls,
        *,
        world: World,
        parent: KinematicStructureEntity,
        child: KinematicStructureEntity,
        name: PrefixedName | None = None,
        parent_T_connection_expression: (
            HomogeneousTransformationMatrix3Dimensional | None
        ) = None,
        connection_T_child_expression: (
            HomogeneousTransformationMatrix3Dimensional | None
        ) = None,
    ) -> Self:
        """
        Generates the degrees of freedom for this connection into the given world and
        initializes the connection with them.

        :param world: Reference to the world where the dofs should be added.
        :param parent: Parent of the connection.
        :param child: Child of the connection.
        :param name: Name of the connection. If ``None``, a default is generated from
            parent and child.
        :param parent_T_connection_expression: Constant pose of the connection relative
            to its parent.
        :param connection_T_child_expression: Constant pose of the child relative to the
            connection.
        """

    def copy_with_new_parent(
        self,
        *,
        new_parent: KinematicStructureEntity,
        parent_T_connection_expression: HomogeneousTransformationMatrix3Dimensional,
    ) -> Self:
        """
        Create a copy of this connection re-parented under ``new_parent``, using
        ``parent_T_connection_expression`` as the new parent offset and keeping the same
        name, child, degrees of freedom and everything else the connection was built
        with. Used to move a branch without collapsing its connection.
        """
        return replace(
            self,
            name=PrefixedName(name=self.name.name, prefix=self.name.prefix),
            parent=new_parent,
            parent_T_connection_expression=parent_T_connection_expression,
            simulator_additional_properties=deepcopy(
                self.simulator_additional_properties
            ),
        )

    def copy_with_new_child(self, *, new_child: KinematicStructureEntity) -> Self:
        """
        Create a copy of this connection that connects its parent to ``new_child``,
        keeping everything else the connection was built with.

        :param new_child: The child of the copy.
        :return: The copy, named after its parent and new child.
        """
        connection_T_child_expression = deepcopy(self.connection_T_child_expression)
        connection_T_child_expression.child_frame = new_child
        return replace(
            self,
            child=new_child,
            connection_T_child_expression=connection_T_child_expression,
            name=None,
            simulator_additional_properties=deepcopy(
                self.simulator_additional_properties
            ),
        )

    def update_references_for_world(self, *, world: World) -> None:
        """
        Updates the parent and child references of this connection to the given world as
        well as the references from the expression.
        """
        if world.is_kinematic_structure_entity_in_world(
            kinematic_structure_entity=self.parent
        ):
            parent = world.get_kinematic_structure_entity_by_id(
                entity_id=self.parent.id
            )
            self.parent = parent

        if world.is_kinematic_structure_entity_in_world(
            kinematic_structure_entity=self.child
        ):
            child = world.get_kinematic_structure_entity_by_id(entity_id=self.child.id)
            self.child = child
        self.parent_T_connection_expression.reference_frame = self.parent
        self.parent_T_connection_expression.child_frame = self.child

    def _calculate_local_kinematics(
        self, *, transformation: HomogeneousTransformationMatrix3Dimensional
    ) -> HomogeneousTransformationMatrix3Dimensional:
        """
        Un-compose an origin with this connection's constant offsets, leaving the part a
        degree of freedom can carry.

        :param transformation: The desired origin, already expressed in the parent
            frame. Callers accepting other frames convert first.
        :return: The local kinematics producing that origin.
        """
        if isinstance(transformation, np.ndarray):
            transformation = HomogeneousTransformationMatrix3Dimensional(
                data=transformation
            )
        local_kinematics = (
            self.parent_T_connection_expression.inverse()
            @ transformation
            @ self.connection_T_child_expression.inverse()
        )
        return local_kinematics


GenericConnection = TypeVar("GenericConnection", bound=Connection)


def _is_entity_semantic_annotation_or_iterable(
    obj: object, aggregation_type: type[KinematicStructureEntity]
) -> bool:
    """
    Determines if an object is a KinematicStructureEntity, a semantic annotation, or an
    Iterable (excluding strings and bytes).
    """
    return isinstance(obj, (aggregation_type, SemanticAnnotation)) or (
        isinstance(obj, Iterable) and not isinstance(obj, (str, bytes, bytearray))
    )


def _attr_values(
    semantic_annotation: SemanticAnnotation,
    aggregation_type: type[GenericKinematicStructureEntity],
) -> Iterable[object]:
    """
    Yields all dataclass fields and set properties of this semantic annotation.

    Skips private fields (those starting with '_'), as well as the 'bodies' property.

    :param semantic_annotation: The semantic annotation to extract attributes from.
    """
    for f in fields(semantic_annotation):
        if f.name.startswith("_"):
            continue
        v = getattr(semantic_annotation, f.name, None)
        if _is_entity_semantic_annotation_or_iterable(v, aggregation_type):
            yield v

    for name, prop in inspect.getmembers(
        type(semantic_annotation), lambda o: isinstance(o, property)
    ):
        if name in {
            "kinematic_structure_entities",
            "bodies",
            "bodies_with_collision",
            "regions",
        } or name.startswith("_"):
            continue
        try:
            v = getattr(semantic_annotation, name)
        except Exception:
            continue
        if _is_entity_semantic_annotation_or_iterable(v, aggregation_type):
            yield v


@dataclass(eq=False, kw_only=True)
class Actuator(WorldEntityWithSimulatorProperties):
    """
    Represents an actuator in the world model.
    """

    _dofs: list[DegreeOfFreedom] = field(default_factory=list, init=False, repr=False)

    @property
    def dofs(self) -> list[DegreeOfFreedom]:
        """
        Returns the degrees of freedom associated with this actuator.
        """
        return self._dofs

    def add_dof(self, *, dof: DegreeOfFreedom) -> None:
        """
        Adds a degree of freedom to this actuator.

        :param dof: The degree of freedom to add.
        """
        self._dofs.append(dof)

    def copy_for_world(self, *, world: World) -> Self:
        """
        :meth:`WorldEntityWithID.copy_for_world`, where the copy also drives the degrees
        of freedom of ``world`` with the ids of this actuator's.
        """
        copied = super().copy_for_world(world=world)
        for degree_of_freedom in self.dofs:
            copied.add_dof(
                dof=world.get_degree_of_freedom_by_id(entity_id=degree_of_freedom.id)
            )
        return copied

    @property
    def set_point(self) -> float:
        """
        The value the world commands this actuator to: by default, the position the
        world holds for its one degree of freedom.
        """
        [degree_of_freedom] = self.dofs
        return float(self._world.state[degree_of_freedom.id].position)


@dataclass(eq=False, kw_only=True)
class PositionServo(Actuator):
    """
    An actuator that drives its degree of freedom towards a commanded position with a
    PD law: the position the world holds for the degree of freedom is the servo's set
    point, which the degree of freedom then reaches through the physics rather than
    being teleported there.
    """

    gains: ServoGains = field(kw_only=True)
    """
    How hard the servo pulls the degree of freedom towards the set point.
    """


@dataclass(eq=False, kw_only=True)
class VelocityServo(Actuator):
    """
    An actuator that drives its degree of freedom at a commanded velocity: the velocity
    the world holds for the degree of freedom is the servo's set point, and where the
    degree of freedom ends up is what the physics makes of it.
    """

    gains: VelocityServoGains = field(kw_only=True)
    """
    How hard the servo pushes the degree of freedom towards the set point.
    """

    @property
    def set_point(self) -> float:
        [degree_of_freedom] = self.dofs
        return float(self._world.state[degree_of_freedom.id].velocity)
