"""
Collision detection with Bullet, including the conversion of shapes into Bullet
collision objects.
"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
from dataclasses import dataclass, field
from enum import StrEnum
from importlib.resources import files
from itertools import product
from pathlib import Path
from typing_extensions import Any, Callable, Hashable, Self
from uuid import UUID, uuid5

import giskardpy_bullet_bindings as bullet
import numpy as np
import numpy.typing as npt
import trimesh
from krrood.patterns.caching import memoize, clear_memoization_cache
from semantic_digital_twin.collision_checking.collision_detector import (
    CollisionDetector,
    CollisionCheckingResult,
    ClosestPoints,
)
from semantic_digital_twin.collision_checking.collision_matrix import CollisionMatrix
from semantic_digital_twin.pipeline.mesh_decomposition.base import MeshDecomposer
from semantic_digital_twin.pipeline.mesh_decomposition.vhacd import VHACDMeshDecomposer
from semantic_digital_twin.utils import create_cache_dir, suppress_stdout_stderr
from semantic_digital_twin.world_description.geometry import (
    Shape,
    Box,
    Sphere,
    Cylinder,
    Scale,
    Mesh,
    MeshFileFormat,
)
from semantic_digital_twin.world_description.world_entity import Body

logger = logging.getLogger(__name__)


CACHE_DIR = create_cache_dir("convex_decompositions")
LOG_DIR = create_cache_dir("log")


class BulletMeshFileFormat(StrEnum):
    """
    A mesh file format Bullet is handed as it is.

    .. note:: COLLADA is not one: Bullet's loader for it hangs on some files.
    """

    OBJ = MeshFileFormat.OBJ
    STL = MeshFileFormat.STL


_shape_cache: dict[Any, bullet.CollisionShape] = {}
"""
Process-wide cache of built Bullet collision shapes, keyed by geometry content (see
:func:`_geometry_cache_key`).

Shapes are immutable geometry definitions with no per-instance transform state, so a
single shape can safely be referenced by many ``bullet.CollisionObject``s across
independent ``KineverseWorld`` instances (e.g. after ``deepcopy`` of a ``World``).
Persists for the life of the process rather than being scoped to a single
``BulletCollisionDetector``.
"""


def _geometry_cache_key(geometry: Shape) -> Any:
    """
    Builds a cheap, content-based cache key for a geometry's collision shape.

    Only touches plain dataclass fields, never the lazily-loaded :attr:`Mesh.mesh`
    property, so looking up the key never forces the expensive mesh load the cache is
    meant to avoid.

    :param geometry: the geometry to build a cache key for.
    :return: a hashable key identifying the shape that would be built for this geometry.
    """
    match geometry:
        case Box():
            return (
                "box",
                round(geometry.scale.x, 6),
                round(geometry.scale.y, 6),
                round(geometry.scale.z, 6),
            )
        case Sphere():
            return ("sphere", round(geometry.radius * 2, 6))
        case Cylinder():
            return ("cylinder", round(geometry.width, 6), round(geometry.height, 6))
        case Mesh():
            return (
                "mesh",
                geometry.filename,
                round(geometry.scale.x, 6),
                round(geometry.scale.y, 6),
                round(geometry.scale.z, 6),
                tuple(np.round(geometry.file_T_mesh.to_np(), 6).flatten()),
            )
        case _:
            raise NotImplementedError()


def trimesh_quantized_hash(
    mesh: trimesh.Trimesh, decimals: int = 6, digest_size: int = 16
) -> str:
    """
    Hash tolerant to tiny float differences by rounding vertices.

    Still order-sensitive (vertex/face order changes -> different hash).
    """
    h = hashlib.blake2b(digest_size=digest_size)

    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.ascontiguousarray(mesh.faces)

    vq = np.round(v, decimals=decimals)
    vq = np.ascontiguousarray(vq)

    h.update(str(vq.shape).encode("utf-8"))
    h.update(str(vq.dtype).encode("utf-8"))
    h.update(vq.tobytes())

    h.update(str(f.shape).encode("utf-8"))
    h.update(str(f.dtype).encode("utf-8"))
    h.update(f.tobytes())

    return h.hexdigest()


def create_cube_shape(extents: tuple[float, float, float]) -> bullet.BoxShape:
    """
    Creates a bullet box shape.

    :param extents: the extents of the box along x, y and z axis respectively.
    :return: the bullet box shape.
    """
    out = (
        bullet.BoxShape(bullet.Vector3(*[extents[x] * 0.5 for x in range(3)]))
        if type(extents) is not bullet.Vector3
        else bullet.BoxShape(extents)
    )
    out.margin = 0.001
    return out


def create_cylinder_shape(diameter: float, height: float) -> bullet.CylinderShape:
    """
    Creates a bullet cylinder shape.

    .. note:: we are using an obj, because the cylinder primitive of bullet produces wrong contact points sometimes.
              The obj is scaled by 0.996 because it is slightly too large. The number was determined by comparing results
              to fcl.
    :param diameter: the diameter of the cylinder.
    :param height: the height of the cylinder.
    :return: the bullet cylinder shape.
    """
    cylinder_mesh = os.path.join(
        Path(files("semantic_digital_twin")).parent.parent,
        "resources",
        "obj",
        "cylinder.obj",
    )
    return bullet.load_convex_shape(
        cylinder_mesh,
        single_shape=True,
        scaling=bullet.Vector3(diameter, diameter, height) * 0.996,
    )


def create_sphere_shape(diameter: float) -> bullet.SphereShape:
    """
    Creates a bullet sphere shape.

    :param diameter: the diameter of the sphere.
    :return: the bullet sphere shape.
    """
    out = bullet.SphereShape(0.5 * diameter)
    out.margin = 0.001
    return out


def create_shape_from_geometry(
    geometry: Shape,
    mesh_decomposer: MeshDecomposer | None = None,
) -> bullet.CollisionShape:
    """
    Creates a bullet collision shape from a geometry.

    :param geometry: the geometry to create a collision shape from.
    :param mesh_decomposer: optional decomposer used for non-convex meshes.
    :return: the bullet collision shape.
    """
    cache_key = _geometry_cache_key(geometry)
    cached_shape = _shape_cache.get(cache_key)
    if cached_shape is not None:
        return cached_shape

    match geometry:
        case Box():
            shape = create_cube_shape(
                (geometry.scale.x, geometry.scale.y, geometry.scale.z)
            )

        case Sphere():
            shape = create_sphere_shape(geometry.radius * 2)

        case Cylinder():
            shape = create_cylinder_shape(
                diameter=geometry.width, height=geometry.height
            )

        case Mesh():
            shape = load_convex_mesh_shape(
                mesh=geometry,
                single_shape=False,
                scale=geometry.scale,
                mesh_decomposer=mesh_decomposer,
            )

        case _:
            raise NotImplementedError()

    _shape_cache[cache_key] = shape
    return shape


def create_shape_from_body(
    body: Body,
    mesh_decomposer: MeshDecomposer | None = None,
) -> bullet.CollisionObject:
    """
    Creates a bullet collision object from a body.

    :param body: the body to create a collision object from.
    :param mesh_decomposer: optional decomposer forwarded to non-convex mesh handling.
    :return: the bullet collision object.
    """
    shapes = []
    for collision_id, geometry in enumerate(body.collision):
        shape = create_shape_from_geometry(
            geometry=geometry, mesh_decomposer=mesh_decomposer
        )
        link_T_geometry = bullet.Transform.from_np(geometry.origin.to_np())
        shapes.append((link_T_geometry, shape))
    compouned_shape = create_compound_shape(shapes_poses=shapes)
    return create_object(body.id, compouned_shape, bullet.Transform.identity())


def create_compound_shape(
    shapes_poses: list[tuple[bullet.Transform, bullet.CollisionShape]] = None,
) -> bullet.CompoundShape:
    """
    Creates a bullet compound shape.

    :param shapes_poses: the shapes and their poses.
    :return: the bullet compound shape.
    """
    out = bullet.CompoundShape()
    for t, s in shapes_poses:
        out.add_child(t, s)
    return out


def load_convex_mesh_shape(
    mesh: Mesh,
    single_shape: bool,
    scale: Scale,
    mesh_decomposer: MeshDecomposer | None = None,
) -> bullet.ConvexShape:
    """
    Loads a convex mesh shape from a mesh.

    :param mesh: the mesh to load the convex shape from.
    :param single_shape: whether to load the mesh as a single shape.
    :param scale: the scale of the mesh.
    :param mesh_decomposer: optional decomposer used for non-convex meshes.
    :return: the bullet convex shape.
    """
    if not mesh.mesh.is_convex and mesh_decomposer is not None:
        obj_pkg_filename = convert_to_decomposed_obj_and_save_in_tmp(
            mesh=mesh, mesh_decomposer=mesh_decomposer
        )
        scale = Scale()
    elif (
        np.allclose(mesh.file_T_mesh.to_np(), np.eye(4))
        and mesh.local_file.suffix.removeprefix(".").lower() in BulletMeshFileFormat
    ):
        obj_pkg_filename = str(mesh.local_file)
    else:
        obj_pkg_filename = convert_to_obj_and_save_in_tmp(mesh=mesh)
    return bullet.load_convex_shape(
        obj_pkg_filename,
        single_shape=single_shape,
        scaling=bullet.Vector3(scale.x, scale.y, scale.z),
    )


def clear_cache(cache_dir: Path = CACHE_DIR):
    """
    Clears the convex decomposition cache.

    :param cache_dir: the cache directory to clear.
    """
    for file in cache_dir.iterdir():
        file.unlink()


def convert_to_decomposed_obj_and_save_in_tmp(
    mesh: Mesh,
    mesh_decomposer: MeshDecomposer | None = None,
    cache_dir: Path = CACHE_DIR,
    log_path: Path = LOG_DIR,
) -> str:
    """
    Converts a mesh to a convex decomposition and saves it in a cache file.

    The cache file appears only once it is complete, so a process that finds it never
    reads a decomposition that is still being written.

    :param mesh: the mesh to convert.
    :param mesh_decomposer: optional decomposer used for non-convex meshes.
    :param cache_dir: the cache directory to save the convex decomposition in.
    :param log_path: the path to the log file.
    :return: the path to the convex decomposition file.
    """
    trimesh_obj = mesh.mesh

    def write(unfinished_file_name: str) -> None:
        """
        Write the mesh, or its convex decomposition when it is not convex and a
        decomposer is given, to ``unfinished_file_name``.
        """
        Path(unfinished_file_name).write_text(
            trimesh.exchange.obj.export_obj(trimesh_obj)
        )
        if not trimesh_obj.is_convex and mesh_decomposer is not None:
            with suppress_stdout_stderr():
                mesh_decomposer.apply_to_mesh_and_save(
                    mesh=mesh, output_path=unfinished_file_name
                )

    return save_in_cache(
        obj_file_name=str(cache_dir / f"{trimesh_quantized_hash(trimesh_obj)}.obj"),
        write=write,
    )


def convert_to_obj_and_save_in_tmp(mesh: Mesh, cache_dir: Path = CACHE_DIR) -> str:
    """
    Saves the geometry of a mesh, in its own frame and before its scale is applied, as
    an .obj file in the cache, for a mesh whose file Bullet cannot read as it is.

    The file is named apart from the mesh's convex decomposition, so neither is read in
    place of the other.

    :param mesh: the mesh to convert.
    :param cache_dir: the cache directory to save the .obj file in.
    :return: the path to the .obj file.
    """
    trimesh_obj = mesh.unscaled_mesh
    return save_in_cache(
        obj_file_name=str(
            cache_dir / f"{trimesh_quantized_hash(trimesh_obj)}_undecomposed.obj"
        ),
        write=lambda unfinished_file_name: Path(unfinished_file_name).write_text(
            trimesh.exchange.obj.export_obj(trimesh_obj)
        ),
    )


def save_in_cache(obj_file_name: str, write: Callable[[str], None]) -> str:
    """
    Writes a cache file unless it is cached already.

    The cache file appears only once it is complete, so a process that finds it never
    reads a file that is still being written.

    :param obj_file_name: the cache file.
    :param write: writes the file's content to the path it is given.
    :return: the cache file.
    """
    if os.path.exists(obj_file_name):
        logging.debug(f'Cache hit, loaded "{obj_file_name}".')
        return obj_file_name

    Path(obj_file_name).parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=os.path.dirname(obj_file_name), suffix=".obj", delete=False
    ) as unfinished_file:
        pass
    write(unfinished_file.name)
    logging.info(f'Saved obj to "{obj_file_name}".')
    os.replace(unfinished_file.name, obj_file_name)
    return obj_file_name


def create_object(
    name: UUID,
    shape: bullet.CollisionShape,
    transform: bullet.Transform | None = None,
) -> bullet.CollisionObject:
    """
    Creates a bullet collision object.

    :param name: the name of the collision object.
    :param shape: the collision shape of the collision object.
    :param transform: the transform of the collision object.
    :return: the bullet collision object.
    """
    if transform is None:
        transform = bullet.Transform.identity()
    out = bullet.CollisionObject(name)
    out.collision_shape = shape
    out.collision_flags = bullet.CollisionObject.KinematicObject
    out.transform = transform
    return out


def create_objects_from_collision_spheres(
    *, body: Body
) -> list[bullet.CollisionObject]:
    """
    :param body: A body with collision spheres.
    :return: A bullet collision object per collision sphere of `body`, each with the
        transform of `body`. Their names are unique, because bullet takes objects of the
        same name for the same object.
    """
    return [
        create_object(
            uuid5(body.id, str(sphere_index)),
            create_compound_shape(
                shapes_poses=[
                    (
                        bullet.Transform.from_np(sphere.origin.to_np()),
                        create_shape_from_geometry(geometry=sphere),
                    )
                ]
            ),
        )
        for sphere_index, sphere in enumerate(body.collision_spheres)
    ]


@dataclass(frozen=True, kw_only=True)
class PlacedGeometry:
    """
    The geometry of a shape and where it lies on its body, comparable by content.
    """

    geometry_key: Hashable
    """
    Identifies the Bullet shape built for the geometry, see :func:`_geometry_cache_key`.
    """

    body_T_geometry: bytes
    """
    The numbers of the pose of the geometry in the frame of its body.
    """

    @classmethod
    def from_shape(cls, *, shape: Shape) -> Self:
        """
        :param shape: A shape of a body.
        """
        return cls(
            geometry_key=_geometry_cache_key(shape),
            body_T_geometry=shape.origin.to_np().tobytes(),
        )


@dataclass(frozen=True, kw_only=True)
class CheckedGeometry:
    """
    Everything the Bullet collision objects of a body are built from, so two equal ones
    give the same objects.
    """

    consists_of_collision_spheres: bool
    """
    Whether the body is checked by its collision spheres instead of its exact shape.
    """

    placed_geometries: tuple[PlacedGeometry, ...]
    """
    The geometries the body is checked by.
    """

    @classmethod
    def from_body(cls, *, body: Body) -> Self:
        """
        :param body: A body with collision.
        """
        consists_of_collision_spheres = len(body.collision_spheres) > 0
        shapes = (
            body.collision_spheres if consists_of_collision_spheres else body.collision
        )
        return cls(
            consists_of_collision_spheres=consists_of_collision_spheres,
            placed_geometries=tuple(
                PlacedGeometry.from_shape(shape=shape) for shape in shapes
            ),
        )


@dataclass(eq=False, kw_only=True)
class BulletCollisionDetector(CollisionDetector):
    """
    Collision detector based on the giskard wrapper for bullet.
    """

    kineverse_world: bullet.KineverseWorld = field(
        default_factory=bullet.KineverseWorld, init=False
    )
    """
    Reference to the bullet world.
    """

    body_to_bullet_objects: dict[Body, list[bullet.CollisionObject]] = field(
        default_factory=dict, init=False
    )
    """
    Maps semdt world bodies to the bullet collision objects they are checked by: one per
    collision sphere of a body that has any, otherwise one for its exact shape.
    """

    _checked_geometries: dict[Body, CheckedGeometry] = field(
        default_factory=dict, init=False
    )
    """
    What the objects of :attr:`body_to_bullet_objects` were built from.
    """

    _ordered_bullet_objects: list[bullet.CollisionObject] = field(
        default_factory=list, init=False
    )
    """
    The objects of :attr:`body_to_bullet_objects`, one after the other.

    This is only a cache for performance reasons.
    """

    _body_indices: npt.NDArray[np.int_] = field(
        default_factory=lambda: np.empty(0, dtype=int), init=False
    )
    """
    The index of the body of every object in :attr:`_ordered_bullet_objects` among the
    bodies with collision, in the same order.
    """

    _body_of_object: dict[UUID, Body] = field(default_factory=dict, init=False)
    """
    Maps the name of every bullet collision object to the body it is checked for.
    """

    mesh_decomposer: MeshDecomposer | None = field(default_factory=VHACDMeshDecomposer)
    """
    Decomposer used to split non-convex meshes into convex parts before handing them to
    Bullet.

    Defaults to VHACD; pass ``None`` to skip decomposition.
    """

    def sync_world_model(self) -> None:
        """
        Overrides :meth:`CollisionDetector.sync_world_model`: a body whose collision
        geometry is unchanged keeps its Bullet objects.
        """
        self.reset_cache()
        bodies = self._world.bodies_with_collision
        checked_geometries = {
            body: CheckedGeometry.from_body(body=body) for body in bodies
        }
        previous_objects = self.body_to_bullet_objects
        kept_bodies = {
            body
            for body in previous_objects
            if checked_geometries.get(body) == self._checked_geometries[body]
        }
        # Bullet takes objects of the same name for the same object, so the outdated
        # objects of a changed body leave before its new ones are added.
        for body in previous_objects.keys() - kept_bodies:
            for collision_object in previous_objects[body]:
                self.kineverse_world.remove_collision_object(collision_object)

        self.body_to_bullet_objects = {
            body: (
                previous_objects[body]
                if body in kept_bodies
                else self._add_bullet_objects(body=body)
            )
            for body in bodies
        }
        self._checked_geometries = checked_geometries
        self._body_of_object = {
            collision_object.name: body
            for body, collision_objects in self.body_to_bullet_objects.items()
            for collision_object in collision_objects
        }
        self._ordered_bullet_objects = [
            collision_object
            for collision_objects in self.body_to_bullet_objects.values()
            for collision_object in collision_objects
        ]
        self._body_indices = np.repeat(
            np.arange(len(self.body_to_bullet_objects)),
            [len(objects) for objects in self.body_to_bullet_objects.values()],
        )

    def sync_world_state(self) -> None:
        if not self._ordered_bullet_objects:
            return
        root_T_bodies = self.get_all_collision_fks().reshape(-1, 4, 4)
        bullet.batch_set_transforms(
            self._ordered_bullet_objects,
            root_T_bodies[self._body_indices].reshape(-1, 4),
        )

    def _add_bullet_objects(self, *, body: Body) -> list[bullet.CollisionObject]:
        """
        Add the bullet collision objects of the body to the Bullet world, at the pose of
        the body: one per collision sphere if it has any, otherwise one for its exact
        shape.

        :return: The added objects.
        """
        collision_objects = create_objects_from_collision_spheres(body=body) or [
            create_shape_from_body(body=body, mesh_decomposer=self.mesh_decomposer)
        ]
        root_T_body = bullet.Transform.from_np(
            self._world.compute_forward_kinematics_np(root=self._world.root, tip=body)
        )
        for collision_object in collision_objects:
            # Bullet records every pair of overlapping objects, so objects added at the
            # origin first would all be paired with each other.
            collision_object.transform = root_T_body
            self.kineverse_world.add_collision_object(collision_object)
        return collision_objects

    def reset_cache(self):
        clear_memoization_cache(self)

    def __hash__(self):
        return hash(id(self))

    @memoize
    def collision_matrix_to_bullet_query(
        self, *, collision_matrix: CollisionMatrix
    ) -> dict[tuple[bullet.CollisionObject, bullet.CollisionObject], float]:
        """
        :param collision_matrix: The checks to perform.
        :return: Up to which distance each pair of collision objects is checked, where a
            body with collision spheres has one object per sphere.
        """
        return {
            object_pair: check.distance
            for check in collision_matrix.collision_checks
            for object_pair in product(
                *(self.body_to_bullet_objects[body] for body in check.bodies())
            )
        }

    @memoize
    def prepare_bullet_query(
        self, *, collision_matrix: CollisionMatrix
    ) -> bullet.PreparedDistanceQuery:
        """
        :param collision_matrix: The checks to perform.
        :return: The checks of :meth:`collision_matrix_to_bullet_query`, converted for
            Bullet once so that every collision check can reuse them.
        """
        return bullet.PreparedDistanceQuery(
            self.collision_matrix_to_bullet_query(collision_matrix=collision_matrix)
        )

    def check_collisions(
        self, *, collision_matrix: CollisionMatrix
    ) -> CollisionCheckingResult:

        query = self.prepare_bullet_query(collision_matrix=collision_matrix)
        result: list[bullet.Collision] = self.kineverse_world.get_closest_prepared(
            query
        )
        return CollisionCheckingResult(
            contacts=[
                ClosestPoints(
                    body_a=self._body_of_object[collision.obj_a.name],
                    body_b=self._body_of_object[collision.obj_b.name],
                    distance=collision.contact_distance,
                    root_P_point_on_body_a=collision.map_P_pa,
                    root_P_point_on_body_b=collision.map_P_pb,
                    root_V_contact_normal_from_b_to_a=collision.world_V_n,
                )
                for collision in result
            ]
        )
