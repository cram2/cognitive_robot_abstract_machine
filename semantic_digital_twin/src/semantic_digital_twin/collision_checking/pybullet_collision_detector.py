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
from typing_extensions import Any, Callable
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
from semantic_digital_twin.collision_checking.collision_matrix import (
    CollisionCheck,
    CollisionMatrix,
)
from semantic_digital_twin.collision_checking.collision_spheres import CollisionSphere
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


def create_object_from_sphere(
    *, body: Body, sphere: CollisionSphere
) -> bullet.CollisionObject:
    """
    Creates a bullet collision object from a sphere that stands in for a body.

    :param body: The body the sphere stands in for.
    :param sphere: The sphere.
    :return: The bullet collision object, whose transform is that of the body. Its name
        is unique, because bullet takes objects of the same name for the same object.
    """
    body_T_sphere = np.eye(4)
    body_T_sphere[:3, 3] = sphere.x, sphere.y, sphere.z
    shape = create_compound_shape(
        shapes_poses=[
            (
                bullet.Transform.from_np(body_T_sphere),
                create_sphere_shape(2 * sphere.radius),
            )
        ]
    )
    return create_object(uuid5(body.id, str(sphere)), shape)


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

    body_to_bullet_object: dict[Body, bullet.CollisionObject] = field(
        default_factory=dict, init=False
    )
    """
    Maps semdt world bodies to their bullet collision objects.
    """

    _ordered_bullet_objects: list[bullet.CollisionObject] = field(
        default_factory=list, init=False
    )
    """
    The bullet collision objects in the order they are added to the world.

    This is only a cache for performance reasons.
    """

    _sphere_objects: dict[tuple[Body, CollisionSphere], bullet.CollisionObject] = field(
        default_factory=dict, init=False
    )
    """
    The bullet collision object of every sphere that stands in for a body.
    """

    _body_of_sphere_object: dict[UUID, Body] = field(default_factory=dict, init=False)
    """
    Maps the name of the bullet collision object of a sphere to the body the sphere
    stands in for.
    """

    _sphere_body_indices: npt.NDArray[np.int_] = field(
        default_factory=lambda: np.empty(0, dtype=int), init=False
    )
    """
    The index in :attr:`_ordered_bullet_objects` of the body of every object in
    :attr:`_sphere_objects`, in the same order.
    """

    mesh_decomposer: MeshDecomposer | None = field(default_factory=VHACDMeshDecomposer)
    """
    Decomposer used to split non-convex meshes into convex parts before handing them to
    Bullet.

    Defaults to VHACD; pass ``None`` to skip decomposition.
    """

    def sync_world_model(self) -> None:
        self.reset_cache()
        self.clear()
        self.body_to_bullet_object = {}
        self._sphere_objects = {}
        self._body_of_sphere_object = {}
        self._sphere_body_indices = np.empty(0, dtype=int)
        if self._world.is_empty():
            return
        for body in self._world.bodies_with_collision:
            self.add_body(body=body)
        self._ordered_bullet_objects = list(self.body_to_bullet_object.values())

    def clear(self):
        for o in self.kineverse_world.collision_objects:
            self.kineverse_world.remove_collision_object(o)

    def sync_world_state(self) -> None:
        if len(self._ordered_bullet_objects) > 0:
            bullet.batch_set_transforms(
                self._ordered_bullet_objects,
                self.get_all_collision_fks(),
            )
        self._sync_sphere_state()

    def _sync_sphere_state(self) -> None:
        """
        Move the collision objects of all spheres to where their bodies are.
        """
        if not self._sphere_objects:
            return
        root_T_bodies = self.get_all_collision_fks().reshape(-1, 4, 4)
        bullet.batch_set_transforms(
            list(self._sphere_objects.values()),
            root_T_bodies[self._sphere_body_indices].reshape(-1, 4),
        )

    def _add_missing_spheres(self, *, collision_matrix: CollisionMatrix) -> None:
        """
        Add a collision object for every sphere of `collision_matrix` that has none yet,
        placed where its body is.

        :param collision_matrix: The matrix whose spheres are about to be checked.
        """
        missing_spheres = {
            (body, sphere): None
            for check in collision_matrix.collision_checks
            for body in check.bodies()
            for sphere in collision_matrix.find_spheres(
                body=body, collision_check=check
            )
            if (body, sphere) not in self._sphere_objects
        }
        if not missing_spheres:
            return
        for body, sphere in missing_spheres:
            sphere_object = create_object_from_sphere(body=body, sphere=sphere)
            self.kineverse_world.add_collision_object(sphere_object)
            self._sphere_objects[body, sphere] = sphere_object
            self._body_of_sphere_object[sphere_object.name] = body
        index_of_body = {
            body: index for index, body in enumerate(self.body_to_bullet_object)
        }
        self._sphere_body_indices = np.array(
            [index_of_body[body] for body, _ in self._sphere_objects]
        )
        self._sync_sphere_state()

    def _objects_to_check(
        self,
        *,
        body: Body,
        collision_check: CollisionCheck,
        collision_matrix: CollisionMatrix,
    ) -> list[bullet.CollisionObject]:
        """
        :param body: One of the two bodies of `collision_check`.
        :param collision_check: A check of `collision_matrix`.
        :param collision_matrix: The matrix being checked.
        :return: The collision objects of the spheres standing in for `body` in this
            check, or the one of its exact shape if there are none.
        """
        spheres = collision_matrix.find_spheres(
            body=body, collision_check=collision_check
        )
        if not spheres:
            return [self.body_to_bullet_object[body]]
        return [self._sphere_objects[body, sphere] for sphere in spheres]

    def _body_of_object(self, *, collision_object: bullet.CollisionObject) -> Body:
        """
        :param collision_object: The collision object of a body or of a sphere.
        :return: That body, or the body the sphere stands in for.
        """
        body = self._body_of_sphere_object.get(collision_object.name)
        if body is not None:
            return body
        return self._world.get_kinematic_structure_entity_by_id(
            entity_id=collision_object.name
        )

    def add_body(self, *, body: Body) -> None:
        """
        Add the collision shapes of the body to the Bullet world.
        """
        o = create_shape_from_body(body=body, mesh_decomposer=self.mesh_decomposer)
        self.kineverse_world.add_collision_object(o)
        self.body_to_bullet_object[body] = o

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
            body that spheres stand in for has one object per sphere.
        """
        self._add_missing_spheres(collision_matrix=collision_matrix)
        return {
            object_pair: check.distance
            for check in collision_matrix.collision_checks
            for object_pair in product(
                *(
                    self._objects_to_check(
                        body=body,
                        collision_check=check,
                        collision_matrix=collision_matrix,
                    )
                    for body in check.bodies()
                )
            )
        }

    def check_collisions(
        self, *, collision_matrix: CollisionMatrix
    ) -> CollisionCheckingResult:

        query = self.collision_matrix_to_bullet_query(collision_matrix=collision_matrix)
        result: list[bullet.Collision] = (
            self.kineverse_world.get_closest_filtered_map_batch(query)
        )
        return CollisionCheckingResult(
            contacts=[
                ClosestPoints(
                    body_a=self._body_of_object(collision_object=collision.obj_a),
                    body_b=self._body_of_object(collision_object=collision.obj_b),
                    distance=collision.contact_distance,
                    root_P_point_on_body_a=collision.map_P_pa,
                    root_P_point_on_body_b=collision.map_P_pb,
                    root_V_contact_normal_from_b_to_a=collision.world_V_n,
                )
                for collision in result
            ]
        )
