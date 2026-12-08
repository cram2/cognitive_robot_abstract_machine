"""
Tests of collision detection with Bullet.
"""

from __future__ import annotations

import copy
import math
import os
from dataclasses import dataclass, field, replace

import giskardpy_bullet_bindings as pb
import numpy as np
import pytest
import trimesh
from pathlib import Path
from typing_extensions import Any

from semantic_digital_twin.adapters.mesh import STLParser
from semantic_digital_twin.collision_checking import pybullet_collision_detector
from semantic_digital_twin.collision_checking.pybullet_collision_detector import (
    BulletCollisionDetector,
    clear_cache,
    convert_to_decomposed_obj_and_save_in_tmp,
    convert_to_obj_and_save_in_tmp,
    create_shape_from_geometry,
    trimesh_quantized_hash,
)
from semantic_digital_twin.utils import create_cache_dir
from semantic_digital_twin.pipeline.mesh_decomposition.base import MeshDecomposer
from semantic_digital_twin.pipeline.mesh_decomposition.bullet_vhacd import (
    BulletVHACDMeshDecomposer,
)
from semantic_digital_twin.pipeline.mesh_decomposition.coacd import COACDMeshDecomposer
from semantic_digital_twin.pipeline.mesh_decomposition.vhacd import VHACDMeshDecomposer
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.testing import world_setup_simple
from semantic_digital_twin.world_description.geometry import (
    Mesh,
    MeshFileFormat,
    Scale,
    Shape,
)
from semantic_digital_twin.world_description.world_entity import Body


@pytest.fixture
def cache_dir():
    return create_cache_dir("tmp")


@pytest.fixture
def clean_cache(cache_dir):
    clear_cache(cache_dir)
    yield
    clear_cache(cache_dir)


@pytest.fixture
def non_convex_mesh():
    """
    :return: The collision mesh of the jeroen cup.
    """
    stl_path = "package://iai_objects/objects/jeroen_cup.stl"
    world_with_stl = STLParser(file_path=stl_path).create_world()
    body: Body = world_with_stl.root
    return body.collision[0]


@pytest.fixture
def scaled_non_convex_mesh(non_convex_mesh):
    return Mesh.from_trimesh(
        mesh=non_convex_mesh.mesh, scale=Scale(x=0.5, y=0.5, z=0.5)
    )


@pytest.fixture
def convex_mesh():
    # A box is convex
    return Mesh.box(extents=(1, 1, 1))


@pytest.fixture(
    scope="module",
    params=[
        COACDMeshDecomposer(threshold=0.2),
        VHACDMeshDecomposer(),
        BulletVHACDMeshDecomposer(),
    ],
    ids=["coacd", "vhacd", "bullet_vhacd"],
)
def mesh_decomposer(request: pytest.FixtureRequest) -> MeshDecomposer:
    """
    One decomposer of each kind.

    CoACD runs at a coarse threshold: at its default it takes most of a minute to
    decompose the cup, and these tests only need more than one convex part.
    """
    return request.param


def test_convert_non_convex_mesh_decomposes(
    clean_cache, cache_dir, non_convex_mesh, mesh_decomposer
):
    """
    Test that for a non-convex mesh, the function produces a valid .obj file in the
    cache directory.
    """
    output_path = convert_to_decomposed_obj_and_save_in_tmp(
        non_convex_mesh, mesh_decomposer=mesh_decomposer, cache_dir=cache_dir
    )

    assert os.path.exists(output_path)
    assert output_path.endswith(".obj")
    assert str(cache_dir) in output_path
    # The decomposer should have produced multiple convex parts, written as multiple
    # 'o' groups in the OBJ. A single-group OBJ would mean decomposition didn't run.
    n_objects = sum(1 for line in open(output_path) if line.startswith("o "))
    assert n_objects > 1
    assert os.path.getsize(output_path) > 0


def test_convert_convex_mesh_saves_directly(clean_cache, cache_dir, convex_mesh):
    """
    Test that for a convex mesh, the function saves it as an .obj file.
    """
    output_path = convert_to_decomposed_obj_and_save_in_tmp(
        convex_mesh, cache_dir=cache_dir
    )

    assert os.path.exists(output_path)
    assert output_path.endswith(".obj")
    assert str(cache_dir) in output_path


def test_convert_caching_behavior(
    clean_cache, cache_dir, non_convex_mesh, mesh_decomposer
):
    """
    Test that calling the function twice with the same mesh returns the same file path
    and does not re-run the decomposition process (same modification time).
    """
    path1 = convert_to_decomposed_obj_and_save_in_tmp(
        non_convex_mesh, mesh_decomposer=mesh_decomposer, cache_dir=cache_dir
    )

    # Capture modification time
    mtime1 = os.path.getmtime(path1)

    path2 = convert_to_decomposed_obj_and_save_in_tmp(
        non_convex_mesh, mesh_decomposer=mesh_decomposer, cache_dir=cache_dir
    )

    assert path1 == path2
    assert os.path.getmtime(path2) == mtime1


def test_generated_obj_is_loadable(
    clean_cache, cache_dir, non_convex_mesh, mesh_decomposer
):
    """
    Verify that the generated file can be loaded via pb.load_convex_shape.
    """
    output_path = convert_to_decomposed_obj_and_save_in_tmp(
        non_convex_mesh, mesh_decomposer=mesh_decomposer, cache_dir=cache_dir
    )
    shape = pb.load_convex_shape(
        output_path, single_shape=False, scaling=pb.Vector3(1, 1, 1)
    )
    assert shape is not None


def test_create_shape_from_geometry_reuses_shape_for_repeated_geometry(
    non_convex_mesh, monkeypatch
):
    """
    Independent copies of the same mesh geometry (as produced by ``deepcopy`` of a
    ``World``) must not each re-load the mesh file from disk.
    """
    monkeypatch.setattr(pybullet_collision_detector, "_shape_cache", {})

    load_calls = []
    original_load_in_meters = Mesh._load_in_meters

    def counting_load_in_meters(*, filename, process=True):
        load_calls.append(filename)
        return original_load_in_meters(filename=filename, process=process)

    monkeypatch.setattr(Mesh, "_load_in_meters", staticmethod(counting_load_in_meters))

    geometry_copies = [non_convex_mesh.copy_without_reference_frame() for _ in range(3)]
    for geometry in geometry_copies:
        create_shape_from_geometry(geometry=geometry)

    assert len(load_calls) == 1


def test_create_shape_from_geometry_shared_shape_does_not_leak_pose_between_worlds(
    world_setup_simple,
):
    """
    Two independent ``BulletCollisionDetector`` instances built from worlds with
    identical geometry may end up sharing the same cached ``bullet.CollisionShape``.

    Moving a body's pose in one world must not affect collision results in the other.
    """
    world_a, box_a, cylinder_a, sphere_a, mesh_a, compound_a = world_setup_simple
    world_b = copy.deepcopy(world_a)
    box_b = world_b.get_kinematic_structure_entity_by_id(entity_id=box_a.id)
    cylinder_b = world_b.get_kinematic_structure_entity_by_id(entity_id=cylinder_a.id)

    detector_a = BulletCollisionDetector(_world=world_a)
    detector_b = BulletCollisionDetector(_world=world_b)

    baseline_collision_b = detector_b.check_collision_between_bodies(
        body_a=box_b, body_b=cylinder_b, distance=10
    )
    baseline_distance_b = baseline_collision_b.distance

    box_a.parent_connection.origin = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=5, y=5, z=5, reference_frame=box_a.parent_kinematic_structure_entity
        )
    )
    world_a.notify_state_change()

    collision_b_after = detector_b.check_collision_between_bodies(
        body_a=box_b, body_b=cylinder_b, distance=10
    )

    assert collision_b_after.distance == pytest.approx(baseline_distance_b)


# %% reading the cache while a mesh is decomposed


@dataclass(kw_only=True)
class DecomposerWatchingTheCache(MeshDecomposer):
    """
    A decomposer that notes, whenever it decomposes, whether the decomposition's cache
    file can already be read, and splits every mesh into two boxes.
    """

    cache_file: Path = field(kw_only=True)
    """
    The file the finished decomposition is cached in.
    """

    cache_file_existed: list[bool] = field(default_factory=list)
    """
    Whether :attr:`cache_file` existed, at each decomposition.
    """

    def apply_to_mesh(self, *, mesh: Mesh) -> list[Shape]:
        return [Mesh.box(extents=(1, 1, 1)), Mesh.box(extents=(2, 1, 1))]

    def apply_to_mesh_and_save(self, *, mesh: Mesh, output_path: str) -> str:
        self.cache_file_existed.append(self.cache_file.exists())
        trimesh.Scene([part.mesh for part in self.apply_to_mesh(mesh=mesh)]).export(
            output_path, file_type="obj"
        )
        return output_path


def test_a_decomposition_appears_in_the_cache_only_once_it_is_finished(
    clean_cache, cache_dir, non_convex_mesh
):
    """
    A process that finds a mesh's cache file reads it as the finished decomposition, so
    the file must not exist while the mesh is still being decomposed.
    """
    decomposer = DecomposerWatchingTheCache(
        cache_file=cache_dir / f"{trimesh_quantized_hash(non_convex_mesh.mesh)}.obj"
    )

    cached = convert_to_decomposed_obj_and_save_in_tmp(
        non_convex_mesh, mesh_decomposer=decomposer, cache_dir=cache_dir
    )

    assert decomposer.cache_file_existed == [False]
    assert cached == str(decomposer.cache_file)
    assert sum(1 for line in open(cached) if line.startswith("o ")) == len(
        decomposer.apply_to_mesh(mesh=non_convex_mesh)
    )


# %% mesh files Bullet cannot read


def bounds_of(shape: pb.CollisionShape) -> list[list[float]]:
    """
    :return: The lower and upper corner of the shape's axis-aligned bounding box.
    """
    return [
        corner.to_np()[:3].tolist()
        for corner in shape.get_aabb(pb.Transform.identity())
    ]


def test_mesh_in_a_file_bullet_cannot_read_collides_like_the_same_mesh_in_obj(
    monkeypatch,
):
    monkeypatch.setattr(pybullet_collision_detector, "_shape_cache", {})
    box = trimesh.creation.box(extents=(1.0, 2.0, 3.0))
    meshes = [
        Mesh.from_trimesh(
            mesh=box, scale=Scale(x=2.0, y=1.0, z=1.0), file_type=file_format
        )
        for file_format in (MeshFileFormat.GLB, MeshFileFormat.OBJ)
    ]

    glb_shape, obj_shape = [
        create_shape_from_geometry(geometry=mesh) for mesh in meshes
    ]

    assert bounds_of(glb_shape) == bounds_of(obj_shape)


def test_a_collada_mesh_reaches_bullet_as_a_copy_in_obj(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Bullet's own COLLADA loader hangs on some files, such as a box of the AWS small
    warehouse world, so it is never handed one.
    """
    monkeypatch.setattr(pybullet_collision_detector, "_shape_cache", {})
    mesh = Mesh.from_trimesh(
        mesh=trimesh.creation.box(extents=(1.0, 2.0, 3.0)),
        file_type=MeshFileFormat.DAE,
    )
    loaded_files = []
    load_convex_shape = pybullet_collision_detector.bullet.load_convex_shape

    def record_loaded_file(file_name: str, **kwargs: Any) -> pb.CollisionShape:
        loaded_files.append(file_name)
        return load_convex_shape(file_name, **kwargs)

    monkeypatch.setattr(
        pybullet_collision_detector.bullet, "load_convex_shape", record_loaded_file
    )

    create_shape_from_geometry(geometry=mesh)

    assert loaded_files == [convert_to_obj_and_save_in_tmp(mesh=mesh)]


def test_a_cached_copy_of_a_mesh_is_not_taken_for_its_decomposition(
    clean_cache, cache_dir, non_convex_mesh
):
    decomposer = DecomposerWatchingTheCache(
        cache_file=cache_dir / f"{trimesh_quantized_hash(non_convex_mesh.mesh)}.obj"
    )
    convert_to_obj_and_save_in_tmp(mesh=non_convex_mesh, cache_dir=cache_dir)

    decomposition = convert_to_decomposed_obj_and_save_in_tmp(
        non_convex_mesh, mesh_decomposer=decomposer, cache_dir=cache_dir
    )

    assert sum(1 for line in open(decomposition) if line.startswith("o ")) == len(
        decomposer.apply_to_mesh(mesh=non_convex_mesh)
    )


def test_a_cached_decomposition_is_not_taken_for_a_copy_of_the_mesh(
    clean_cache, cache_dir, non_convex_mesh
):
    decomposer = DecomposerWatchingTheCache(
        cache_file=cache_dir / f"{trimesh_quantized_hash(non_convex_mesh.mesh)}.obj"
    )
    convert_to_decomposed_obj_and_save_in_tmp(
        non_convex_mesh, mesh_decomposer=decomposer, cache_dir=cache_dir
    )

    copy = trimesh.load(
        convert_to_obj_and_save_in_tmp(mesh=non_convex_mesh, cache_dir=cache_dir),
        force="mesh",
        process=False,
    )

    assert len(copy.faces) == len(non_convex_mesh.unscaled_mesh.faces)


# %% meshes turned within their file


def test_a_mesh_turned_within_its_file_collides_like_its_turned_vertices(monkeypatch):
    """
    The turned mesh shares its file with an unturned one Bullet loaded before.
    """
    monkeypatch.setattr(pybullet_collision_detector, "_shape_cache", {})
    unturned = Mesh.from_trimesh(
        mesh=trimesh.creation.box(extents=(1.0, 2.0, 3.0)),
        scale=Scale(x=0.5, y=0.5, z=0.5),
        file_type=MeshFileFormat.OBJ,
    )
    turned = replace(
        unturned,
        file_T_mesh=HomogeneousTransformationMatrix3Dimensional.from_xyz_quaternion(
            quat_w=math.sqrt(0.5), quat_x=math.sqrt(0.5)
        ),
    )
    turned_vertices = Mesh.from_trimesh(
        mesh=turned.unscaled_mesh, scale=turned.scale, file_type=MeshFileFormat.OBJ
    )
    create_shape_from_geometry(geometry=unturned)

    turned_shape = create_shape_from_geometry(geometry=turned)

    assert bounds_of(turned_shape) == bounds_of(
        create_shape_from_geometry(geometry=turned_vertices)
    )


# %% scaled meshes


def test_decomposition_of_scaled_mesh_has_the_scaled_size(
    clean_cache, cache_dir, scaled_non_convex_mesh, mesh_decomposer
):
    """
    The convex parts a decomposer writes cover the mesh with its scale applied once.
    """
    scaled_extents = scaled_non_convex_mesh.mesh.extents.copy()
    output_path = convert_to_decomposed_obj_and_save_in_tmp(
        scaled_non_convex_mesh, mesh_decomposer=mesh_decomposer, cache_dir=cache_dir
    )
    decomposition = trimesh.load(output_path, force="mesh", process=False)
    assert decomposition.extents == pytest.approx(scaled_extents, abs=0.005)


def test_collision_shape_of_scaled_non_convex_mesh_has_the_scaled_size(
    scaled_non_convex_mesh, monkeypatch
):
    """
    The collision shape of a decomposed mesh is as large as the mesh with its scale
    applied once.
    """
    monkeypatch.setattr(pybullet_collision_detector, "_shape_cache", {})
    shape = create_shape_from_geometry(
        geometry=scaled_non_convex_mesh, mesh_decomposer=VHACDMeshDecomposer()
    )
    lower, upper = shape.get_aabb(pb.Transform.identity())
    extents = np.array([upper.x - lower.x, upper.y - lower.y, upper.z - lower.z])
    assert extents == pytest.approx(scaled_non_convex_mesh.mesh.extents, abs=0.005)
