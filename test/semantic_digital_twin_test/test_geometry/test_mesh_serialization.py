"""
Tests that the meshes reading one file share its serialized geometry, for as long as one
of them exists.
"""

from __future__ import annotations

import gc
import os
from copy import deepcopy

import pytest
import trimesh

from krrood.adapters.json_serializer import to_json
from semantic_digital_twin.world_description.geometry import (
    Mesh,
    Scale,
    SerializedMeshGeometries,
)

# %% a mesh file, and the times it is read


@pytest.fixture
def mesh() -> Mesh:
    """
    A mesh with a file of its own.
    """
    return Mesh.from_trimesh(mesh=trimesh.creation.box(extents=(1.0, 1.0, 1.0)))


@pytest.fixture
def loaded_files(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """
    The files meshes were read from since the start of the test, one entry per read.
    """
    files = []
    load = Mesh._load_in_meters

    def recording_load(*, filename: str, process: bool = True) -> trimesh.Trimesh:
        files.append(filename)
        return load(filename=filename, process=process)

    monkeypatch.setattr(Mesh, "_load_in_meters", staticmethod(recording_load))
    return files


# %% reading a file once


def test_meshes_of_one_file_read_it_once_however_often_they_are_serialized(
    mesh: Mesh, loaded_files: list[str]
):
    """
    Another mesh of the file and a copy share the geometry, whatever their scale.
    """
    other_mesh = Mesh(filename=mesh.filename, scale=Scale(x=2.0, y=2.0, z=2.0))
    for _ in range(2):
        to_json(mesh)
        to_json(other_mesh)
        to_json(deepcopy(mesh))

    assert loaded_files == [mesh.filename]


def test_a_rewritten_file_is_read_again(mesh: Mesh):
    """
    A mesh is serialized with the geometry its file holds now.
    """
    json_before = to_json(mesh)
    modification_time = os.stat(mesh.filename).st_mtime
    trimesh.creation.box(extents=(2.0, 2.0, 2.0)).export(mesh.filename)
    os.utime(mesh.filename, (modification_time + 0.001, modification_time + 0.001))

    json_after = to_json(mesh)

    assert json_after == to_json(Mesh(filename=mesh.filename))
    assert json_after["mesh"] != json_before["mesh"]


def test_changing_a_document_leaves_the_next_one_alone(mesh: Mesh):
    """
    Every document has containers of its own.
    """
    expected = to_json(mesh)
    to_json(mesh)["mesh"]["vertices"].clear()

    assert to_json(mesh) == expected


# %% giving the geometry up


def test_the_geometry_is_dropped_with_the_last_mesh_using_it(mesh: Mesh):
    """
    A geometry outlives the mesh it was read for only while a copy of it exists.
    """
    geometries = SerializedMeshGeometries().geometries
    count_before = len(geometries)
    first, second = Mesh(filename=mesh.filename), Mesh(filename=mesh.filename)
    to_json(first)
    to_json(second)
    counts = []
    del first
    gc.collect()
    counts.append(len(geometries) - count_before)
    del second
    gc.collect()
    counts.append(len(geometries) - count_before)

    assert counts == [1, 0]
