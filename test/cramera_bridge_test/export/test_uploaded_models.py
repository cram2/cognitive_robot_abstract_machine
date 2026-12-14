"""
Uploaded model files read with the world's parsers and written as URDF files.
"""

from __future__ import annotations

import shutil
import xml.etree.ElementTree as ElementTree

import pytest

from cramera_bridge.exceptions import ModelWithoutShapes, UnreadableModelFile

pxr = pytest.importorskip("pxr")

from cramera_bridge.export.uploaded_models import REASON_LENGTH, UploadedModel
from cramera_protocol.scene_builder import ModelFormat

from ..dataset.bundles import (
    BUNDLED_CUP_URDF,
    CRATE_USD,
    DATASET,
    DRAWER_CABINET_URDF,
    EMPTY_USD,
)

CUP_OBJ = DATASET / "meshes" / "cup.obj"
"""
A mesh an uploaded URDF names beside itself.
"""


def joints_of(urdf) -> dict:
    """
    :return: The type of every joint of the URDF, by name.
    """
    document = ElementTree.parse(urdf).getroot()
    return {joint.get("name"): joint.get("type") for joint in document.iter("joint")}


def test_a_urdf_keeps_its_movable_joints(tmp_path):
    report = UploadedModel(DRAWER_CABINET_URDF, ModelFormat.URDF, "cabinet").write(
        tmp_path
    )
    assert report.urdf == tmp_path / "cabinet.urdf"
    assert "prismatic" in joints_of(report.urdf).values()


def test_a_mesh_beside_a_urdf_is_copied_and_referenced_relative_to_it(tmp_path):
    source = tmp_path / "upload" / "cup.urdf"
    source.parent.mkdir()
    shutil.copy(CUP_OBJ, source.parent / CUP_OBJ.name)
    source.write_text(
        '<robot name="cup"><link name="base"><visual><geometry>'
        f'<mesh filename="{CUP_OBJ.name}"/></geometry></visual></link></robot>',
        encoding="utf-8",
    )
    output = tmp_path / "out"
    report = UploadedModel(source, ModelFormat.URDF, "cup").write(output)
    document = ElementTree.parse(report.urdf).getroot()
    [reference] = [mesh.get("filename") for mesh in document.iter("mesh")]
    assert reference.endswith(CUP_OBJ.name)
    assert (output / reference).is_file()


def test_a_urdf_whose_mesh_is_not_found_is_unreadable_in_short(tmp_path):
    with pytest.raises(UnreadableModelFile) as refusal:
        UploadedModel(BUNDLED_CUP_URDF, ModelFormat.URDF, "cup").write(tmp_path)
    assert "no_such_cramera_package" in refusal.value.reason
    assert len(refusal.value.reason) <= REASON_LENGTH + 1


def test_a_usd_stage_becomes_a_urdf_with_its_shape(tmp_path):
    report = UploadedModel(CRATE_USD, ModelFormat.USDA, "crate").write(tmp_path)
    document = ElementTree.parse(report.urdf).getroot()
    assert document.get("name") == "crate"
    assert len(list(document.iter("visual"))) == 1


def test_a_file_the_parser_cannot_read_is_unreadable(tmp_path):
    source = tmp_path / "broken.urdf"
    source.write_text("no robot", encoding="utf-8")
    with pytest.raises(UnreadableModelFile):
        UploadedModel(source, ModelFormat.URDF, "broken").write(tmp_path / "out")


def test_a_stage_usd_cannot_open_is_unreadable(tmp_path):
    source = tmp_path / "broken.usdz"
    source.write_bytes(b"no stage")
    with pytest.raises(UnreadableModelFile):
        UploadedModel(source, ModelFormat.USDZ, "broken").write(tmp_path / "out")


def test_a_model_without_shapes_is_refused_before_anything_is_written(tmp_path):
    output = tmp_path / "out"
    with pytest.raises(ModelWithoutShapes):
        UploadedModel(EMPTY_USD, ModelFormat.USDA, "empty").write(output)
    assert not output.exists()
