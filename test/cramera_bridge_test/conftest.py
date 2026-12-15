"""
Shared fixtures of the cramera-bridge tests.
"""

from __future__ import annotations

# %% ORM interfaces

# Built before the imports below, which read a mapped datastructure: pytest imports every
# conftest of a run before calling any hook, so a hook would fire too late. The build runs
# once per process and never on an xdist worker.
from cognitive_robot_abstract_machine.orm_interfaces import (
    ObjectRelationalMappingPackage,
)

from cramera.locations import DataLocations
from cramera_protocol.viewer import EnvironmentVariable

from ..orm_interface_build import regenerate_orm_interfaces

regenerate_orm_interfaces(ObjectRelationalMappingPackage.CORAPLEX)


# %% worlds

from pathlib import Path

import pytest

from .dataset.worlds import (
    CUP_MESH,
    ROS_PACKAGE_NAME,
    KitchenWorld,
    RobotWorld,
    TexturedWorld,
)


@pytest.fixture
def kitchen() -> KitchenWorld:
    """
    :return: A new kitchen world.
    """
    return KitchenWorld.build()


@pytest.fixture
def textured() -> TexturedWorld:
    """
    :return: A new world of textured surfaces.
    """
    return TexturedWorld.build()


@pytest.fixture(scope="session")
def robot_world() -> RobotWorld:
    """
    :return: A world holding a PR2, shared by the tests that only read it.
    """
    return RobotWorld.build()


@pytest.fixture
def ros_package(tmp_path, monkeypatch) -> Path:
    """
    Write a ROS package holding the cup's mesh and material library under
    ``objects``, where ``PACKAGED_CUP`` of :mod:`dataset.worlds` names the mesh.
    ``ROS_PACKAGE_PATH`` is replaced by the package's folder for the test: CRAM
    finds a package there only by an entry that is the package's folder itself.

    :return: The package's folder.
    """
    package = tmp_path / ROS_PACKAGE_NAME
    (package / "objects").mkdir(parents=True)
    for source in (CUP_MESH, CUP_MESH.with_suffix(".mtl")):
        (package / "objects" / source.name).write_bytes(source.read_bytes())
    monkeypatch.setenv("ROS_PACKAGE_PATH", str(package))
    return package
@pytest.fixture
def locations(tmp_path, monkeypatch) -> DataLocations:
    """
    :return: Data locations below the test's directory, which demos read from the
        environment.
    """
    monkeypatch.setenv(EnvironmentVariable.DATA, str(tmp_path / "data"))
    return DataLocations(data=tmp_path / "data", shared_scenes=None)


