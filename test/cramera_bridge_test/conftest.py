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

from ..orm_interface_build import regenerate_orm_interfaces

regenerate_orm_interfaces(ObjectRelationalMappingPackage.CORAPLEX)


# %% worlds

import pytest

from .dataset.worlds import KitchenWorld, RobotWorld, TexturedWorld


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
