"""
Tests that every package of the workspace has the version of its release.
"""

from __future__ import annotations

import importlib
import importlib.metadata
from pathlib import Path

PACKAGES = [
    "cognitive_robot_abstract_machine",
    "coraplex",
    "cramph",
    "experiments",
    "giskardpy",
    "krrood",
    "krrood.probabilistic_models",
    "krrood.random_events",
    "krrood_compute_resources",
    "krrood_spatial_math",
    "krrood_synchronization",
    "physics_simulators",
    "robokudo",
    "segmind",
    "semantic_digital_twin",
]

REPOSITORY_ROOT = Path(__file__).parents[2]
"""
The root of the monorepo, whose ``VERSION`` file holds the version of every package not
released with krrood.
"""

KRROOD_PACKAGES = ["krrood", "krrood.probabilistic_models", "krrood.random_events"]
"""
The packages released at the version in ``krrood/VERSION``.
"""


def expected_version(package_name: str) -> str:
    """
    :param package_name: A package of :data:`PACKAGES`.
    :return: The version of the release the package belongs to.
    """
    directory = (
        REPOSITORY_ROOT / "krrood"
        if package_name in KRROOD_PACKAGES
        else REPOSITORY_ROOT
    )
    return (directory / "VERSION").read_text().strip()


def test_all_package_versions_match_their_release_version() -> None:
    """
    Every workspace package reports the version of its release: krrood's for the
    packages of the krrood family, the repository's for every other.
    """
    for package_name in PACKAGES:
        version = (
            importlib.metadata.version(package_name)
            if package_name == "krrood"
            else importlib.import_module(package_name).__version__
        )
        assert version == expected_version(package_name), package_name
