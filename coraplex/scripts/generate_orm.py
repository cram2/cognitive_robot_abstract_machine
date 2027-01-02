"""
Generates the object-relational mapping interface of coraplex.
"""

from __future__ import annotations

import logging
from pathlib import Path

import coraplex.locations.costmaps
import giskardpy.orm.ormatic_interface

from krrood.ormatic.ormatic import ORMatic
from krrood.class_diagrams.utils import classes_of_module

# ----------------------------------------------------------------------------------------------------------------------
# This script generates the ORM classes for the coraplex package
# ----------------------------------------------------------------------------------------------------------------------


ignored_classes = set(classes_of_module(coraplex.locations.costmaps))

dependencies = [giskardpy.orm.ormatic_interface]

# numpy and trimesh arrive through the dependency's type mappings
type_mappings = {}


# Create an ORMatic object with the classes to be mapped
ormatic = ORMatic.from_package(
    packages=[coraplex],
    ormatic_interface_dependencies=dependencies,
    ignored_classes=ignored_classes,
    type_mappings=type_mappings,
)
logging.getLogger("krrood").setLevel(logging.DEBUG)


# Generate the ORM classes
ormatic.make_all_tables()

ormatic_interface_path = (
    Path(__file__).parents[1] / "src" / "coraplex" / "orm" / "ormatic_interface.py"
)
with open(ormatic_interface_path, "w") as f:
    ormatic.to_sqlalchemy_file(file=f)
