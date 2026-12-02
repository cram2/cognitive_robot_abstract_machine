"""
Generate the ORM interface of krrood.probabilistic_models.
"""

from __future__ import annotations

import logging
from pathlib import Path

import krrood.probabilistic_models
from krrood.ormatic.ormatic import ORMatic
from krrood.probabilistic_models.orm.custom_types import (
    BackendArrayType,
    SeedSequenceType,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    BackendArray,
)
from krrood.probabilistic_models.seed_sequence import ComparableSeedSequence

ignored_classes = set()

dependencies = []

type_mappings = {
    BackendArray: BackendArrayType,
    ComparableSeedSequence: SeedSequenceType,
}


ormatic = ORMatic.from_package(
    packages=[krrood.probabilistic_models],
    ormatic_interface_dependencies=dependencies,
    ignored_classes=ignored_classes,
    type_mappings=type_mappings,
)
logging.getLogger("krrood").setLevel(logging.DEBUG)


ormatic.make_all_tables()

ormatic_interface_path = (
    Path(__file__).parents[1]
    / "src"
    / "krrood"
    / "probabilistic_models"
    / "orm"
    / "ormatic_interface.py"
)
with open(ormatic_interface_path, "w") as f:
    ormatic.to_sqlalchemy_file(file=f)
