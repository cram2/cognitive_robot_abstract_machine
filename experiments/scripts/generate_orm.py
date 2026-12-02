"""
Generate the ORM interface of experiments.
"""

from __future__ import annotations

import logging
from pathlib import Path

import experiments
import experiments.control_loop_experiments.benchmark
import experiments.control_loop_experiments.scenarios
import coraplex.orm.ormatic_interface

from krrood.ormatic.ormatic import ORMatic
from krrood.ormatic.utils import classes_of_module
from krrood.probabilistic_models.orm.custom_types import SeedSequenceType
from krrood.probabilistic_models.seed_sequence import ComparableSeedSequence
import experiments.control_loop_experiments.control_loop_profiler

# benchmarking measures a running system instead of describing it
ignored_classes = set(classes_of_module(experiments.control_loop_experiments.scenarios))
ignored_classes |= set(
    classes_of_module(experiments.control_loop_experiments.benchmark)
)
ignored_classes |= set(
    classes_of_module(experiments.control_loop_experiments.control_loop_profiler)
)

# Create an ORMatic object with the classes to be mapped
ormatic = ORMatic.from_package(
    packages=[experiments],
    ormatic_interface_dependencies=[coraplex.orm.ormatic_interface],
    ignored_classes=ignored_classes,
    type_mappings={ComparableSeedSequence: SeedSequenceType},
)
logging.getLogger("krrood").setLevel(logging.DEBUG)

# Generate the ORM classes
ormatic.make_all_tables()

ormatic_interface_path = (
    Path(__file__).parent.parent
    / "src"
    / "experiments"
    / "orm"
    / "ormatic_interface.py"
)
with open(ormatic_interface_path, "w") as f:
    ormatic.to_sqlalchemy_file(file=f)
