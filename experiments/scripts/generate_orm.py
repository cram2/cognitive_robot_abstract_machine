"""
Generate the ORM interface of the experiments package.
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
import experiments.control_loop_experiments.control_loop_profiler
import experiments.spatial_math_experiments.benchmark
from experiments.causal_structure_learning import (
    report,
    runner,
    structural_causal_models,
    truth,
)
from experiments.causal_structure_learning.datasets import Dataset, DatasetGenerator
from experiments.causal_structure_learning.metrics import (
    EffectQuestion,
    InterventionalEstimator,
    QuestionChoice,
)
from experiments.causal_structure_learning.networks import BayesianNetworkFile

# benchmarking measures a running system instead of describing it
ignored_classes = set(classes_of_module(experiments.control_loop_experiments.scenarios))
ignored_classes |= set(
    classes_of_module(experiments.control_loop_experiments.benchmark)
)
ignored_classes |= set(
    classes_of_module(experiments.control_loop_experiments.control_loop_profiler)
)
ignored_classes |= set(
    classes_of_module(experiments.spatial_math_experiments.benchmark)
)

# the causal structure learning benchmark stores its rows; these classes compute them or
# hold the models and the data the rows are drawn from
for module in (report, runner, structural_causal_models, truth):
    ignored_classes |= set(classes_of_module(module))
ignored_classes |= {
    Dataset,
    DatasetGenerator,
    EffectQuestion,
    InterventionalEstimator,
    QuestionChoice,
    BayesianNetworkFile,
}

# Create an ORMatic object with the classes to be mapped
ormatic = ORMatic.from_package(
    packages=[experiments],
    ormatic_interface_dependencies=[coraplex.orm.ormatic_interface],
    ignored_classes=ignored_classes,
    type_mappings={},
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
