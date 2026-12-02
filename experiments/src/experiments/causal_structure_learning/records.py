"""
The records of the causal structure learning benchmark besides its rows: the runs it
consists of and where their output goes.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from experiments.causal_structure_learning.datasets import (
    Dataset,
    DatasetSpecification,
    Mechanism,
)
from experiments.causal_structure_learning.learners import (
    BenchmarkLearner,
    KnowledgeCondition,
)
from experiments.causal_structure_learning.metrics import (
    GraphScores,
    IdentificationShares,
    InterventionalErrors,
)
from experiments.causal_structure_learning.rows import StructureRun
from experiments.experiment_definitions import RunStatus

# %% the output directory


class OutputDirectory(StrEnum):
    """
    The directories of a benchmark's output directory.
    """

    RUNS = "runs"
    LOGS = "logs"


# %% one run


@dataclass(kw_only=True, frozen=True)
class BenchmarkRun:
    """
    One learner, given one kind of knowledge, on one dataset.
    """

    specification: DatasetSpecification
    """
    The dataset.
    """

    learner: BenchmarkLearner
    """
    The learner configuration.
    """

    knowledge: KnowledgeCondition
    """
    What the learner is told in advance.
    """

    @property
    def key(self) -> str:
        """
        :return: A name of the run unique within a benchmark, usable as a file name.
        """
        return (
            f"{self.learner.name.lower()}.{self.knowledge.name.lower()}"
            f".{self.specification.key}"
        )

    def row_file(self, *, output: Path) -> Path:
        """
        :param output: The benchmark's output directory.
        :return: The file the run's row is written to.
        """
        return output / OutputDirectory.RUNS / f"{self.key}.json"

    def arguments(self) -> list[str]:
        """
        :return: The command line arguments that name the run.
        """
        return [
            "--learner",
            self.learner.name,
            "--knowledge",
            self.knowledge.name,
            "--mechanism",
            self.specification.mechanism.name,
            "--node-count",
            str(self.specification.node_count),
            "--hidden-count",
            str(self.specification.hidden_count),
            "--sample-count",
            str(self.specification.sample_count),
            "--seed",
            str(self.specification.seed),
            "--expected-parent-count",
            str(self.specification.expected_parent_count),
        ]

    @classmethod
    def from_arguments(cls, *, arguments: argparse.Namespace) -> BenchmarkRun:
        """
        :param arguments: The parsed command line arguments of :meth:`arguments`.
        :return: The run they name.
        """
        return cls(
            specification=DatasetSpecification(
                mechanism=Mechanism[arguments.mechanism],
                node_count=arguments.node_count,
                hidden_count=arguments.hidden_count,
                sample_count=arguments.sample_count,
                seed=arguments.seed,
                expected_parent_count=arguments.expected_parent_count,
            ),
            learner=BenchmarkLearner[arguments.learner],
            knowledge=KnowledgeCondition[arguments.knowledge],
        )

    def row(
        self,
        *,
        dataset: Dataset,
        status: RunStatus,
        learning_seconds: float | None = None,
        graph_scores: GraphScores | None = None,
        identification: IdentificationShares | None = None,
        interventional: InterventionalErrors | None = None,
    ) -> StructureRun:
        """
        :return: The run's row, with absent measurements where none are given.
        """
        continuous = not self.specification.mechanism.is_discrete
        return StructureRun(
            learner=self.learner,
            knowledge=self.knowledge,
            mechanism=self.specification.mechanism,
            node_count=self.specification.node_count,
            hidden_count=self.specification.hidden_count,
            expected_parent_count=self.specification.expected_parent_count,
            sample_count=self.specification.sample_count,
            seed=self.specification.seed,
            assumptions_hold=self.learner.assumptions_hold(
                specification=self.specification
            ),
            variance_sortability=(
                dataset.variance_sortability() if continuous else None
            ),
            coefficient_of_determination_sortability=(
                dataset.coefficient_of_determination_sortability()
                if continuous
                else None
            ),
            status=status,
            learning_seconds=learning_seconds,
            graph_scores=graph_scores or GraphScores.absent(),
            identification=identification or IdentificationShares.absent(),
            interventional=interventional or InterventionalErrors.absent(),
        )
