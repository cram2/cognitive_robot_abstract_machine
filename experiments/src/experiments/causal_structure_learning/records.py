"""
The records of the causal structure learning benchmark besides its rows: the runs it
consists of and where their output goes.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from experiments.causal_structure_learning.datasets import (
    Dataset,
    DatasetSpecification,
)
from experiments.causal_structure_learning.learners import (
    BenchmarkLearner,
    KnowledgeCondition,
)
from experiments.causal_structure_learning.metrics import (
    AdjustmentDistances,
    GraphScores,
    IdentificationShares,
    InterventionalErrors,
)
from experiments.causal_structure_learning.rows import RefusalReason, StructureRun
from experiments.causal_structure_learning.self_compatibility import SelfCompatibility
from experiments.experiment_definitions import RunStatus

# %% the output directory


class OutputFile(StrEnum):
    """
    The files and directories of a benchmark's output directory.
    """

    DATABASE = "results.sqlite"
    LOGS = "logs"
    REPORT = "tables.typ"


# %% one run


@dataclass(kw_only=True, frozen=True)
class StructureLearningRun:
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

    self_compatibility: SelfCompatibility | None = None
    """
    How the learner's self-compatibility is measured; ``None`` leaves it unmeasured.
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

    @classmethod
    def from_row(cls, *, row: StructureRun) -> StructureLearningRun:
        """
        :param row: A run's row.
        :return: The run.
        """
        return cls(
            specification=DatasetSpecification(
                mechanism=row.mechanism,
                node_count=row.node_count,
                hidden_count=row.hidden_count,
                sample_count=row.sample_count,
                seed_sequence=row.seed_sequence,
                expected_parent_count=row.expected_parent_count,
                network=row.network,
                regime_count=row.regime_count,
                deterministic_count=row.deterministic_count,
                column_order_seed_sequence=row.column_order_seed_sequence,
            ),
            learner=row.learner,
            knowledge=row.knowledge,
        )

    def row(
        self,
        *,
        dataset: Dataset | None,
        status: RunStatus,
        refusal: RefusalReason | None = None,
        learning_seconds: float | None = None,
        graph_scores: GraphScores | None = None,
        identification: IdentificationShares | None = None,
        interventional: InterventionalErrors | None = None,
        self_incompatibility: float | None = None,
        adjustment_distances: AdjustmentDistances | None = None,
    ) -> StructureRun:
        """
        :param dataset: The run's dataset, which the sortabilities are read from;
            ``None`` for a run that did not finish, whose dataset is not drawn again.
        :return: The run's row, with absent measurements where none are given.
        """
        sortable = dataset is not None and not self.specification.mechanism.is_discrete
        return StructureRun(
            learner=self.learner,
            knowledge=self.knowledge,
            mechanism=self.specification.mechanism,
            node_count=self.specification.node_count,
            hidden_count=self.specification.hidden_count,
            expected_parent_count=self.specification.expected_parent_count,
            network=self.specification.network,
            regime_count=self.specification.regime_count,
            deterministic_count=self.specification.deterministic_count,
            column_order_seed_sequence=self.specification.column_order_seed_sequence,
            self_incompatibility=self_incompatibility,
            sample_count=self.specification.sample_count,
            seed_sequence=self.specification.seed_sequence,
            assumptions_hold=self.learner.assumptions_hold(
                specification=self.specification
            ),
            variance_sortability=(dataset.variance_sortability() if sortable else None),
            coefficient_of_determination_sortability=(
                dataset.coefficient_of_determination_sortability() if sortable else None
            ),
            status=status,
            refusal=refusal,
            learning_seconds=learning_seconds,
            graph_scores=graph_scores or GraphScores.absent(),
            identification=identification or IdentificationShares.absent(),
            interventional=interventional or InterventionalErrors.absent(),
            adjustment_distances=adjustment_distances or AdjustmentDistances.absent(),
        )
