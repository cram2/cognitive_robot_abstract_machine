"""
The rows of the causal structure learning benchmark: one per run, holding the dataset,
the learner, the knowledge it was given, how the run ended and what it measured.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from krrood.probabilistic_models.seed_sequence import ComparableSeedSequence

from experiments.causal_structure_learning.datasets import Mechanism
from experiments.causal_structure_learning.learners import (
    BenchmarkLearner,
    KnowledgeCondition,
)
from experiments.causal_structure_learning.networks import BayesianNetworkName
from experiments.causal_structure_learning.metrics import (
    AdjustmentDistances,
    GraphScores,
    IdentificationShares,
    InterventionalErrors,
)
from enum import StrEnum

from krrood.probabilistic_models.causal_structure.exceptions import (
    EquivalenceClassTooLarge,
    InconsistentGraph,
    LearnedGraphViolatesEdgeConstraints,
)

from experiments.experiment_definitions import ExperimentResult, RunStatus

# %% one run


class RefusalReason(StrEnum):
    """
    Why a run's learner or selector refused its input, by the exception that says so.
    """

    EQUIVALENCE_CLASS_TOO_LARGE = EquivalenceClassTooLarge.__name__
    """
    The learned graph stands for more directed graphs than identification enumerates.
    """

    LEARNED_GRAPH_VIOLATES_EDGE_CONSTRAINTS = (
        LearnedGraphViolatesEdgeConstraints.__name__
    )
    """
    The graph the learner's search found breaks the required or forbidden edges.
    """

    INCONSISTENT_GRAPH = InconsistentGraph.__name__
    """
    A graph the learner relies on stands for no directed acyclic graph, as a graph
    learned from finitely many rows may.
    """

    @classmethod
    def found_in(cls, *, output: str) -> RefusalReason | None:
        """
        :param output: The end of a failed run's output.
        :return: The refusal it ended with, ``None`` if it ended otherwise.
        """
        return next((reason for reason in cls if reason.value in output), None)


@dataclass(kw_only=True)
class StructureRun(ExperimentResult):
    """
    One learner, given one kind of knowledge, on one dataset.
    """

    learner: BenchmarkLearner
    """
    The learner configuration.
    """

    knowledge: KnowledgeCondition
    """
    What the learner was told in advance.
    """

    mechanism: Mechanism
    """
    How every child depends on its parents.
    """

    node_count: int | None
    """
    How many nodes the true graph has, hidden ones included.
    """

    hidden_count: int
    """
    How many of them the rows leave out.
    """

    expected_parent_count: float
    """
    How many parents a node of the true graph has on average.
    """

    regime_count: int
    """
    How many regimes the rows were drawn from.
    """

    deterministic_count: int = 0
    """
    How many observed nodes are functions of their parents without noise.
    """

    column_order_seed_sequence: ComparableSeedSequence | None = None
    """
    The seed sequence of the order the learner was handed the columns in; ``None`` for
    the order of their names.
    """

    self_incompatibility: float | None = None
    """
    The mean structural Hamming distance between the graphs the learner learned over
    subsets of half the variables and its graph projected onto them; ``None`` where it
    was not measured.
    """

    network: BayesianNetworkName | None
    """
    The network the dataset was drawn from; ``None`` for a random graph.
    """

    sample_count: int
    """
    How many rows the learner saw.
    """

    seed_sequence: ComparableSeedSequence
    """
    The seed sequence of the dataset.
    """

    assumptions_hold: bool
    """
    Whether every assumption of the learner's source paper holds for the dataset.
    """

    variance_sortability: float | None
    """
    The share of directed paths along which the unscaled variance grows; ``None`` for
    discrete columns or a graph without edges.
    """

    coefficient_of_determination_sortability: float | None
    """
    The share of directed paths along which a node's coefficient of determination from
    all others grows; ``None`` for discrete columns or a graph without edges.
    """

    status: RunStatus
    """
    How the run ended.
    """

    refusal: RefusalReason | None
    """
    Why the learner or the selector refused the dataset, for a refused run.
    """

    learning_seconds: float | None
    """
    How long learning the graph took; ``None`` for a run that did not finish.
    """

    graph_scores: GraphScores
    """
    How the learned graph compares with the true graph.
    """

    identification: IdentificationShares
    """
    How the effects the learned graph identifies hold up in the true graph.
    """

    interventional: InterventionalErrors
    """
    How far the effects estimated with its adjustment sets are from the truth.
    """

    adjustment_distances: AdjustmentDistances = field(
        default_factory=AdjustmentDistances.absent
    )
    """
    How many effects the learned graph infers wrongly by each adjustment strategy.
    """
