"""
The learner configurations the causal structure learning benchmark compares, each with
the datasets it runs on and those its source paper's assumptions cover.
"""

from __future__ import annotations

from enum import StrEnum

from krrood.probabilistic_models.causal_structure.learning import (
    CausalStructureLearner,
    GreedyEquivalenceSearchStructureLearner,
    PeterClarkStructureLearner,
)

from experiments.causal_structure_learning.datasets import DatasetSpecification

# %% knowledge given in advance


class KnowledgeCondition(StrEnum):
    """
    What a learner is told about the structure in advance.
    """

    NONE = "none"
    """
    Nothing, the condition comparable with the literature.
    """

    TRUE_ORDER_TIERS = "tiers of the true order"
    """
    Tiers cut along a topological order of the true graph.
    """


# %% the learners


class BenchmarkLearner(StrEnum):
    """
    A learner in one configuration, named by its algorithm and its test or score.
    """

    PETER_CLARK_G_SQUARED = "PC (G²)"
    """
    The order-independent Peter-Clark algorithm :cite:p:`spirtes2000causation` with the
    G² test on discretized columns.
    """

    GREEDY_EQUIVALENCE_SEARCH_BAYESIAN_DIRICHLET = "GES (BDeu)"
    """
    Greedy equivalence search :cite:p:`chickering2002optimal` with the BDeu score on
    discretized columns.
    """

    def learner(self) -> CausalStructureLearner:
        """
        :return: The configured learner.
        """
        match self:
            case BenchmarkLearner.PETER_CLARK_G_SQUARED:
                return PeterClarkStructureLearner()
            case BenchmarkLearner.GREEDY_EQUIVALENCE_SEARCH_BAYESIAN_DIRICHLET:
                return GreedyEquivalenceSearchStructureLearner()

    def supports(self, *, specification: DatasetSpecification) -> bool:
        """
        :return: Whether the learner runs on the dataset; both discretize any column.
        """
        return True

    def assumptions_hold(self, *, specification: DatasetSpecification) -> bool:
        """
        :return: Whether every assumption of the learner's source paper holds for the
            dataset: discrete columns, since discretizing continuous ones does not keep
            conditional independence, and no hidden common cause.
        """
        return specification.mechanism.is_discrete and specification.hidden_count == 0

    def conditions(self) -> list[KnowledgeCondition]:
        """
        :return: The knowledge conditions the learner runs in.
        """
        return list(KnowledgeCondition)
