"""
The learner configurations the causal structure learning benchmark compares, each with
the datasets it runs on and those its source paper's assumptions cover.
"""

from __future__ import annotations

from enum import StrEnum

from krrood.probabilistic_models.causal_structure.learning import (
    BestOrderScoreSearchStructureLearner,
    CausalStructureLearner,
    FastCausalInferenceStructureLearner,
    GreedyEquivalenceSearchStructureLearner,
    GreedyRelaxationsOfTheSparsestPermutationStructureLearner,
    PeterClarkStructureLearner,
)

from experiments.causal_structure_learning.datasets import DatasetSpecification
from experiments.causal_structure_learning.external_learners import (
    ExternalProgram,
    PcalgMethod,
    PcalgStructureLearner,
    TetradAlgorithm,
    TetradStructureLearner,
)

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

    GREEDY_RELAXATIONS_BAYESIAN_DIRICHLET = "GRaSP (BDeu)"
    """
    Greedy relaxations of the sparsest permutation :cite:p:`lam2022greedy` with the BDeu
    score on discretized columns.
    """

    BEST_ORDER_SCORE_SEARCH_BAYESIAN_DIRICHLET = "BOSS (BDeu, with BES)"
    """
    Best order score search :cite:p:`andrews2023fast` with the BDeu score on discretized
    columns, followed by the backward phase of greedy equivalence search.
    """

    FAST_CAUSAL_INFERENCE_G_SQUARED = "FCI (G²)"
    """
    Fast causal inference :cite:p:`spirtes2000causation` with the G² test on
    discretized columns, which allows hidden common causes.
    """

    TETRAD_FAST_CAUSAL_INFERENCE = "Tetrad FCI"
    """
    Tetrad's fast causal inference with the G² test and the complete orientation rules.
    """

    TETRAD_REALLY_FAST_CAUSAL_INFERENCE = "Tetrad RFCI"
    """
    Tetrad's really fast causal inference with the G² test.
    """

    TETRAD_GREEDY_FAST_CAUSAL_INFERENCE = "Tetrad GFCI"
    """
    Tetrad's greedy fast causal inference with the G² test and the BDeu score.
    """

    TETRAD_GREEDY_RELAXATIONS_FAST_CAUSAL_INFERENCE = "Tetrad GRaSP-FCI"
    """
    Tetrad's GRaSP-FCI with the G² test and the BDeu score.
    """

    PCALG_FAST_CAUSAL_INFERENCE = "pcalg FCI"
    """
    pcalg's fast causal inference with the G² test.
    """

    PCALG_REALLY_FAST_CAUSAL_INFERENCE = "pcalg RFCI"
    """
    pcalg's really fast causal inference with the G² test.
    """

    @property
    def external_program(self) -> ExternalProgram | None:
        """
        :return: The external program the learner runs, ``None`` for cram's own.
        """
        match self:
            case (
                BenchmarkLearner.TETRAD_FAST_CAUSAL_INFERENCE
                | BenchmarkLearner.TETRAD_REALLY_FAST_CAUSAL_INFERENCE
                | BenchmarkLearner.TETRAD_GREEDY_FAST_CAUSAL_INFERENCE
                | BenchmarkLearner.TETRAD_GREEDY_RELAXATIONS_FAST_CAUSAL_INFERENCE
            ):
                return ExternalProgram.CAUSAL_COMMAND_JAR
            case (
                BenchmarkLearner.PCALG_FAST_CAUSAL_INFERENCE
                | BenchmarkLearner.PCALG_REALLY_FAST_CAUSAL_INFERENCE
            ):
                return ExternalProgram.R_SCRIPT
            case _:
                return None

    @property
    def allows_hidden_causes(self) -> bool:
        """
        :return: Whether the learner's graph allows hidden common causes.
        """
        return self not in (
            BenchmarkLearner.PETER_CLARK_G_SQUARED,
            BenchmarkLearner.GREEDY_EQUIVALENCE_SEARCH_BAYESIAN_DIRICHLET,
            BenchmarkLearner.GREEDY_RELAXATIONS_BAYESIAN_DIRICHLET,
            BenchmarkLearner.BEST_ORDER_SCORE_SEARCH_BAYESIAN_DIRICHLET,
        )

    def learner(self) -> CausalStructureLearner:
        """
        :return: The configured learner.
        """
        match self:
            case BenchmarkLearner.PETER_CLARK_G_SQUARED:
                return PeterClarkStructureLearner()
            case BenchmarkLearner.GREEDY_EQUIVALENCE_SEARCH_BAYESIAN_DIRICHLET:
                return GreedyEquivalenceSearchStructureLearner()
            case BenchmarkLearner.GREEDY_RELAXATIONS_BAYESIAN_DIRICHLET:
                return GreedyRelaxationsOfTheSparsestPermutationStructureLearner()
            case BenchmarkLearner.BEST_ORDER_SCORE_SEARCH_BAYESIAN_DIRICHLET:
                return BestOrderScoreSearchStructureLearner()
            case BenchmarkLearner.FAST_CAUSAL_INFERENCE_G_SQUARED:
                return FastCausalInferenceStructureLearner()
            case BenchmarkLearner.TETRAD_FAST_CAUSAL_INFERENCE:
                return TetradStructureLearner(
                    algorithm=TetradAlgorithm.FAST_CAUSAL_INFERENCE
                )
            case BenchmarkLearner.TETRAD_REALLY_FAST_CAUSAL_INFERENCE:
                return TetradStructureLearner(
                    algorithm=TetradAlgorithm.REALLY_FAST_CAUSAL_INFERENCE
                )
            case BenchmarkLearner.TETRAD_GREEDY_FAST_CAUSAL_INFERENCE:
                return TetradStructureLearner(
                    algorithm=TetradAlgorithm.GREEDY_FAST_CAUSAL_INFERENCE
                )
            case BenchmarkLearner.TETRAD_GREEDY_RELAXATIONS_FAST_CAUSAL_INFERENCE:
                return TetradStructureLearner(
                    algorithm=TetradAlgorithm.GREEDY_RELAXATIONS_FAST_CAUSAL_INFERENCE
                )
            case BenchmarkLearner.PCALG_FAST_CAUSAL_INFERENCE:
                return PcalgStructureLearner(method=PcalgMethod.FAST_CAUSAL_INFERENCE)
            case BenchmarkLearner.PCALG_REALLY_FAST_CAUSAL_INFERENCE:
                return PcalgStructureLearner(
                    method=PcalgMethod.REALLY_FAST_CAUSAL_INFERENCE
                )

    def supports(self, *, specification: DatasetSpecification) -> bool:
        """
        :return: Whether the learner runs on the dataset: cram's own discretize any
            column; an external one needs its program and discrete columns.
        """
        if self.external_program is None:
            return True
        return (
            self.external_program.path is not None
            and specification.mechanism.is_discrete
        )

    def assumptions_hold(self, *, specification: DatasetSpecification) -> bool:
        """
        :return: Whether every assumption of the learner's source paper holds for the
            dataset: discrete columns, since discretizing continuous ones does not keep
            conditional independence, and, unless its graph allows them, no hidden
            common cause.
        """
        if self.allows_hidden_causes:
            return specification.mechanism.is_discrete
        return specification.mechanism.is_discrete and specification.hidden_count == 0

    def conditions(self) -> list[KnowledgeCondition]:
        """
        :return: The knowledge conditions the learner runs in; those that allow hidden
            causes take no tiers.
        """
        if self.allows_hidden_causes:
            return [KnowledgeCondition.NONE]
        return list(KnowledgeCondition)
