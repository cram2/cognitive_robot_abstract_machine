"""
The learner configurations the causal structure learning benchmark compares, each with
the datasets it runs on and those its source paper's assumptions cover.
"""

from __future__ import annotations

from enum import Enum, StrEnum

from krrood.patterns.classproperty import classproperty
from krrood.probabilistic_models.causal_structure.learning import (
    ChangingDistributionStructureLearner,
    DeterminismAwareGreedyEquivalenceSearchStructureLearner,
    DirectLinearNonGaussianStructureLearner,
    ExactScoreSearchStructureLearner,
    ConditionalIndependenceTest,
    GraphScore,
    BestOrderScoreSearchStructureLearner,
    CausalAdditiveModelWithUnobservedVariablesStructureLearner,
    CausalStructureLearner,
    FastCausalInferenceStructureLearner,
    GreedyEquivalenceSearchStructureLearner,
    GreedyRelaxationsOfTheSparsestPermutationStructureLearner,
    PeterClarkStructureLearner,
    RepetitiveCausalDiscoveryStructureLearner,
    SparseMechanismShiftStructureLearner,
)
from krrood.probabilistic_models.causal_structure.graph import CausalGraph

from experiments.causal_structure_learning.datasets import (
    DatasetSpecification,
    Mechanism,
)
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


class SweptSignificanceLevel(float, Enum):
    """
    A significance level the Peter-Clark algorithm is also run at, beside its default.
    """

    STRICT = 0.01
    """
    Rejects independence only on strong evidence.
    """

    LENIENT = 0.1
    """
    Rejects independence on weaker evidence.
    """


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

    PETER_CLARK_G_SQUARED_STRICT = "PC (G², α = 0.01)"
    """
    The Peter-Clark algorithm with the G² test at a significance level of 0.01.
    """

    PETER_CLARK_G_SQUARED_LENIENT = "PC (G², α = 0.1)"
    """
    The Peter-Clark algorithm with the G² test at a significance level of 0.1.
    """

    PETER_CLARK_FISHER_Z = "PC (Fisher-z)"
    """
    The Peter-Clark algorithm with Fisher's z test on numbers.
    """

    PETER_CLARK_FISHER_Z_STRICT = "PC (Fisher-z, α = 0.01)"
    """
    The Peter-Clark algorithm with Fisher's z test at a significance level of 0.01.
    """

    PETER_CLARK_FISHER_Z_LENIENT = "PC (Fisher-z, α = 0.1)"
    """
    The Peter-Clark algorithm with Fisher's z test at a significance level of 0.1.
    """

    PETER_CLARK_KERNEL = "PC (KCI)"
    """
    The Peter-Clark algorithm with the kernel-based test on numbers.
    """

    PETER_CLARK_RANDOMIZED_KERNEL = "PC (RCIT)"
    """
    The Peter-Clark algorithm with the randomized kernel test on numbers.
    """

    GREEDY_EQUIVALENCE_SEARCH_INFORMATION_CRITERION = "GES (BIC)"
    """
    Greedy equivalence search with the Bayesian information criterion on numbers.
    """

    DETERMINISM_AWARE_GREEDY_EQUIVALENCE_SEARCH = "DGES (BIC)"
    """
    Determinism-aware greedy equivalence search :cite:p:`li2024causal` on numbers,
    which allows nodes that are functions of their parents without noise.
    """

    GREEDY_EQUIVALENCE_SEARCH_GENERALIZED_SCORE = "GES (generalized score)"
    """
    Greedy equivalence search with the generalized score :cite:p:`huang2018generalized`
    on numbers, which assumes no form of the relations.
    """

    GREEDY_RELAXATIONS_INFORMATION_CRITERION = "GRaSP (BIC)"
    """
    GRaSP with the Bayesian information criterion on numbers.
    """

    BEST_ORDER_SCORE_SEARCH_INFORMATION_CRITERION = "BOSS (BIC, with BES)"
    """
    BOSS with the Bayesian information criterion on numbers.
    """

    FAST_CAUSAL_INFERENCE_FISHER_Z = "FCI (Fisher-z)"
    """
    Fast causal inference with Fisher's z test on numbers.
    """

    FAST_CAUSAL_INFERENCE_RANDOMIZED_KERNEL = "FCI (RCIT)"
    """
    Fast causal inference with the randomized kernel test on numbers.
    """

    EXACT_SEARCH_INFORMATION_CRITERION = "Exact search (BIC, A*)"
    """
    The exact search :cite:p:`yuan2013learning` for the graph of the best Bayesian
    information criterion on numbers.
    """

    DIRECT_LINEAR_NON_GAUSSIAN = "DirectLiNGAM"
    """
    DirectLiNGAM :cite:p:`shimizu2011directlingam` on numbers, which identifies the
    graph itself under linear relations with non-Gaussian noise.
    """

    REPETITIVE_CAUSAL_DISCOVERY = "RCD"
    """
    Repetitive causal discovery :cite:p:`maeda2020rcd` on numbers, which allows hidden
    common causes under linear relations with non-Gaussian noise.
    """

    REPETITIVE_CAUSAL_DISCOVERY_WITHOUT_NORMALITY_TEST = "RCD, no normality test"
    """
    Repetitive causal discovery taking every variable as non-Gaussian, as its
    assumptions say, rather than testing each for normality first.
    """

    CAUSAL_ADDITIVE_MODEL_WITH_UNOBSERVED_VARIABLES = "CAM-UV"
    """
    Causal additive models with unobserved variables :cite:p:`maeda2021causal` on
    numbers, which allow hidden variables under nonlinear additive relations.
    """

    CHANGING_DISTRIBUTION_G_SQUARED = "CD-NOD phases 1–2 (G²)"
    """
    Phases 1 and 2 of CD-NOD :cite:p:`huang2020causal` with the G² test, the regime as
    its context.
    """

    SPARSE_MECHANISM_SHIFT_G_SQUARED = "Sparse mechanism shift (G²)"
    """
    The equivalence class of the pooled rows narrowed to its member graphs whose
    mechanisms change least often between two regimes :cite:p:`perry2022causal`, with
    the G² test.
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
        :return: Whether the learner's graph allows hidden common causes, as every kind
            of graph but :class:`CausalGraph` does.
        """
        return not issubclass(self.learner().graph_class, CausalGraph)

    @property
    def assumed_mechanisms(self) -> set[Mechanism]:
        """
        :return: The mechanisms the assumptions of the learner's test or score cover:
            linear Gaussian ones for Fisher's z and the information criterion, linear
            non-Gaussian ones for DirectLiNGAM and RCD, nonlinear additive ones for
            CAM-UV, every continuous one for the kernel tests and the generalized score,
            the discrete ones otherwise.
        """
        match self:
            case BenchmarkLearner.CAUSAL_ADDITIVE_MODEL_WITH_UNOBSERVED_VARIABLES:
                return {Mechanism.NONLINEAR_ADDITIVE}
            case (
                BenchmarkLearner.DIRECT_LINEAR_NON_GAUSSIAN
                | BenchmarkLearner.REPETITIVE_CAUSAL_DISCOVERY
                | BenchmarkLearner.REPETITIVE_CAUSAL_DISCOVERY_WITHOUT_NORMALITY_TEST
            ):
                return {Mechanism.LINEAR_NON_GAUSSIAN}
            case (
                BenchmarkLearner.PETER_CLARK_FISHER_Z
                | BenchmarkLearner.PETER_CLARK_FISHER_Z_STRICT
                | BenchmarkLearner.PETER_CLARK_FISHER_Z_LENIENT
                | BenchmarkLearner.FAST_CAUSAL_INFERENCE_FISHER_Z
                | BenchmarkLearner.GREEDY_EQUIVALENCE_SEARCH_INFORMATION_CRITERION
                | BenchmarkLearner.GREEDY_RELAXATIONS_INFORMATION_CRITERION
                | BenchmarkLearner.BEST_ORDER_SCORE_SEARCH_INFORMATION_CRITERION
                | BenchmarkLearner.EXACT_SEARCH_INFORMATION_CRITERION
                | BenchmarkLearner.DETERMINISM_AWARE_GREEDY_EQUIVALENCE_SEARCH
            ):
                return {Mechanism.LINEAR_GAUSSIAN}
            case (
                BenchmarkLearner.PETER_CLARK_KERNEL
                | BenchmarkLearner.PETER_CLARK_RANDOMIZED_KERNEL
                | BenchmarkLearner.FAST_CAUSAL_INFERENCE_RANDOMIZED_KERNEL
                | BenchmarkLearner.GREEDY_EQUIVALENCE_SEARCH_GENERALIZED_SCORE
            ):
                return {
                    mechanism for mechanism in Mechanism if not mechanism.is_discrete
                }
            case _:
                return {mechanism for mechanism in Mechanism if mechanism.is_discrete}

    @property
    def runs_on_numbers(self) -> bool:
        """
        :return: Whether the learner's test or score takes numbers rather than levels.
        """
        return not any(mechanism.is_discrete for mechanism in self.assumed_mechanisms)

    def learner(self) -> CausalStructureLearner:
        """
        :return: The configured learner.
        """
        match self:
            case BenchmarkLearner.PETER_CLARK_G_SQUARED:
                return PeterClarkStructureLearner()
            case BenchmarkLearner.PETER_CLARK_G_SQUARED_STRICT:
                return PeterClarkStructureLearner(
                    significance_level=SweptSignificanceLevel.STRICT
                )
            case BenchmarkLearner.PETER_CLARK_G_SQUARED_LENIENT:
                return PeterClarkStructureLearner(
                    significance_level=SweptSignificanceLevel.LENIENT
                )
            case BenchmarkLearner.PETER_CLARK_FISHER_Z_STRICT:
                return PeterClarkStructureLearner(
                    significance_level=SweptSignificanceLevel.STRICT,
                    independence_test=ConditionalIndependenceTest.FISHER_Z,
                )
            case BenchmarkLearner.PETER_CLARK_FISHER_Z_LENIENT:
                return PeterClarkStructureLearner(
                    significance_level=SweptSignificanceLevel.LENIENT,
                    independence_test=ConditionalIndependenceTest.FISHER_Z,
                )
            case BenchmarkLearner.GREEDY_EQUIVALENCE_SEARCH_BAYESIAN_DIRICHLET:
                return GreedyEquivalenceSearchStructureLearner()
            case BenchmarkLearner.GREEDY_RELAXATIONS_BAYESIAN_DIRICHLET:
                return GreedyRelaxationsOfTheSparsestPermutationStructureLearner()
            case BenchmarkLearner.BEST_ORDER_SCORE_SEARCH_BAYESIAN_DIRICHLET:
                return BestOrderScoreSearchStructureLearner()
            case BenchmarkLearner.EXACT_SEARCH_INFORMATION_CRITERION:
                return ExactScoreSearchStructureLearner()
            case BenchmarkLearner.DIRECT_LINEAR_NON_GAUSSIAN:
                return DirectLinearNonGaussianStructureLearner()
            case BenchmarkLearner.REPETITIVE_CAUSAL_DISCOVERY:
                return RepetitiveCausalDiscoveryStructureLearner()
            case BenchmarkLearner.REPETITIVE_CAUSAL_DISCOVERY_WITHOUT_NORMALITY_TEST:
                return RepetitiveCausalDiscoveryStructureLearner(
                    normality_significance_level=RepetitiveCausalDiscoveryStructureLearner.significance_level_taking_every_variable_as_non_gaussian
                )
            case BenchmarkLearner.CAUSAL_ADDITIVE_MODEL_WITH_UNOBSERVED_VARIABLES:
                return CausalAdditiveModelWithUnobservedVariablesStructureLearner()
            case BenchmarkLearner.CHANGING_DISTRIBUTION_G_SQUARED:
                return ChangingDistributionStructureLearner(
                    context_name=DatasetSpecification.context_name
                )
            case BenchmarkLearner.SPARSE_MECHANISM_SHIFT_G_SQUARED:
                return SparseMechanismShiftStructureLearner(
                    context_name=DatasetSpecification.context_name
                )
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
            case BenchmarkLearner.PETER_CLARK_FISHER_Z:
                return PeterClarkStructureLearner(
                    independence_test=ConditionalIndependenceTest.FISHER_Z
                )
            case BenchmarkLearner.PETER_CLARK_KERNEL:
                return PeterClarkStructureLearner(
                    independence_test=ConditionalIndependenceTest.KERNEL
                )
            case BenchmarkLearner.PETER_CLARK_RANDOMIZED_KERNEL:
                return PeterClarkStructureLearner(
                    independence_test=ConditionalIndependenceTest.RANDOMIZED_KERNEL
                )
            case BenchmarkLearner.FAST_CAUSAL_INFERENCE_FISHER_Z:
                return FastCausalInferenceStructureLearner(
                    independence_test=ConditionalIndependenceTest.FISHER_Z
                )
            case BenchmarkLearner.FAST_CAUSAL_INFERENCE_RANDOMIZED_KERNEL:
                return FastCausalInferenceStructureLearner(
                    independence_test=ConditionalIndependenceTest.RANDOMIZED_KERNEL
                )
            case BenchmarkLearner.GREEDY_EQUIVALENCE_SEARCH_INFORMATION_CRITERION:
                return GreedyEquivalenceSearchStructureLearner(
                    score=GraphScore.BAYESIAN_INFORMATION_CRITERION
                )
            case BenchmarkLearner.DETERMINISM_AWARE_GREEDY_EQUIVALENCE_SEARCH:
                return DeterminismAwareGreedyEquivalenceSearchStructureLearner()
            case BenchmarkLearner.GREEDY_EQUIVALENCE_SEARCH_GENERALIZED_SCORE:
                return GreedyEquivalenceSearchStructureLearner(
                    score=GraphScore.GENERALIZED_CROSS_VALIDATED_LIKELIHOOD
                )
            case BenchmarkLearner.GREEDY_RELAXATIONS_INFORMATION_CRITERION:
                return GreedyRelaxationsOfTheSparsestPermutationStructureLearner(
                    score=GraphScore.BAYESIAN_INFORMATION_CRITERION
                )
            case BenchmarkLearner.BEST_ORDER_SCORE_SEARCH_INFORMATION_CRITERION:
                return BestOrderScoreSearchStructureLearner(
                    score=GraphScore.BAYESIAN_INFORMATION_CRITERION
                )

    @property
    def identifies_the_graph_itself(self) -> bool:
        """
        :return: Whether the learner's assumptions identify the true graph itself, not
            only its class.
        """
        return self is BenchmarkLearner.DIRECT_LINEAR_NON_GAUSSIAN

    @property
    def allows_deterministic_nodes(self) -> bool:
        """
        :return: Whether the learner's assumptions allow nodes that are functions of
            their parents without noise, which break faithfulness.
        """
        return self is BenchmarkLearner.DETERMINISM_AWARE_GREEDY_EQUIVALENCE_SEARCH

    @property
    def takes_context(self) -> bool:
        """
        :return: Whether the learner sees a dataset's regime as its context, where every
            other learner sees the rows pooled over the regimes.
        """
        return self in (
            BenchmarkLearner.CHANGING_DISTRIBUTION_G_SQUARED,
            BenchmarkLearner.SPARSE_MECHANISM_SHIFT_G_SQUARED,
        )

    def supports(self, *, specification: DatasetSpecification) -> bool:
        """
        :return: Whether the learner runs on the dataset: one that takes a context needs
            rows of several regimes; one on levels discretizes any column; one on numbers
            needs continuous columns, at most :attr:`maximum_rows` of them; an external
            one needs its program and discrete columns.
        """
        if self.takes_context:
            return specification.regime_count > 1
        if self.external_program is not None:
            return (
                self.external_program.path is not None
                and specification.mechanism.is_discrete
            )
        if not self.runs_on_numbers:
            return True
        if (
            self.maximum_rows is not None
            and specification.sample_count > self.maximum_rows
        ):
            return False
        return not specification.mechanism.is_discrete

    @property
    def maximum_rows(self) -> int | None:
        """
        :return: The most rows the learner runs on, for one whose cost grows cubically
            with them: :attr:`kernel_test_maximum_rows` for the kernel-based test,
            :attr:`generalized_score_maximum_rows` for the generalized score; ``None``
            for no limit.
        """
        match self:
            case BenchmarkLearner.PETER_CLARK_KERNEL:
                return self.kernel_test_maximum_rows
            case BenchmarkLearner.GREEDY_EQUIVALENCE_SEARCH_GENERALIZED_SCORE:
                return self.generalized_score_maximum_rows
            case _:
                return None

    @classproperty
    def kernel_test_maximum_rows(cls) -> int:
        """
        :return: The most rows the kernel-based test runs on; at 500 rows one test takes
            seconds.
        """
        return 250

    @classproperty
    def generalized_score_maximum_rows(cls) -> int:
        """
        :return: The most rows the generalized score runs on; greedy equivalence
            search over ten variables takes seconds at 250 rows and minutes at 1000.
        """
        return 250

    def assumptions_hold(self, *, specification: DatasetSpecification) -> bool:
        """
        :return: Whether every assumption of the learner's source paper holds for the
            dataset: a mechanism its test or score covers, discretizing continuous
            columns keeping no conditional independence, rows of one regime unless it
            takes the regime as its context, no deterministic node unless it allows them,
            and, unless its graph allows them, no hidden common cause.
        """
        if specification.mechanism not in self.assumed_mechanisms:
            return False
        if specification.regime_count > 1 and not self.takes_context:
            return False
        if (
            specification.deterministic_count > 0
            and not self.allows_deterministic_nodes
        ):
            return False
        return self.allows_hidden_causes or specification.hidden_count == 0

    def conditions(self) -> list[KnowledgeCondition]:
        """
        :return: The knowledge conditions the learner runs in; those that allow hidden
            causes take no tiers.
        """
        if self.allows_hidden_causes:
            return [KnowledgeCondition.NONE]
        return list(KnowledgeCondition)
