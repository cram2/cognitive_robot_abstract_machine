"""
What the benchmark measures of a learned graph: how close it is to the true graph, how
the effects it identifies hold up in the true graph, and how far the effects estimated
with its adjustment sets are from the true interventional distributions.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import numpy.typing as npt
import pandas as pd
from causallearn.graph.AdjacencyConfusion import AdjacencyConfusion
from causallearn.graph.ArrowConfusion import ArrowConfusion
from causallearn.graph.SHD import SHD
from krrood.entity_query_language.factories import probability_of, variable
from krrood.parametrization.model_registries import DictRegistry
from krrood.parametrization.model_query_parameters import ConditionParameters
from krrood.parametrization.probabilistic_backend import ProbabilisticBackend
from krrood.random_events.variable import Variable

from krrood.probabilistic_models.causal_structure.domain_causal_knowledge import (
    DomainCausalKnowledge,
)
from krrood.probabilistic_models.causal_structure.graph import (
    CausalGraph,
    EdgeMarkedGraph,
    GraphNode,
)
from krrood.probabilistic_models.causal_structure.identification import (
    AdjustmentSet,
    IdentifiedEffect,
    Identification,
    PartiallyIdentifiedEffect,
)
from krrood.probabilistic_models.learning.learning_method import StratifiedLearning
from krrood.probabilistic_models.learning.structure.jpt.jpt import (
    JointProbabilityTree,
)
from krrood.probabilistic_models.learning.structure.jpt.variables import (
    infer_variables_from_dataframe,
)
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    ProbabilisticCircuit,
)
from krrood.probabilistic_models.probabilistic_circuit.causal.causal_circuit import (
    CausalCircuit,
    MarginalDeterminismTreeNode,
)

from experiments.causal_structure_learning.adjustment_distance import (
    AdjustmentIdentificationDistance,
    IdentificationStrategy,
)
from experiments.causal_structure_learning.learners import BenchmarkLearner
from experiments.causal_structure_learning.structural_causal_models import (
    StructuralCausalModel,
)
from experiments.causal_structure_learning.truth import GraphTruth
from experiments.experiment_definitions import ExperimentResult

# %% the graph against the true graph


@dataclass(kw_only=True)
class GraphScores(ExperimentResult):
    """
    How a learned graph's adjacencies, arrowheads and marks compare with the truth.
    """

    adjacency_precision: float | None
    """
    The share of learned adjacencies that the true maximal ancestral graph has; ``None``
    without learned adjacencies.
    """

    adjacency_recall: float | None
    """
    The share of the true adjacencies that were learned; ``None`` without true ones.
    """

    arrowhead_precision: float | None
    """
    The share of learned arrowheads that the true maximal ancestral graph has.
    """

    arrowhead_recall: float | None
    """
    The share of the true arrowheads that were learned.
    """

    structural_hamming_distance: int | None
    """
    How many pairs of nodes show other marks than in the true graph of the learned
    graph's class, or in the true graph itself where the learner identifies it
    :cite:p:`tsamardinos2006max`, a reversed edge counting once; ``None`` where that
    class has no true graph.
    """

    @classmethod
    def between(
        cls,
        *,
        learned: EdgeMarkedGraph,
        learner: BenchmarkLearner,
        truth: GraphTruth,
        knowledge: DomainCausalKnowledge,
    ) -> GraphScores:
        """
        :param learned: The learned graph over the observed nodes.
        :param learner: What learned it.
        :param truth: The truth of the dataset it was learned from.
        :param knowledge: What its learner was told in advance.
        :return: Its scores over the truth's scored nodes.
        """
        scored_names = [node.name for node in truth.scored_nodes]
        learned_graph = learned.induced_subgraph(
            names=scored_names
        ).to_causal_learn_graph()
        maximal = truth.maximal_ancestral_graph.induced_subgraph(
            names=scored_names
        ).to_causal_learn_graph()
        adjacencies = AdjacencyConfusion(maximal, learned_graph)
        arrowheads = ArrowConfusion(maximal, learned_graph)
        target = (
            truth.observed_graph
            if learner.identifies_the_graph_itself
            else truth.graph_in_class_of(learned=learned, knowledge=knowledge)
        )
        return cls(
            adjacency_precision=cls.share(
                hits=adjacencies.get_adj_tp(),
                misses=adjacencies.get_adj_fp(),
            ),
            adjacency_recall=cls.share(
                hits=adjacencies.get_adj_tp(),
                misses=adjacencies.get_adj_fn(),
            ),
            arrowhead_precision=cls.share(
                hits=arrowheads.get_arrows_tp(), misses=arrowheads.get_arrows_fp()
            ),
            arrowhead_recall=cls.share(
                hits=arrowheads.get_arrows_tp(), misses=arrowheads.get_arrows_fn()
            ),
            structural_hamming_distance=(
                None
                if target is None
                else SHD(
                    target.induced_subgraph(names=scored_names).to_causal_learn_graph(),
                    learned_graph,
                ).get_shd()
            ),
        )

    @classmethod
    def absent(cls) -> GraphScores:
        """
        :return: The scores of a run that learned no graph.
        """
        return cls(
            adjacency_precision=None,
            adjacency_recall=None,
            arrowhead_precision=None,
            arrowhead_recall=None,
            structural_hamming_distance=None,
        )

    @staticmethod
    def share(*, hits: float, misses: float) -> float | None:
        """
        :return: The share of hits among hits and misses; ``None`` without either.
        """
        if hits + misses == 0:
            return None
        return float(hits / (hits + misses))


# %% adjustment identification distances


@dataclass(kw_only=True)
class AdjustmentDistances(ExperimentResult):
    """
    The adjustment identification distances of a learned graph from the true graph
    :cite:p:`henckel2024adjustment`, one per strategy: the share of ordered pairs of
    nodes whose effect the learned graph infers wrongly.
    """

    parent_adjustment_distance: float | None
    """
    The share where the learned graph adjusts for the cause's parents; ``None`` for a
    graph of another kind than a causal graph, or a truth with hidden nodes or a
    context.
    """

    ancestor_adjustment_distance: float | None
    """
    The share where the learned graph adjusts for the cause's ancestors.
    """

    optimal_adjustment_distance: float | None
    """
    The share where the learned graph adjusts for the optimal set.
    """

    @classmethod
    def between(
        cls, *, learned: EdgeMarkedGraph, truth: GraphTruth
    ) -> AdjustmentDistances:
        """
        :param learned: The learned graph.
        :param truth: The truth of the dataset it was learned from.
        :return: The distances, absent for a graph of another kind than a causal graph,
            or a truth with hidden nodes or a context.
        """
        if (
            not isinstance(learned, CausalGraph)
            or truth.observed_graph is None
            or truth.context_name is not None
        ):
            return cls.absent()
        distance = AdjustmentIdentificationDistance(truth=truth)
        return cls(
            parent_adjustment_distance=distance.distance(
                learned=learned, strategy=IdentificationStrategy.PARENT
            ),
            ancestor_adjustment_distance=distance.distance(
                learned=learned, strategy=IdentificationStrategy.ANCESTOR
            ),
            optimal_adjustment_distance=distance.distance(
                learned=learned, strategy=IdentificationStrategy.OPTIMAL
            ),
        )

    @classmethod
    def absent(cls) -> AdjustmentDistances:
        """
        :return: The distances of a run that measured none.
        """
        return cls(
            parent_adjustment_distance=None,
            ancestor_adjustment_distance=None,
            optimal_adjustment_distance=None,
        )


# %% identified effects against the true graph


class IdentificationOutcome(StrEnum):
    """
    How the answer a learned graph gives for an effect holds up in the true graph.
    """

    IDENTIFIED_VALID = "identified, valid"
    """
    One adjustment set, valid in the true graph.
    """

    IDENTIFIED_INVALID = "identified, invalid"
    """
    One adjustment set, invalid in the true graph: a confidently wrong answer.
    """

    PARTIAL_COVERS_VALID = "partial, covers a valid set"
    """
    Several candidate sets, at least one valid in the true graph.
    """

    PARTIAL_ALL_INVALID = "partial, all invalid"
    """
    Several candidate sets, none valid in the true graph.
    """

    REFUSED_WHERE_VALID_SET_EXISTS = "refused, a valid set exists"
    """
    No answer, though the true graph has a valid set of observed nodes small enough for
    the selector.
    """

    REFUSED_CORRECTLY = "refused correctly"
    """
    No answer, and the true graph has no valid set of observed nodes the selector could
    have chosen.
    """

    @classmethod
    def classify(
        cls,
        *,
        identification: Identification,
        truth: GraphTruth,
        cause: GraphNode,
        effect: GraphNode,
        maximum_adjustment_size: int,
    ) -> IdentificationOutcome:
        """
        :param identification: What a learned graph says about the effect.
        :param truth: The truth of the dataset the graph was learned from.
        :param cause: The cause.
        :param effect: The effect.
        :param maximum_adjustment_size: The largest set the selector considers.
        :return: How the answer holds up in the true graph.
        """
        valid = [
            truth.is_valid_adjustment(cause=cause, effect=effect, adjustment=adjustment)
            for adjustment in identification.candidate_adjustments
        ]
        if isinstance(identification, IdentifiedEffect):
            return cls.IDENTIFIED_VALID if all(valid) else cls.IDENTIFIED_INVALID
        if isinstance(identification, PartiallyIdentifiedEffect):
            return cls.PARTIAL_COVERS_VALID if any(valid) else cls.PARTIAL_ALL_INVALID
        if (
            truth.smallest_valid_adjustment(
                cause=cause,
                effect=effect,
                maximum_adjustment_size=maximum_adjustment_size,
            )
            is None
        ):
            return cls.REFUSED_CORRECTLY
        return cls.REFUSED_WHERE_VALID_SET_EXISTS


@dataclass(kw_only=True)
class IdentificationShares(ExperimentResult):
    """
    The share of each identification outcome over every ordered pair of observed nodes
    of which the first is an ancestor of the second in the true graph.

    In the manner of the adjustment identification distance
    :cite:p:`henckel2024adjustment`, but for cram's selector, and checked in the true
    graph with its hidden nodes.
    """

    pair_count: int | None
    """
    How many pairs were asked about; ``None`` for a run that learned no graph.
    """

    identified_valid: float | None
    """
    The share of :attr:`IdentificationOutcome.IDENTIFIED_VALID`; ``None`` without pairs.
    """

    identified_invalid: float | None
    """
    The share of :attr:`IdentificationOutcome.IDENTIFIED_INVALID`.
    """

    partial_covers_valid: float | None
    """
    The share of :attr:`IdentificationOutcome.PARTIAL_COVERS_VALID`.
    """

    partial_all_invalid: float | None
    """
    The share of :attr:`IdentificationOutcome.PARTIAL_ALL_INVALID`.
    """

    refused_where_valid_set_exists: float | None
    """
    The share of :attr:`IdentificationOutcome.REFUSED_WHERE_VALID_SET_EXISTS`.
    """

    refused_correctly: float | None
    """
    The share of :attr:`IdentificationOutcome.REFUSED_CORRECTLY`.
    """

    @classmethod
    def absent(cls) -> IdentificationShares:
        """
        :return: The shares of a run that learned no graph.
        """
        return cls(
            pair_count=None,
            **{outcome.name.lower(): None for outcome in IdentificationOutcome},
        )

    @classmethod
    def from_outcomes(
        cls, *, outcomes: list[IdentificationOutcome]
    ) -> IdentificationShares:
        """
        :param outcomes: The outcome of every pair.
        :return: The share of each outcome.
        """
        counts = Counter(outcomes)
        return cls(
            pair_count=len(outcomes),
            **{
                outcome.name.lower(): (
                    counts[outcome] / len(outcomes) if outcomes else None
                )
                for outcome in IdentificationOutcome
            },
        )


# %% estimated effects against the true effects


@dataclass(kw_only=True)
class EffectQuestion:
    """
    One effect the interventional error is measured on, with the adjustment sets it is
    estimated with.
    """

    cause: GraphNode
    """
    The cause.
    """

    effect: GraphNode
    """
    The effect.
    """

    oracle_adjustment: AdjustmentSet
    """
    The smallest set of observed nodes that is valid in the true graph.
    """

    learned_adjustment: AdjustmentSet | None
    """
    The set the learned graph identifies the effect with; ``None`` if it does not.
    """


@dataclass(kw_only=True)
class InterventionalErrors(ExperimentResult):
    """
    The mean absolute error of P(effect | do(cause)) against the truth, estimated from
    one circuit per question with the learned set, the oracle set and no set, so only
    the adjustment set differs :cite:p:`pearl2009causality`.
    """

    question_count: int | None
    """
    How many effects were estimated; ``None`` where none were.
    """

    learned_question_count: int | None
    """
    How many of them the learned graph identified.
    """

    learned_error: float | None
    """
    The mean error with the learned set, over the effects it identified.
    """

    oracle_error: float | None
    """
    The mean error with the oracle set, over every effect.
    """

    unadjusted_error: float | None
    """
    The mean error without adjustment, over every effect.
    """

    truth_standard_error: float | None
    """
    The largest Monte Carlo standard error of a true probability; zero where every truth
    is exact.
    """

    @classmethod
    def absent(cls) -> InterventionalErrors:
        """
        :return: The errors of a run that estimated no effect.
        """
        return cls(
            question_count=None,
            learned_question_count=None,
            learned_error=None,
            oracle_error=None,
            unadjusted_error=None,
            truth_standard_error=None,
        )


@dataclass(kw_only=True)
class InterventionalOutcome:
    """
    The level a question's cause is set to, and the level its effect then takes.
    """

    cause: int
    """
    The level the cause is set to.
    """

    effect: int
    """
    The level the effect takes.
    """


@dataclass(kw_only=True)
class InterventionalEstimator:
    """
    Estimates interventional distributions of discrete columns from a joint probability
    tree stratified on the cause and every adjustment variable.
    """

    minimum_samples_per_leaf: int = 20
    """
    The fewest rows a leaf of the tree is fitted on.
    """

    truth_seed: int = 0
    """
    The seed of a true distribution that is sampled rather than computed exactly.
    """

    def distributions(
        self,
        *,
        rows: pd.DataFrame,
        cause: str,
        effect: str,
        adjustments: list[list[str]],
        cause_level_count: int,
        effect_level_count: int,
    ) -> list[npt.NDArray]:
        """
        :param rows: The training rows.
        :param cause: The cause's column.
        :param effect: The effect's column.
        :param adjustments: The adjustment sets, each as its columns.
        :param cause_level_count: How many levels the cause takes.
        :param effect_level_count: How many levels the effect takes.
        :return: Per adjustment set, the table P(effect = y | do(cause = x)) indexed by
            ``[x, y]``, from one circuit fitted once for all sets; a row of zeros for a
            level of the cause no row has.
        """
        adjusted = sorted({name for adjustment in adjustments for name in adjustment})
        columns = [cause, *adjusted, effect]
        annotated_variables = infer_variables_from_dataframe(rows[columns])
        variable_of = {
            annotated.variable.name: annotated.variable
            for annotated in annotated_variables
        }
        causes = [variable_of[name] for name in [cause, *adjusted]]
        circuit = StratifiedLearning(
            variables=[cause, *adjusted],
            method=JointProbabilityTree(
                minimum_samples_per_leaf=self.minimum_samples_per_leaf
            ),
        ).fit(data=rows[columns], variables=annotated_variables)
        causal_circuit = CausalCircuit.from_probabilistic_circuit(
            circuit=circuit,
            marginal_determinism_tree=MarginalDeterminismTreeNode.from_variable_order(
                causal_variables=causes
            ),
            causal_variables=causes,
            effect_variables=[variable_of[effect]],
        )
        return [
            self.table_of(
                interventional=causal_circuit.backdoor_adjustment(
                    cause_variable=variable_of[cause],
                    effect_variable=variable_of[effect],
                    adjustment_variables=[variable_of[name] for name in adjustment],
                ),
                cause=variable_of[cause],
                effect=variable_of[effect],
                cause_level_count=cause_level_count,
                effect_level_count=effect_level_count,
            )
            for adjustment in adjustments
        ]

    @staticmethod
    def table_of(
        *,
        interventional: ProbabilisticCircuit,
        cause: Variable,
        effect: Variable,
        cause_level_count: int,
        effect_level_count: int,
    ) -> npt.NDArray:
        """
        :param interventional: A circuit over the joint P(effect, do(cause)).
        :return: Its table P(effect = y | do(cause = x)), indexed by ``[x, y]``.
        """
        outcome = variable(InterventionalOutcome)
        [outcome_cause] = ConditionParameters(
            condition=outcome.cause == 0
        ).variables.values()
        [outcome_effect] = ConditionParameters(
            condition=outcome.effect == 0
        ).variables.values()
        circuit = interventional.marginal(variables=[cause, effect])
        circuit.update_variables(
            new_variables={cause: outcome_cause, effect: outcome_effect}
        )
        backend = ProbabilisticBackend(
            model_registry=DictRegistry(models={InterventionalOutcome: circuit})
        )
        table = np.zeros((cause_level_count, effect_level_count))
        for level in range(cause_level_count):
            if probability_of(outcome.cause == level).first(backend=backend) == 0:
                continue
            for effect_level in range(effect_level_count):
                table[level, effect_level] = probability_of(
                    outcome.effect == effect_level, evidence=outcome.cause == level
                ).first(backend=backend)
        return table

    def errors(
        self,
        *,
        rows: pd.DataFrame,
        model: StructuralCausalModel,
        questions: list[EffectQuestion],
    ) -> InterventionalErrors:
        """
        :param rows: The training rows.
        :param model: The model they were drawn from, which gives the true effects.
        :param questions: The effects to estimate.
        :return: The mean absolute errors over the cause levels the rows hold.
        """
        learned, oracle, unadjusted, standard_errors = [], [], [], []
        for question in questions:
            cause, effect = question.cause.name, question.effect.name
            cause_level_count = model.mechanisms[cause].level_count
            effect_level_count = model.mechanisms[effect].level_count
            truth = model.interventional_truth(
                cause=cause,
                effect=effect,
                generator=np.random.default_rng(self.truth_seed),
            )
            standard_errors.append(truth.standard_error)
            adjustments = [question.oracle_adjustment.names, []]
            if question.learned_adjustment is not None:
                adjustments.append(question.learned_adjustment.names)
            tables = self.distributions(
                rows=rows,
                cause=cause,
                effect=effect,
                adjustments=adjustments,
                cause_level_count=cause_level_count,
                effect_level_count=effect_level_count,
            )
            seen = np.isin(np.arange(cause_level_count), rows[cause].unique())
            errors = [
                float(np.abs(table - truth.table)[seen].mean()) for table in tables
            ]
            oracle.append(errors[0])
            unadjusted.append(errors[1])
            if question.learned_adjustment is not None:
                learned.append(errors[2])
        return InterventionalErrors(
            question_count=len(questions),
            learned_question_count=len(learned),
            learned_error=float(np.mean(learned)) if learned else None,
            oracle_error=float(np.mean(oracle)) if oracle else None,
            unadjusted_error=float(np.mean(unadjusted)) if unadjusted else None,
            truth_standard_error=max(standard_errors) if standard_errors else None,
        )


# %% choosing the questions


@dataclass(kw_only=True)
class QuestionChoice:
    """
    Chooses the effects the interventional error is measured on.
    """

    maximum_question_count: int = 3
    """
    How many effects are estimated per dataset at most.
    """

    maximum_adjustment_size: int = 3
    """
    The largest adjustment set the selector and the oracle consider.
    """

    def questions(
        self,
        *,
        truth: GraphTruth,
        identifications: dict[tuple[GraphNode, GraphNode], Identification],
    ) -> list[EffectQuestion]:
        """
        :param truth: The truth of the dataset.
        :param identifications: What the learned graph says about each ancestral pair.
        :return: Up to :attr:`maximum_question_count` pairs with a valid set of observed
            nodes in the true graph, those that need a non-empty set first, in the order
            of their names.
        """
        questions = []
        for (cause, effect), identification in identifications.items():
            oracle = truth.smallest_valid_adjustment(
                cause=cause,
                effect=effect,
                maximum_adjustment_size=self.maximum_adjustment_size,
            )
            if oracle is None:
                continue
            questions.append(
                EffectQuestion(
                    cause=cause,
                    effect=effect,
                    oracle_adjustment=oracle,
                    learned_adjustment=(
                        identification.adjustment
                        if isinstance(identification, IdentifiedEffect)
                        else None
                    ),
                )
            )
        questions.sort(
            key=lambda question: (
                not question.oracle_adjustment.nodes,
                question.cause.name,
                question.effect.name,
            )
        )
        return questions[: self.maximum_question_count]
