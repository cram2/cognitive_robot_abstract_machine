"""
Learning a causal graph from the rows a model is fitted on with causal-learn
:cite:p:`zheng2024causal`, by a constraint-based, score-based, exact, context-aware or
linear non-Gaussian search, with or without hidden common causes, from a flat table or
from the tables a relational circuit is fitted on.
"""

from __future__ import annotations

import contextlib
import io
import itertools
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from functools import cached_property
from enum import IntEnum, StrEnum

import numpy as np
import numpy.typing as npt
import pandas as pd
from causallearn.graph.Dag import Dag
from causallearn.graph.GeneralGraph import GeneralGraph
from causallearn.graph.GraphClass import CausalGraph as CausalLearnGraph
from causallearn.graph.GraphNode import GraphNode as CausalLearnNode
from causallearn.search.ConstraintBased.CDNOD import (
    cdnod as changing_distribution_discovery,
)
from causallearn.search.ConstraintBased.FCI import fci as fast_causal_inference
from causallearn.search.FCMBased.lingam import RCD, DirectLiNGAM
from causallearn.search.FCMBased.lingam.hsic import hsic_test_gamma
from causallearn.search.ConstraintBased.PC import pc as peter_clark
from causallearn.search.PermutationBased.BOSS import boss as best_order_score_search
from causallearn.search.PermutationBased.GRaSP import (
    grasp as greedy_relaxations_of_the_sparsest_permutation,
)
from causallearn.search.ScoreBased.DGES import (
    dges as determinism_aware_greedy_equivalence_search,
    local_score_BIC_from_cov_deterministic,
)
from causallearn.search.ScoreBased.ExactSearch import bic_exact_search
from causallearn.score.LocalScoreFunction import (
    local_score_BDeu,
    local_score_BIC_from_cov,
)
from causallearn.score.LocalScoreFunctionClass import LocalScoreClass
from causallearn.utils.cit import CIT
from causallearn.utils.DAG2CPDAG import dag2cpdag
from causallearn.utils.GESUtils import (
    Combinatorial,
    check_clique_fast,
    delete,
    delete_changed_score_fast,
    insert,
    insert_changed_score_fast,
    insert_vc2_fast,
    precompute_graph_info,
)
from causallearn.utils.PDAG2DAG import pdag2dag
from causallearn.utils.PCUtils.BackgroundKnowledge import (
    BackgroundKnowledge as CausalLearnKnowledge,
)
from causallearn.utils.PCUtils.BackgroundKnowledgeOrientUtils import (
    orient_by_background_knowledge,
)
from causallearn.utils.PCUtils.Meek import meek
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer
from typing_extensions import Any, Callable, Collection, Generic

from krrood.entity_query_language.core.mapped_variable import Index
from krrood.parametrization.causal_relation import (
    AttributeEndpoint,
    CausalEndpoint,
    CausalRelation,
    CausalRelationsOfClass,
    PartClassCountEndpoint,
    StatisticEndpoint,
    SuccessionCountEndpoint,
)
from krrood.class_diagrams.class_diagram import ClassDiagram
from krrood.class_diagrams.wrapped_field import WrappedField
from krrood.patterns.classproperty import classproperty
from krrood.patterns.mixin import Mixin
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric
from krrood.parametrization.feature_extraction.collection_association import (
    CollectionAssociation,
)
from krrood.parametrization.feature_extraction.feature_extractor import (
    FeatureExtractor,
)

from krrood.probabilistic_models.causal_structure.ancestral_graph import AncestralGraph
from krrood.probabilistic_models.causal_structure.domain_causal_knowledge import (
    DomainCausalKnowledge,
    KnownEdge,
)
from krrood.probabilistic_models.causal_structure.discretization import Discretizer
from krrood.probabilistic_models.causal_structure.exceptions import (
    EdgeConstraintViolation,
    EdgeConstraintViolationKind,
    FewValuedColumns,
    LearnedGraphViolatesEdgeConstraints,
    NonNumericColumns,
    QuerySpansSeveralParts,
    RequiredEdgesFormACycle,
    TooFewVariablesToScore,
    TooManyVariablesToSearchExactly,
    UnknownGraphNode,
    UnsupportedEdgeConstraints,
    UnsupportedKnowledgeUnderLatentConfounding,
    UnsupportedRequiredOrForbiddenEdges,
    UnsupportedScore,
)
from krrood.probabilistic_models.causal_structure.generalized_score import (
    GeneralizedScore,
)
from krrood.probabilistic_models.causal_structure.graph import (
    CausalGraph,
    EdgeMark,
    EdgeMarkedGraph,
    GraphEdge,
    GraphNode,
    MarkedGraphType,
    MemberGraph,
    NodeLevel,
)
from krrood.probabilistic_models.causal_structure.identification import (
    AdjustmentSelector,
)
from krrood.probabilistic_models.causal_structure.mixed_graph import (
    AcyclicDirectedMixedGraph,
)
from krrood.probabilistic_models.causal_structure.relational_checks import (
    ExampleToPartCheck,
    PartAttributeAdjacency,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.relational_probabilistic_circuit import (
    PartTrainingTable,
    RelationalProbabilisticCircuit,
    RelationalTrainingTables,
)

# %% learning from one table


class ConditionalIndependenceTest(StrEnum):
    """
    The conditional independence tests the constraint-based learners can run, by the
    name causal-learn gives them.
    """

    G_SQUARED = "gsq"
    """
    The likelihood-ratio G² test on discretized columns.
    """

    CHI_SQUARED = "chisq"
    """
    Pearson's χ² test on discretized columns.
    """

    FISHER_Z = "fisherz"
    """
    Fisher's z test of the partial correlation, as the Peter-Clark algorithm uses it
    :cite:p:`kalisch2007estimating`; it assumes linear Gaussian columns.
    """

    KERNEL = "kci"
    """
    The kernel-based conditional independence test :cite:p:`zhang2011kernel`, which
    assumes no form of the dependence; its cost grows cubically with the rows.
    """

    RANDOMIZED_KERNEL = "rcit"
    """
    The randomized conditional independence test :cite:p:`strobl2019approximate`, which
    approximates :attr:`KERNEL` with random Fourier features at a cost linear in the
    rows.
    """

    @property
    def needs_levels(self) -> bool:
        """
        :return: Whether the test runs on discretized columns rather than numbers.
        """
        return self in (
            ConditionalIndependenceTest.G_SQUARED,
            ConditionalIndependenceTest.CHI_SQUARED,
        )


class GraphScore(StrEnum):
    """
    The scores a score-based search rates a graph by, by the name causal-learn gives
    those it computes.
    """

    BAYESIAN_DIRICHLET_EQUIVALENT_UNIFORM = "local_score_BDeu"
    """
    The Bayesian Dirichlet equivalent uniform score :cite:p:`heckerman1995learning`.
    """

    BAYESIAN_INFORMATION_CRITERION = "local_score_BIC"
    """
    The Bayesian information criterion :cite:p:`schwarz1978estimating` of a linear
    Gaussian model, consistent for such columns :cite:p:`chickering2002optimal`.
    """

    DETERMINISM_AWARE_BAYESIAN_INFORMATION_CRITERION = (
        "local_score_BIC_from_cov_deterministic"
    )
    """
    The Bayesian information criterion of a linear Gaussian model with a small constant
    added to each residual variance :cite:p:`li2024causal`, so that a node its parents
    determine scores finitely.
    """

    GENERALIZED_CROSS_VALIDATED_LIKELIHOOD = "generalized_cross_validated_likelihood"
    """
    The generalized score :cite:p:`huang2018generalized` of :class:`GeneralizedScore`,
    which assumes no form of the relations.
    """

    @property
    def needs_levels(self) -> bool:
        """
        :return: Whether the score rates a graph of discretized columns rather than
            numbers.
        """
        return self is GraphScore.BAYESIAN_DIRICHLET_EQUIVALENT_UNIFORM

    @property
    def local_score_function(self) -> Callable[..., float]:
        """
        :return: The function scoring one node given its parents, as causal-learn's
            local scores do.
        """
        match self:
            case GraphScore.BAYESIAN_DIRICHLET_EQUIVALENT_UNIFORM:
                return local_score_BDeu
            case GraphScore.BAYESIAN_INFORMATION_CRITERION:
                return local_score_BIC_from_cov
            case GraphScore.DETERMINISM_AWARE_BAYESIAN_INFORMATION_CRITERION:
                return local_score_BIC_from_cov_deterministic
            case GraphScore.GENERALIZED_CROSS_VALIDATED_LIKELIHOOD:
                return GeneralizedScore().local_score

    def parameters(self, *, penalty_coefficient: float) -> dict[str, float] | None:
        """
        :param penalty_coefficient: How much each parameter of the model costs, in units
            of the logarithm of the rows; 0.5 is Schwarz's criterion.
        :return: The parameters causal-learn's score takes; ``None`` for one without a
            penalty to set.
        """
        match self:
            case (
                GraphScore.BAYESIAN_INFORMATION_CRITERION
                | GraphScore.DETERMINISM_AWARE_BAYESIAN_INFORMATION_CRITERION
            ):
                return {"lambda_value": penalty_coefficient}
            case _:
                return None


class AdjacencyMatrixMark(IntEnum):
    """
    How causal-learn's adjacency matrix marks the end of an edge at a node: entry ``[i,
    j]`` is the mark the edge between nodes ``i`` and ``j`` shows at ``i``.
    """

    TAIL = -1
    """
    A tail.
    """

    ARROW = 1
    """
    An arrow head.
    """

    CIRCLE = 2
    """
    A circle.
    """

    @property
    def mark(self) -> EdgeMark:
        """
        :return: The same mark on a :class:`GraphEdge`.
        """
        return EdgeMark[self.name]


class KnowledgeKind(StrEnum):
    """
    The kinds of knowledge about a structure that are given before it is learned.
    """

    TIERS = "tiers"
    """
    Tiers that order the variables, none caused by a later one.
    """

    REQUIRED_EDGES = "required edges"
    """
    Pairs of variables of which the first directly causes the second.
    """

    FORBIDDEN_EDGES = "forbidden edges"
    """
    Pairs of variables of which the first does not directly cause the second.
    """

    EXAMPLE_TO_PART_CHECK = "an example-to-part check"
    """
    A check that joins an instance's attribute to its parts' attributes.
    """

    @property
    def correction_under_latent_confounding(self) -> str:
        """
        :return: What to do instead when a learner that allows hidden confounders is
            given this knowledge.
        """
        match self:
            case KnowledgeKind.EXAMPLE_TO_PART_CHECK:
                return (
                    "Leave the check out: the learner learns the edges between an "
                    "instance and its parts from a table of instances and one part each."
                )
            case _:
                return (
                    "Give only required edges, or learn with the Peter-Clark algorithm, "
                    "which assumes no hidden confounders."
                )


class CausalStructureLearner(ABC):
    """
    Learns a causal graph from the rows of one table.
    """

    @classproperty
    def graph_class(cls) -> type[EdgeMarkedGraph]:
        """
        :return: The kind of graph the learner learns.
        """
        return CausalGraph

    @abstractmethod
    def learn(
        self,
        *,
        rows: pd.DataFrame,
        nodes: list[GraphNode],
        domain_knowledge: DomainCausalKnowledge,
    ) -> EdgeMarkedGraph:
        """
        :param rows: The table, one column per node, named by the node.
        :param nodes: The nodes to learn the graph over.
        :param domain_knowledge: What is known about the structure in advance.
        :return: The learned graph over the nodes.
        """


@dataclass(kw_only=True)
class DiscretizedTableStructureLearner(
    CausalStructureLearner, Generic[MarkedGraphType], SubClassSafeGeneric, ABC
):
    """
    Learns a causal graph from the table's columns, discretized into a few levels each
    or, for a test or score on numbers, scaled to unit variance.

    A subclass binds the kind of graph it learns.
    """

    @classproperty
    def graph_class(cls) -> type[EdgeMarkedGraph]:
        """
        :return: The kind of graph the learner learns, as the subclass binds it.
        """
        return cls.get_type_of_generic_parameter(parameter=MarkedGraphType)

    discretizer: Discretizer = field(default_factory=Discretizer)
    """
    How the columns are turned into levels before learning.
    """

    def learn(
        self,
        *,
        rows: pd.DataFrame,
        nodes: list[GraphNode],
        domain_knowledge: DomainCausalKnowledge,
    ) -> MarkedGraphType:
        """
        Deterministic copies and columns that never vary are left out of the learning; a
        copy is restored as a child of its source, and a constant column stays without
        edges.
        """
        node_of = {node.name: node for node in nodes}
        domain_knowledge.check_names(known_names=list(node_of))
        copies = {copy.copy for copy in domain_knowledge.deterministic_copies}
        tested = [
            node
            for node in nodes
            if node.name not in copies and rows[node.name].nunique() > 1
        ]
        tested_names = [node.name for node in tested]
        return self.graph_class.from_edges(
            nodes=nodes,
            edges=self.learn_edges(
                levels=self.encode(columns=rows[tested_names]),
                nodes=tested,
                domain_knowledge=self.to_causal_learn_knowledge(
                    domain_knowledge=domain_knowledge.restricted_to(names=tested_names)
                ),
            )
            + [
                GraphEdge.directed_edge(
                    parent=node_of[copy.source], child=node_of[copy.copy]
                )
                for copy in domain_knowledge.deterministic_copies
            ],
        )

    @property
    def needs_levels(self) -> bool:
        """
        :return: Whether the learner runs on discretized columns rather than numbers.
        """
        return True

    def encode(self, *, columns: pd.DataFrame) -> npt.NDArray:
        """
        :param columns: The columns to learn from.
        :return: The columns discretized by :attr:`discretizer` if :attr:`needs_levels`,
            else scaled to zero mean and unit variance.
        :raises NonNumericColumns: If numbers are needed and a column holds none.
        """
        if self.needs_levels:
            return self.discretizer.fit_transform(columns).to_numpy(dtype=np.int64)
        non_numeric = [
            name
            for name in columns.columns
            if not pd.api.types.is_numeric_dtype(columns[name])
        ]
        if non_numeric:
            raise NonNumericColumns(column_names=non_numeric)
        numbers = columns.to_numpy(dtype=np.float64)
        return (numbers - numbers.mean(axis=0)) / numbers.std(axis=0)

    @abstractmethod
    def learn_edges(
        self,
        *,
        levels: npt.NDArray,
        nodes: list[GraphNode],
        domain_knowledge: CausalLearnKnowledge,
    ) -> list[GraphEdge]:
        """
        :param levels: The columns as :meth:`encode` gives them, one per node, in the
            order of the nodes.
        :param nodes: The nodes to learn the edges between.
        :param domain_knowledge: What is known about them in advance.
        :return: The learned edges between them.
        """

    @staticmethod
    def to_causal_learn_knowledge(
        *,
        domain_knowledge: DomainCausalKnowledge,
    ) -> CausalLearnKnowledge:
        """
        :param domain_knowledge: Domain knowledge about the learned variables.
        :return: The same knowledge as causal-learn takes it.
        """
        translated = CausalLearnKnowledge()
        for tier, names in enumerate(domain_knowledge.tiers):
            for name in names:
                translated.add_node_to_tier(CausalLearnNode(name), tier)
        for edge in domain_knowledge.required_edges:
            translated.add_required_by_node(
                CausalLearnNode(edge.parent), CausalLearnNode(edge.child)
            )
        for edge in domain_knowledge.forbidden_edges:
            translated.add_forbidden_by_node(
                CausalLearnNode(edge.parent), CausalLearnNode(edge.child)
            )
        return translated

    @staticmethod
    def translate_constraints(
        *,
        domain_knowledge: CausalLearnKnowledge,
        node_of: dict[str, CausalLearnNode],
        first_tier: int = 0,
    ) -> CausalLearnKnowledge:
        """
        :param domain_knowledge: The tiers and the required and forbidden edges.
        :param node_of: The node each kept name becomes.
        :param first_tier: The number the earliest tier takes.
        :return: The tiers and edges over the kept names' nodes; an edge or a tier entry
            naming any other is left out.
        """
        translated = CausalLearnKnowledge()
        rules = (
            (domain_knowledge.forbidden_rules_specs, translated.add_forbidden_by_node),
            (domain_knowledge.required_rules_specs, translated.add_required_by_node),
        )
        for specifications, add in rules:
            for parent, child in specifications:
                if {parent.get_name(), child.get_name()} <= node_of.keys():
                    add(node_of[parent.get_name()], node_of[child.get_name()])
        for tier, tier_nodes in domain_knowledge.tier_map.items():
            for node in tier_nodes:
                if node.get_name() in node_of:
                    translated.add_node_to_tier(
                        node_of[node.get_name()], tier + first_tier
                    )
        return translated

    @classmethod
    def edges_oriented_by_knowledge(
        cls,
        *,
        equivalence_class: GeneralGraph,
        nodes: list[GraphNode],
        domain_knowledge: CausalLearnKnowledge,
    ) -> list[GraphEdge]:
        """
        :param equivalence_class: A completed partially directed graph over the nodes,
            as causal-learn holds it.
        :param nodes: Its nodes, in its order.
        :param domain_knowledge: What is known about them in advance.
        :return: Its edges, those it leaves undirected oriented by the knowledge, followed
            by the orientations they imply: the maximally oriented graph
            :cite:p:`meek1995causal,perkovic2017interpreting`.
        :raises LearnedGraphViolatesEdgeConstraints: If the graph breaks the required
            or forbidden edges, so that it stands for no directed graph that keeps them.
        """
        graph = CausalLearnGraph(len(nodes), [node.name for node in nodes])
        graph.G = equivalence_class
        orient_by_background_knowledge(graph, domain_knowledge)
        edges = cls.read_adjacency_matrix(
            graph=meek(graph, domain_knowledge).G.graph, nodes=nodes
        )
        violations = cls.edge_constraint_violations(
            edges=edges, nodes=nodes, domain_knowledge=domain_knowledge
        )
        if violations:
            raise LearnedGraphViolatesEdgeConstraints(violations=violations)
        return edges

    @staticmethod
    def edge_constraint_violations(
        *,
        edges: list[GraphEdge],
        nodes: list[GraphNode],
        domain_knowledge: CausalLearnKnowledge,
    ) -> list[EdgeConstraintViolation]:
        """
        :param edges: Edges oriented by the required and forbidden edges.
        :param nodes: The nodes they join.
        :param domain_knowledge: The required and forbidden edges, the tiers among
            them.
        :return: Every directed edge that is forbidden, every required edge that is
            missing or reversed, and every adjacent pair forbidden both ways.
        """
        node_of = {node.name: CausalLearnNode(node.name) for node in nodes}
        violations = []
        for edge in edges:
            first, second = node_of[edge.first.name], node_of[edge.second.name]
            if edge.is_directed and domain_knowledge.is_forbidden(
                node_of[edge.parent.name], node_of[edge.child.name]
            ):
                violations.append(
                    EdgeConstraintViolation(
                        kind=EdgeConstraintViolationKind.FORBIDDEN_DIRECTION,
                        first=edge.parent.name,
                        second=edge.child.name,
                    )
                )
            if domain_knowledge.is_forbidden(
                first, second
            ) and domain_knowledge.is_forbidden(second, first):
                violations.append(
                    EdgeConstraintViolation(
                        kind=EdgeConstraintViolationKind.ADJACENCY_FORBIDDEN_BOTH_WAYS,
                        first=edge.first.name,
                        second=edge.second.name,
                    )
                )
        directed = {
            (edge.parent.name, edge.child.name) for edge in edges if edge.is_directed
        }
        adjacent = {frozenset((edge.first.name, edge.second.name)) for edge in edges}
        violations.extend(
            EdgeConstraintViolation(
                kind=EdgeConstraintViolationKind.REQUIRED_EDGE_MISSING,
                first=parent.get_name(),
                second=child.get_name(),
            )
            for parent, child in sorted(
                domain_knowledge.required_rules_specs,
                key=lambda pair: (pair[0].get_name(), pair[1].get_name()),
            )
            if frozenset((parent.get_name(), child.get_name())) not in adjacent
            or (child.get_name(), parent.get_name()) in directed
        )
        return violations

    @staticmethod
    def read_adjacency_matrix(
        *, graph: npt.NDArray[np.integer], nodes: list[GraphNode]
    ) -> list[GraphEdge]:
        """
        :param graph: causal-learn's adjacency matrix over the nodes.
        :param nodes: Its nodes, in its order.
        :return: Its edges.
        """
        return [
            GraphEdge(
                first=nodes[first],
                second=nodes[second],
                mark_at_first=AdjacencyMatrixMark(graph[first, second]).mark,
                mark_at_second=AdjacencyMatrixMark(graph[second, first]).mark,
            )
            for first, second in np.argwhere(np.triu(graph != 0, k=1))
        ]

    @staticmethod
    def later_tier_pairs(
        *, domain_knowledge: CausalLearnKnowledge, nodes: list[GraphNode]
    ) -> npt.NDArray[np.bool_]:
        """
        :param domain_knowledge: The tiers of the nodes.
        :param nodes: The nodes, in the order of the matrix.
        :return: Entry ``[i, j]`` is true where node ``i`` lies in a later tier than node
            ``j``, false where either has no tier.
        """
        tier_of = {
            node.get_name(): tier
            for node, tier in domain_knowledge.tier_value_map.items()
        }
        tiers = np.array([tier_of.get(node.name, np.nan) for node in nodes])
        return tiers[:, np.newaxis] > tiers[np.newaxis, :]


@dataclass(kw_only=True)
class HasIndependenceTest(Mixin):
    """
    A learner that decides which variables are adjacent by testing conditional
    independence.
    """

    significance_level: float = 0.05
    """
    The level below which a test's p-value rejects independence.
    """

    independence_test: ConditionalIndependenceTest = (
        ConditionalIndependenceTest.G_SQUARED
    )
    """
    The conditional independence test.
    """

    @property
    def needs_levels(self) -> bool:
        """
        :return: Whether :attr:`independence_test` runs on discretized columns.
        """
        return self.independence_test.needs_levels


@dataclass(kw_only=True)
class HasContextColumn(Mixin):
    """
    A learner that takes one of the columns as the context, such as the domain or the
    regime a row was recorded in.
    """

    context_name: str
    """
    The name of the column that holds the context.
    """

    def position_of_context(self, *, names: list[str]) -> int:
        """
        :param names: The names of the learned columns, in their order.
        :return: The position of the context among them.
        :raises UnknownGraphNode: If no column is named :attr:`context_name`.
        """
        if self.context_name not in names:
            raise UnknownGraphNode(name=self.context_name, known_names=names)
        return names.index(self.context_name)


@dataclass(kw_only=True)
class PeterClarkStructureLearner(
    HasIndependenceTest, DiscretizedTableStructureLearner[CausalGraph]
):
    """
    The Peter-Clark algorithm in its order-independent form.
    """

    def learn_edges(
        self,
        *,
        levels: npt.NDArray,
        nodes: list[GraphNode],
        domain_knowledge: CausalLearnKnowledge,
    ) -> list[GraphEdge]:
        graph = peter_clark(
            levels,
            self.significance_level,
            self.independence_test,
            stable=True,
            show_progress=False,
            node_names=[node.name for node in nodes],
            background_knowledge=domain_knowledge,
        ).G.graph
        return self.read_adjacency_matrix(graph=graph, nodes=nodes)


@dataclass(kw_only=True)
class ChangingDistributionStructureLearner(
    HasContextColumn, HasIndependenceTest, DiscretizedTableStructureLearner[CausalGraph]
):
    """
    Phases 1 and 2 of causal discovery from nonstationary or heterogeneous data (CD-NOD)
    :cite:p:`huang2020causal`: the Peter-Clark algorithm on the columns and a context
    column, such as the domain or the regime a row was recorded in, with every edge at
    the context pointing away from it, so that an edge from the context marks a variable
    whose mechanism changes across contexts.

    .. note::
        It assumes that any hidden common cause is a function of the context, an
        acyclic graph, and faithfulness on the graph with the context. causal-learn
        implements phases 1 and 2 only; phase 3, orientation by independent changes of
        the mechanisms, is not implemented. The tiers, with the context in the
        earliest, and the required and forbidden edges only orient edges after the
        skeleton is found, and a found graph that breaks them raises.
    """

    def learn_edges(
        self,
        *,
        levels: npt.NDArray,
        nodes: list[GraphNode],
        domain_knowledge: CausalLearnKnowledge,
    ) -> list[GraphEdge]:
        """
        :raises UnknownGraphNode: If no varying column is named :attr:`context_name`.
        :raises LearnedGraphViolatesEdgeConstraints: If the found graph breaks the
            required or forbidden edges.
        """
        context_index = self.position_of_context(names=[node.name for node in nodes])
        ordered = [
            *(node for node in nodes if node.name != self.context_name),
            nodes[context_index],
        ]
        columns = np.delete(levels, context_index, axis=1)
        positional_constraints = self.to_positional_names(
            domain_knowledge=domain_knowledge,
            names=[node.name for node in ordered],
        )
        # causal-learn's CD-NOD shows its progress whatever show_progress says.
        with contextlib.redirect_stderr(io.StringIO()):
            graph = changing_distribution_discovery(
                columns,
                levels[:, [context_index]],
                self.significance_level,
                self.independence_test,
                background_knowledge=positional_constraints,
                show_progress=False,
            ).G.graph
        position = [ordered.index(node) for node in nodes]
        edges = self.read_adjacency_matrix(
            graph=graph[np.ix_(position, position)], nodes=nodes
        )
        violations = self.edge_constraint_violations(
            edges=edges, nodes=nodes, domain_knowledge=domain_knowledge
        )
        if violations:
            raise LearnedGraphViolatesEdgeConstraints(violations=violations)
        return edges

    def to_positional_names(
        self, *, domain_knowledge: CausalLearnKnowledge, names: list[str]
    ) -> CausalLearnKnowledge:
        """
        :param domain_knowledge: The tiers and the required and forbidden edges, by the
            nodes' names.
        :param names: The nodes' names in the order causal-learn numbers them, the
            context last.
        :return: The same tiers and edges by causal-learn's positional names, with the
            context in a tier before every other unless the tiers place it.
        """
        node_of = {
            name: CausalLearnNode(f"X{index + 1}") for index, name in enumerate(names)
        }
        translated = self.translate_constraints(
            domain_knowledge=domain_knowledge, node_of=node_of, first_tier=1
        )
        if node_of[self.context_name] not in translated.tier_value_map:
            translated.add_node_to_tier(node_of[self.context_name], 0)
        return translated


@dataclass(kw_only=True)
class SparseMechanismShiftStructureLearner(
    HasContextColumn, HasIndependenceTest, DiscretizedTableStructureLearner[CausalGraph]
):
    """
    The equivalence class the Peter-Clark algorithm finds in the rows pooled over the
    contexts, narrowed to its member graphs of the lowest mechanism shift score: how
    often a variable's mechanism changes between two contexts :cite:p:`perry2022causal`.

    .. note::
        A mechanism changes between two contexts where the test on their rows rejects
        the variable's independence of the context given its parents. It assumes few
        changes, no hidden common cause and an acyclic graph. The context gets no edge,
        and tiers and required and forbidden edges naming it are left out.
    """

    def learn_edges(
        self,
        *,
        levels: npt.NDArray,
        nodes: list[GraphNode],
        domain_knowledge: CausalLearnKnowledge,
    ) -> list[GraphEdge]:
        """
        :raises UnknownGraphNode: If no varying column is named :attr:`context_name`.
        :raises EquivalenceClassTooLarge: If the pooled equivalence class stands for
            more member graphs than :class:`CausalGraph` lists.
        :raises InconsistentGraph: If the graph found in the pooled rows stands for no
            member graph.
        """
        names = [node.name for node in nodes]
        context = self.position_of_context(names=names)
        others = [index for index in range(len(nodes)) if index != context]
        other_nodes = [nodes[index] for index in others]
        pooled = CausalGraph.from_edges(
            nodes=other_nodes,
            edges=PeterClarkStructureLearner(
                significance_level=self.significance_level,
                independence_test=self.independence_test,
            ).learn_edges(
                levels=levels[:, others],
                nodes=other_nodes,
                domain_knowledge=self.translate_constraints(
                    domain_knowledge=domain_knowledge,
                    node_of={
                        name: CausalLearnNode(name)
                        for name in names
                        if name != self.context_name
                    },
                ),
            ),
        )
        members = pooled.member_graphs()
        scores = self.mechanism_shift_scores(
            levels=levels, nodes=nodes, members=members
        )
        lowest = min(scores)
        return self.edges_agreed_by(
            members=[
                member for member, score in zip(members, scores) if score == lowest
            ],
            pooled=pooled,
        )

    def mechanism_shift_scores(
        self,
        *,
        levels: npt.NDArray,
        nodes: list[GraphNode],
        members: list[MemberGraph],
    ) -> list[int]:
        """
        :param levels: The columns as :meth:`encode` gives them, the context among them.
        :param nodes: Their nodes, in their order.
        :param members: Graphs over the nodes other than the context.
        :return: For each member graph, the number of its variables and pairs of
            contexts between which the variable's mechanism changes.
        """
        context = self.position_of_context(names=[node.name for node in nodes])
        tests = [
            CIT(levels[np.isin(levels[:, context], pair)], self.independence_test)
            for pair in itertools.combinations(np.unique(levels[:, context]), 2)
        ]
        column_of = {node: index for index, node in enumerate(nodes)}
        scores = []
        for member in members:
            parent_columns = {
                node: sorted(
                    column_of[parent] for parent in member.predecessors(node=node)
                )
                for node in member.nodes()
            }
            scores.append(
                sum(
                    test(column_of[node], context, parents) < self.significance_level
                    for node, parents in parent_columns.items()
                    for test in tests
                )
            )
        return scores

    @staticmethod
    def edges_agreed_by(
        *, members: list[MemberGraph], pooled: CausalGraph
    ) -> list[GraphEdge]:
        """
        :param members: Member graphs of the pooled equivalence class.
        :param pooled: The pooled equivalence class.
        :return: Each edge of the class, directed where every member graph orients it
            the same way, undirected otherwise.
        """
        edges = []
        for edge in pooled.edges():
            forward = {
                member.has_edge(parent=edge.first, child=edge.second)
                for member in members
            }
            if forward == {True}:
                edges.append(
                    GraphEdge.directed_edge(parent=edge.first, child=edge.second)
                )
            elif forward == {False}:
                edges.append(
                    GraphEdge.directed_edge(parent=edge.second, child=edge.first)
                )
            else:
                edges.append(
                    GraphEdge.undirected_edge(first=edge.first, second=edge.second)
                )
        return edges


@dataclass(kw_only=True)
class ScoreBasedStructureLearner(DiscretizedTableStructureLearner[CausalGraph], ABC):
    """
    Searches for the equivalence class of the best score, then orients it by the
    required and forbidden edges, the tiers among them.

    .. note::
        These edges do not restrict the search. They orient the edges the search leaves
        undirected, followed by the orientations they imply :cite:p:`meek1995causal`; a
        found graph that breaks them raises.
    """

    score: GraphScore = GraphScore.BAYESIAN_DIRICHLET_EQUIVALENT_UNIFORM
    """
    The score of a graph.
    """

    penalty_coefficient: float = 0.5
    """
    How much each parameter of a model costs under the Bayesian information criterion,
    in units of the logarithm of the rows: Schwarz's 0.5 by default; unused by the BDeu
    score.
    """

    @property
    def needs_levels(self) -> bool:
        """
        :return: Whether :attr:`score` rates a graph of discretized columns.
        """
        return self.score.needs_levels

    @property
    def score_parameters(self) -> dict[str, float] | None:
        """
        :return: The parameters causal-learn's score takes.
        """
        return self.score.parameters(penalty_coefficient=self.penalty_coefficient)

    @classproperty
    def minimum_variable_count(cls) -> int:
        """
        :return: The fewest variables causal-learn's score is defined for.
        """
        return 3

    def learn_edges(
        self,
        *,
        levels: npt.NDArray,
        nodes: list[GraphNode],
        domain_knowledge: CausalLearnKnowledge,
    ) -> list[GraphEdge]:
        """
        :raises TooFewVariablesToScore: If there are fewer than
            :attr:`minimum_variable_count` nodes.
        :raises LearnedGraphViolatesEdgeConstraints: If the found graph breaks the
            required or forbidden edges.
        """
        if len(nodes) < self.minimum_variable_count:
            raise TooFewVariablesToScore(
                variable_count=len(nodes),
                minimum_variable_count=self.minimum_variable_count,
            )
        return self.edges_oriented_by_knowledge(
            equivalence_class=self.search(
                levels=levels, names=[node.name for node in nodes]
            ),
            nodes=nodes,
            domain_knowledge=domain_knowledge,
        )

    @abstractmethod
    def search(self, *, levels: npt.NDArray, names: list[str]) -> GeneralGraph:
        """
        :param levels: The columns as :meth:`DiscretizedTableStructureLearner.encode`
            gives them, one per name.
        :param names: The names of the columns.
        :return: The completed partially directed graph of the best score found.
        """


@dataclass(kw_only=True)
class CausalLearnScoredSearch(Mixin):
    """
    A score-based learner whose search causal-learn runs itself, given the score by its
    name, so that it takes only the scores that search computes.
    """

    @classproperty
    @abstractmethod
    def accepted_scores(cls) -> frozenset[GraphScore]:
        """
        :return: The scores the search computes.
        """

    def __post_init__(self) -> None:
        """
        :raises UnsupportedScore: If the search does not compute the learner's score.
        """
        if self.score not in self.accepted_scores:
            raise UnsupportedScore(score=self.score, accepted=self.accepted_scores)


@dataclass(kw_only=True)
class GreedyEquivalenceSearchStructureLearner(ScoreBasedStructureLearner):
    """
    Greedy equivalence search :cite:p:`chickering2002optimal`, which moves between
    equivalence classes while that raises their score.
    """

    def search(self, *, levels: npt.NDArray, names: list[str]) -> GeneralGraph:
        forward = ForwardEquivalenceSearch(
            levels=levels, score=self.score, score_parameters=self.score_parameters
        )
        grown = forward.improve(
            equivalence_class=GeneralGraph([CausalLearnNode(name) for name in names])
        )
        return BackwardEquivalenceSearch(
            levels=levels,
            score=self.score,
            score_parameters=self.score_parameters,
            cached_local_scores=forward.cached_local_scores,
        ).improve(equivalence_class=grown)


@dataclass(kw_only=True)
class DeterminismAwareGreedyEquivalenceSearchStructureLearner(
    CausalLearnScoredSearch, ScoreBasedStructureLearner
):
    """
    Determinism-aware greedy equivalence search (DGES) :cite:p:`li2024causal`: it adds
    the edges a determination would hide, and never removes one within a smallest set
    of variables one of which the others determine.

    .. note::
        It assumes linear relations without hidden common causes; some variables may be
        functions of their parents without noise. causal-learn skips the paper's third
        phase, an exact search around each set.
    """

    score: GraphScore = GraphScore.DETERMINISM_AWARE_BAYESIAN_INFORMATION_CRITERION
    """
    The score of a graph.
    """

    determination_threshold: float = 1e-5
    """
    The residual variance below which a variable counts as determined by others.
    """

    residual_variance_offset: float = 0.01
    """
    The constant the determinism-aware criterion adds to each residual variance.
    """

    @classproperty
    def accepted_scores(cls) -> frozenset[GraphScore]:
        return frozenset((GraphScore.DETERMINISM_AWARE_BAYESIAN_INFORMATION_CRITERION,))

    def search(self, *, levels: npt.NDArray, names: list[str]) -> GeneralGraph:
        return determinism_aware_greedy_equivalence_search(
            levels,
            score_func=self.score,
            parameters=self.score_parameters,
            node_names=names,
            det_threshold=self.determination_threshold,
            det_epsilon=self.residual_variance_offset,
        )["G"]


@dataclass(kw_only=True)
class PermutationBasedStructureLearner(
    CausalLearnScoredSearch, ScoreBasedStructureLearner, ABC
):
    """
    Searches over orders of the variables for the one whose graph scores best.

    .. note::
        causal-learn shuffles the orders with Python's global :mod:`random`, which the
        learner seeds before each search, so that one seed always learns one graph.
    """

    seed: int = 0
    """
    The seed Python's :mod:`random` is set to before each search.
    """

    @classproperty
    def accepted_scores(cls) -> frozenset[GraphScore]:
        return frozenset(
            (
                GraphScore.BAYESIAN_DIRICHLET_EQUIVALENT_UNIFORM,
                GraphScore.BAYESIAN_INFORMATION_CRITERION,
            )
        )

    def search(self, *, levels: npt.NDArray, names: list[str]) -> GeneralGraph:
        random.seed(self.seed)
        return self.search_orders(levels=levels, names=names)

    @abstractmethod
    def search_orders(self, *, levels: npt.NDArray, names: list[str]) -> GeneralGraph:
        """
        :param levels: The columns as :meth:`DiscretizedTableStructureLearner.encode`
            gives them, one per name.
        :param names: The names of the columns.
        :return: The completed partially directed graph of the best order found.
        """


@dataclass(kw_only=True)
class GreedyRelaxationsOfTheSparsestPermutationStructureLearner(
    PermutationBasedStructureLearner
):
    """
    Greedy relaxations of the sparsest permutation (GRaSP) :cite:p:`lam2022greedy`,
    which searches over orders of the variables by tucks, keeping an order while it
    raises the score, and returns the order's equivalence class.

    .. note::
        It assumes no hidden common cause, an acyclic graph, independent rows and a
        consistent score, and is pointwise consistent under assumptions weaker than
        faithfulness. causal-learn tucks any edge at the first level of its depth-first
        search and only covered edges deeper.
    """

    maximum_tuck_depth: int = 3
    """
    How deep the depth-first search over tucks goes.
    """

    def search_orders(self, *, levels: npt.NDArray, names: list[str]) -> GeneralGraph:
        return greedy_relaxations_of_the_sparsest_permutation(
            levels,
            score_func=self.score,
            depth=self.maximum_tuck_depth,
            parameters=self.score_parameters,
            verbose=False,
            node_names=names,
        )


@dataclass(kw_only=True)
class EquivalenceSearchPhase(ABC):
    """
    A phase of greedy equivalence search :cite:p:`chickering2002optimal`, which changes
    an equivalence class one edge at a time, by the change that raises the score most,
    while one does.
    """

    levels: npt.NDArray
    """
    The columns the score is computed on, as
    :meth:`DiscretizedTableStructureLearner.encode` gives them, one per node.
    """

    score: GraphScore
    """
    The score of a graph.
    """

    score_parameters: dict[str, float] | None = None
    """
    The parameters causal-learn's score takes, see :meth:`GraphScore.parameters`.
    """

    cached_local_scores: dict[Any, float] = field(default_factory=dict)
    """
    The score of each node given each set of parents computed so far, keyed as
    causal-learn keys them.
    """

    @cached_property
    def local_score(self) -> LocalScoreClass:
        """
        :return: The score of one node given its parents on :attr:`levels`, as
            causal-learn takes it.
        """
        return LocalScoreClass(
            data=self.levels,
            local_score_fun=self.score.local_score_function,
            parameters=self.score_parameters,
        )

    def improve(self, *, equivalence_class: GeneralGraph) -> GeneralGraph:
        """
        :param equivalence_class: A completed partially directed graph over the
            columns, as causal-learn holds it.
        :return: The completed partially directed graph the phase ends at, which scores
            at least as well.
        """
        graph = equivalence_class
        while (change := self.best_change(graph=graph)) is not None:
            graph = dag2cpdag(pdag2dag(self.apply(graph=graph, change=change)))
        return graph

    @abstractmethod
    def best_change(self, *, graph: GeneralGraph) -> list[Any] | None:
        """
        :param graph: A completed partially directed graph over the columns.
        :return: The change of one edge that raises the score most, as causal-learn's
            operator takes it; ``None`` if no change raises the score.
        """

    @abstractmethod
    def apply(self, *, graph: GeneralGraph, change: list[Any]) -> GeneralGraph:
        """
        :param graph: A completed partially directed graph over the columns.
        :param change: A change of one of its edges, as :meth:`best_change` gives it.
        :return: The graph with the change made.
        """


@dataclass(kw_only=True)
class ForwardEquivalenceSearch(EquivalenceSearchPhase):
    """
    The forward phase of greedy equivalence search :cite:p:`chickering2002optimal`,
    which only adds edges.
    """

    def best_change(self, *, graph: GeneralGraph) -> list[Any] | None:
        """
        :return: The insertion of an edge, with the neighbours of its second node it
            makes that node's parents, as causal-learn's ``insert`` takes it.
        """
        node_count = self.levels.shape[1]
        neighbours, adjacent, parents, successors = precompute_graph_info(
            graph, node_count
        )
        best_gain, best_insertion = 0.0, None
        for first, second in itertools.permutations(range(node_count), 2):
            if second in adjacent[first]:
                continue
            adjacent_neighbours = neighbours[second] & adjacent[first]
            for new_parents in Combinatorial(
                sorted(neighbours[second] - adjacent[first])
            ):
                clique = adjacent_neighbours | set(new_parents)
                if not check_clique_fast(graph, clique) or not insert_vc2_fast(
                    second, first, clique, successors
                ):
                    continue
                gain, insertion, self.cached_local_scores = insert_changed_score_fast(
                    Data=self.levels,
                    i=first,
                    j=second,
                    T=new_parents,
                    NA_set=adjacent_neighbours,
                    Paj_set=parents[second],
                    record_local_score=self.cached_local_scores,
                    score_func=self.local_score,
                    parameters=self.score_parameters,
                )
                if gain > best_gain:
                    best_gain, best_insertion = gain, insertion
        return best_insertion

    def apply(self, *, graph: GeneralGraph, change: list[Any]) -> GeneralGraph:
        return insert(graph, *change)


@dataclass(kw_only=True)
class BackwardEquivalenceSearch(EquivalenceSearchPhase):
    """
    The backward phase of greedy equivalence search :cite:p:`chickering2002optimal`,
    which only removes edges.
    """

    def best_change(self, *, graph: GeneralGraph) -> list[Any] | None:
        """
        :return: The deletion of an edge, with the neighbours of its second node it
            makes children of both its nodes, as causal-learn's ``delete`` takes it.
        """
        node_count = self.levels.shape[1]
        neighbours, adjacent, parents, _ = precompute_graph_info(graph, node_count)
        best_gain, best_deletion = 0.0, None
        for first, second in itertools.permutations(range(node_count), 2):
            if second not in neighbours[first] and first not in parents[second]:
                continue
            adjacent_neighbours = neighbours[second] & adjacent[first]
            for new_children in Combinatorial(sorted(adjacent_neighbours)):
                if not check_clique_fast(
                    graph, adjacent_neighbours - set(new_children)
                ):
                    continue
                gain, deletion, self.cached_local_scores = delete_changed_score_fast(
                    Data=self.levels,
                    i=first,
                    j=second,
                    H=new_children,
                    NA_set=adjacent_neighbours,
                    Paj_set=parents[second],
                    record_local_score=self.cached_local_scores,
                    score_func=self.local_score,
                    parameters=self.score_parameters,
                )
                if gain > best_gain:
                    best_gain, best_deletion = gain, deletion
        return best_deletion

    def apply(self, *, graph: GeneralGraph, change: list[Any]) -> GeneralGraph:
        return delete(graph, *change)


@dataclass(kw_only=True)
class BestOrderScoreSearchStructureLearner(PermutationBasedStructureLearner):
    """
    Best order score search (BOSS) :cite:p:`andrews2023fast`, which moves one variable
    at a time to the place in the order that raises the score most, followed by the
    backward phase of greedy equivalence search, :class:`BackwardEquivalenceSearch`.

    .. note::
        It assumes no hidden common cause, an acyclic graph, independent rows and a
        consistent score; with the backward phase it returns the true equivalence class
        in the large sample limit under faithfulness.
    """

    def search_orders(self, *, levels: npt.NDArray, names: list[str]) -> GeneralGraph:
        return BackwardEquivalenceSearch(
            levels=levels, score=self.score, score_parameters=self.score_parameters
        ).improve(
            equivalence_class=best_order_score_search(
                levels,
                score_func=self.score,
                parameters=self.score_parameters,
                verbose=False,
                node_names=names,
            )
        )


class ExactSearchMethod(StrEnum):
    """
    How an exact search finds the graph of the best score, by the name causal-learn
    gives it.
    """

    A_STAR = "astar"
    """
    The A* search for a shortest path through the orders of the variables
    :cite:p:`yuan2013learning`.
    """

    DYNAMIC_PROGRAMMING = "dp"
    """
    Dynamic programming over the subsets of the variables :cite:p:`silander2006simple`.
    """


@dataclass(kw_only=True)
class ExactScoreSearchStructureLearner(DiscretizedTableStructureLearner[CausalGraph]):
    """
    Exact search for the directed acyclic graph of the best Bayesian information
    criterion among those obeying the tiers and the required and forbidden edges, and
    its equivalence class oriented by them :cite:p:`yuan2013learning,silander2006simple`.

    .. note::
        The search finds the score's global optimum; the criterion, whose penalty is
        always Schwarz's, is consistent for linear Gaussian columns without hidden
        common causes. Time and memory grow exponentially with the variables.
    """

    search_method: ExactSearchMethod = ExactSearchMethod.A_STAR
    """
    How the best graph is found.
    """

    maximum_parent_count: int | None = None
    """
    The most parents a variable may have; with a cap the graph is the best only among
    the graphs that obey it.
    """

    maximum_variable_count: int = 15
    """
    The most variables a search is attempted over.
    """

    @property
    def needs_levels(self) -> bool:
        """
        :return: False: the criterion rates linear models of numbers.
        """
        return False

    def learn_edges(
        self,
        *,
        levels: npt.NDArray,
        nodes: list[GraphNode],
        domain_knowledge: CausalLearnKnowledge,
    ) -> list[GraphEdge]:
        """
        :raises TooManyVariablesToSearchExactly: If there are more nodes than
            :attr:`maximum_variable_count`.
        :raises RequiredEdgesFormACycle: If the required edges contain a directed cycle.
        """
        if len(nodes) > self.maximum_variable_count:
            raise TooManyVariablesToSearchExactly(
                variable_count=len(nodes),
                maximum_variable_count=self.maximum_variable_count,
            )
        index_of = {node.name: index for index, node in enumerate(nodes)}
        required = np.zeros((len(nodes), len(nodes)))
        for parent, child in domain_knowledge.required_rules_specs:
            required[index_of[parent.get_name()], index_of[child.get_name()]] = 1
        if not Dag.is_dag(required):
            raise RequiredEdgesFormACycle(
                required_edges=[
                    KnownEdge(parent=parent.get_name(), child=child.get_name())
                    for parent, child in domain_knowledge.required_rules_specs
                ]
            )
        dag, _ = bic_exact_search(
            levels,
            super_graph=self.allowed_edges(
                domain_knowledge=domain_knowledge, nodes=nodes
            ),
            include_graph=required,
            search_method=self.search_method,
            max_parents=self.maximum_parent_count,
        )
        causal_learn_nodes = [CausalLearnNode(node.name) for node in nodes]
        best = Dag(causal_learn_nodes)
        for parent, child in np.argwhere(dag != 0):
            best.add_directed_edge(
                causal_learn_nodes[parent], causal_learn_nodes[child]
            )
        return self.edges_oriented_by_knowledge(
            equivalence_class=dag2cpdag(best),
            nodes=nodes,
            domain_knowledge=domain_knowledge,
        )

    @classmethod
    def allowed_edges(
        cls, *, domain_knowledge: CausalLearnKnowledge, nodes: list[GraphNode]
    ) -> npt.NDArray:
        """
        :param domain_knowledge: What is known about the nodes in advance.
        :param nodes: The nodes, in the order of the matrix.
        :return: Entry ``[i, j]`` is one where node ``i`` may be a parent of node ``j``:
            never itself, a node of a later tier or the parent of a forbidden edge.
        """
        index_of = {node.name: index for index, node in enumerate(nodes)}
        allowed = np.ones((len(nodes), len(nodes)))
        np.fill_diagonal(allowed, 0)
        for parent, child in domain_knowledge.forbidden_rules_specs:
            allowed[index_of[parent.get_name()], index_of[child.get_name()]] = 0
        allowed[
            cls.later_tier_pairs(domain_knowledge=domain_knowledge, nodes=nodes)
        ] = 0
        return allowed


@dataclass(kw_only=True)
class LinearNonGaussianStructureLearner(
    DiscretizedTableStructureLearner[MarkedGraphType], ABC
):
    """
    Learns a causal graph from continuous columns whose relations are linear and whose
    noise is non-Gaussian.

    A subclass binds the kind of graph it learns.
    """

    maximum_refused_value_count: int = 10
    """
    The most distinct values a column may hold and still be refused as not continuous.
    """

    @property
    def needs_levels(self) -> bool:
        """
        :return: False: the learner runs on numbers.
        """
        return False

    def encode(self, *, columns: pd.DataFrame) -> npt.NDArray:
        """
        :raises FewValuedColumns: Also if a column holds at most
            :attr:`maximum_refused_value_count` distinct values, unlike
            :meth:`DiscretizedTableStructureLearner.encode`.
        """
        numbers = super().encode(columns=columns)
        few_valued = [
            name
            for name in columns.columns
            if columns[name].nunique() <= self.maximum_refused_value_count
        ]
        if few_valued:
            raise FewValuedColumns(
                column_names=few_valued,
                maximum_value_count=self.maximum_refused_value_count,
            )
        return numbers


@dataclass(kw_only=True)
class DirectLinearNonGaussianStructureLearner(
    LinearNonGaussianStructureLearner[CausalGraph]
):
    """
    DirectLiNGAM :cite:p:`shimizu2011directlingam`, which finds the causal order of
    linear relations with non-Gaussian noise one exogenous variable at a time, and
    prunes the edges by adaptive lasso, giving one directed acyclic graph.

    .. note::
        It assumes linear relations, an acyclic graph, continuous and mutually
        independent non-Gaussian noise, and no hidden common cause; under them the graph
        itself, not only its equivalence class, is identified. It reads tiers as no
        directed path leading from a later tier to an earlier one, and cannot take
        required or forbidden edges, which name direct edges.
    """

    def learn_edges(
        self,
        *,
        levels: npt.NDArray,
        nodes: list[GraphNode],
        domain_knowledge: CausalLearnKnowledge,
    ) -> list[GraphEdge]:
        """
        :raises UnsupportedRequiredOrForbiddenEdges: If there are required or forbidden
            edges.
        """
        if domain_knowledge.required_rules_specs:
            raise UnsupportedRequiredOrForbiddenEdges(kind=KnowledgeKind.REQUIRED_EDGES)
        if domain_knowledge.forbidden_rules_specs:
            raise UnsupportedRequiredOrForbiddenEdges(
                kind=KnowledgeKind.FORBIDDEN_EDGES
            )
        model = DirectLiNGAM(
            prior_knowledge=self.forbidden_paths(
                domain_knowledge=domain_knowledge, nodes=nodes
            )
        )
        model.fit(levels)
        return [
            GraphEdge.directed_edge(parent=nodes[cause], child=nodes[effect])
            for effect, cause in np.argwhere(model.adjacency_matrix_ != 0)
        ]

    @classmethod
    def forbidden_paths(
        cls, *, domain_knowledge: CausalLearnKnowledge, nodes: list[GraphNode]
    ) -> npt.NDArray[np.integer] | None:
        """
        :param domain_knowledge: The tiers of the nodes.
        :param nodes: The nodes, in the order of the matrix.
        :return: Entry ``[i, j]`` is zero where no directed path may lead from node
            ``j`` to node ``i``, as from a later tier to an earlier one, and minus one,
            unknown, elsewhere; ``None`` without tiers. DirectLiNGAM takes this matrix
            as its prior knowledge.
        """
        if not domain_knowledge.tier_value_map:
            return None
        later = cls.later_tier_pairs(domain_knowledge=domain_knowledge, nodes=nodes)
        return np.where(later.T, 0, -1)


@dataclass(kw_only=True)
class TakesNoEdgeConstraints(Mixin):
    """
    A learner that takes no tiers and no required or forbidden edges.
    """

    @staticmethod
    def to_causal_learn_knowledge(
        *,
        domain_knowledge: DomainCausalKnowledge,
    ) -> CausalLearnKnowledge:
        """
        :raises UnsupportedEdgeConstraints: If there are tiers, or required or forbidden
            edges.
        """
        if any(domain_knowledge.tiers):
            raise UnsupportedEdgeConstraints(kind=KnowledgeKind.TIERS)
        if domain_knowledge.required_edges:
            raise UnsupportedEdgeConstraints(kind=KnowledgeKind.REQUIRED_EDGES)
        if domain_knowledge.forbidden_edges:
            raise UnsupportedEdgeConstraints(kind=KnowledgeKind.FORBIDDEN_EDGES)
        return DiscretizedTableStructureLearner.to_causal_learn_knowledge(
            domain_knowledge=domain_knowledge
        )


@dataclass(kw_only=True)
class RepetitiveCausalDiscoveryStructureLearner(
    TakesNoEdgeConstraints, LinearNonGaussianStructureLearner[AcyclicDirectedMixedGraph]
):
    """
    Repetitive causal discovery :cite:p:`maeda2020rcd`: each variable's ancestors and
    parents from regressions on small sets of variables, and a bidirected edge for each
    pair whose noise stays correlated, which a hidden variable causes both of.

    .. note::
        It assumes linear relations, an acyclic graph, and independent non-Gaussian
        noise of the recorded and hidden variables. It takes no tiers and no required
        or forbidden edges, and runs with causal-learn's defaults but for
        :attr:`normality_significance_level`.
    """

    normality_significance_level: float = 0.01
    """
    The significance level of the Shapiro–Wilk test RCD runs on a variable, or on what
    is left of it once its ancestors are regressed out, before it orients by it: above
    this p-value the variable counts as Gaussian and no ancestor is found through it.
    """

    @classproperty
    def significance_level_taking_every_variable_as_non_gaussian(cls) -> float:
        """
        :return: One, which no p-value exceeds, so that every variable counts as
            non-Gaussian, as the learner's assumptions say.
        """
        return 1.0

    def learn_edges(
        self,
        *,
        levels: npt.NDArray,
        nodes: list[GraphNode],
        domain_knowledge: CausalLearnKnowledge,
    ) -> list[GraphEdge]:
        """
        :return: A directed edge from each variable to each it causes directly, and a
            bidirected edge between each pair a hidden variable causes both of.
        """
        adjacency = (
            RCD(shapiro_alpha=self.normality_significance_level)
            .fit(levels)
            .adjacency_matrix_
        )
        confounded = np.isnan(adjacency)
        return [
            GraphEdge.directed_edge(parent=nodes[cause], child=nodes[effect])
            for effect, cause in np.argwhere(~confounded & (adjacency != 0))
        ] + [
            GraphEdge.bidirected_edge(first=nodes[first], second=nodes[second])
            for first, second in np.argwhere(np.triu(confounded))
        ]


@dataclass(kw_only=True)
class AdditiveRegression:
    """
    Regresses a column on others by a sum of one smooth function per other column, each
    a combination of cubic splines fitted by ridge regression.
    """

    spline_count: int = 20
    """
    How many cubic splines each explanatory column is expanded into.
    """

    penalty: float = 1.0
    """
    The ridge penalty on the coefficients of the splines.
    """

    @classproperty
    def spline_degree(cls) -> int:
        """
        :return: Three, the degree of a cubic spline.
        """
        return 3

    def residual(
        self, *, columns: npt.NDArray, explained: int, explanatory: Collection[int]
    ) -> npt.NDArray:
        """
        :param columns: The columns, one per variable.
        :param explained: The index of the column to explain.
        :param explanatory: The indices of the columns that explain it.
        :return: What the fitted sum leaves of the explained column; the column itself
            if nothing explains it.
        """
        if not explanatory:
            return columns[:, explained]
        inputs = columns[:, sorted(explanatory)]
        model = make_pipeline(
            SplineTransformer(
                n_knots=self.spline_count - self.spline_degree + 1,
                degree=self.spline_degree,
            ),
            Ridge(alpha=self.penalty),
        ).fit(inputs, columns[:, explained])
        return columns[:, explained] - model.predict(inputs)


@dataclass(kw_only=True)
class AdditiveParentSearch:
    """
    The search of causal additive models with unobserved variables over one table
    :cite:p:`maeda2021causal`: a variable's parents are a set of variables whose
    additive regression leaves a residual independent of them, kept where each stays a
    parent given the others; two variables that are neither's parent but whose residuals
    stay dependent are related through a hidden variable.

    Independence is tested by the gamma approximation of the Hilbert-Schmidt
    independence criterion :cite:p:`gretton2008kernel`.
    """

    columns: npt.NDArray
    """
    The columns, one per variable.
    """

    significance_level: float
    """
    The level below which a test's p-value rejects independence.
    """

    maximum_explanatory_count: int
    """
    The most variables regressed on at once to find a variable's parents.
    """

    regression: AdditiveRegression
    """
    How a variable is regressed on others.
    """

    fitted_residuals: dict[tuple[int, frozenset[int]], npt.NDArray] = field(
        default_factory=dict, init=False
    )
    """
    The residual of each variable on each set of others computed so far.
    """

    @property
    def variable_count(self) -> int:
        """
        :return: How many variables the table has.
        """
        return self.columns.shape[1]

    def residual(self, *, explained: int, explanatory: Collection[int]) -> npt.NDArray:
        """
        :return: :meth:`AdditiveRegression.residual` of the variable on the others,
            computed once per variable and set.
        """
        key = (explained, frozenset(explanatory))
        if key not in self.fitted_residuals:
            self.fitted_residuals[key] = self.regression.residual(
                columns=self.columns, explained=explained, explanatory=explanatory
            )
        return self.fitted_residuals[key]

    @staticmethod
    def independence_p_value(*, first: npt.NDArray, second: npt.NDArray) -> float:
        """
        :return: The p-value of the hypothesis that the two are independent.
        """
        _, p_value = hsic_test_gamma(first, second)
        return float(p_value)

    @cached_property
    def neighbours(self) -> list[set[int]]:
        """
        :return: For each variable, the variables it depends on.
        """
        neighbours = [set() for _ in range(self.variable_count)]
        for first, second in itertools.combinations(range(self.variable_count), 2):
            if (
                self.independence_p_value(
                    first=self.columns[:, first], second=self.columns[:, second]
                )
                < self.significance_level
            ):
                neighbours[first].add(second)
                neighbours[second].add(first)
        return neighbours

    def parents(self) -> list[set[int]]:
        """
        :return: For each variable, its parents: found among sets of two up to
            :attr:`maximum_explanatory_count` variables, the search starting over from
            pairs after each find, then each kept only where the variable's residual on
            the other parents stays dependent on the parent's own residual.
        """
        parents = [set() for _ in range(self.variable_count)]
        residuals = self.columns.copy()
        size = 2
        while size <= self.maximum_explanatory_count:
            found = False
            for variables in itertools.combinations(range(self.variable_count), size):
                child = self.child_of(
                    variables=set(variables), parents=parents, residuals=residuals
                )
                if child is None:
                    continue
                parents[child] |= set(variables) - {child}
                residuals[:, child] = self.residual(
                    explained=child, explanatory=parents[child]
                )
                found = True
            size = 2 if found else size + 1
        for child in range(self.variable_count):
            parents[child] -= {
                parent
                for parent in parents[child]
                if self.independence_p_value(
                    first=self.residual(
                        explained=child, explanatory=parents[child] - {parent}
                    ),
                    second=self.residual(explained=parent, explanatory=parents[parent]),
                )
                > self.significance_level
            }
        return parents

    def child_of(
        self,
        *,
        variables: set[int],
        parents: list[set[int]],
        residuals: npt.NDArray,
    ) -> int | None:
        """
        :param variables: A set of variables none of which is yet a parent of another.
        :param parents: The parents found so far.
        :param residuals: Each variable's residual on its parents found so far.
        :return: The variable the others of the set cause: the one whose residual on
            them is most independent of their residuals, independently enough, while
            each of their residuals depends on its residual; ``None`` if there is none.
        """
        if any(
            first in parents[second] or second in parents[first]
            for first, second in itertools.combinations(variables, 2)
        ):
            return None
        best_child, best_p_value = None, 0.0
        for child in variables:
            causes = variables - {child}
            if not causes <= self.neighbours[child]:
                continue
            p_value = self.independence_p_value(
                first=self.residual(
                    explained=child, explanatory=causes | parents[child]
                ),
                second=residuals[:, sorted(causes)],
            )
            if p_value > best_p_value:
                best_child, best_p_value = child, p_value
        if best_child is None or best_p_value <= self.significance_level:
            return None
        if any(
            self.independence_p_value(
                first=residuals[:, best_child], second=residuals[:, cause]
            )
            > self.significance_level
            for cause in variables - {best_child}
        ):
            return None
        return best_child

    def hidden_relations(self, *, parents: list[set[int]]) -> list[tuple[int, int]]:
        """
        :param parents: Each variable's parents.
        :return: The pairs of dependent variables, neither a parent of the other, whose
            residuals on their parents stay dependent.
        """
        return [
            (first, second)
            for first, second in itertools.combinations(range(self.variable_count), 2)
            if first not in parents[second]
            and second not in parents[first]
            and second in self.neighbours[first]
            and self.independence_p_value(
                first=self.residual(explained=first, explanatory=parents[first]),
                second=self.residual(explained=second, explanatory=parents[second]),
            )
            < self.significance_level
        ]


@dataclass(kw_only=True)
class CausalAdditiveModelWithUnobservedVariablesStructureLearner(
    TakesNoEdgeConstraints, DiscretizedTableStructureLearner[AcyclicDirectedMixedGraph]
):
    """
    Causal additive models with unobserved variables (CAM-UV) :cite:p:`maeda2021causal`
    on continuous columns, by :class:`AdditiveParentSearch`.

    .. note::
        It assumes an acyclic graph and each variable a sum of one nonlinear function
        per parent, recorded or hidden, plus independent noise. A bidirected edge stands
        for a hidden common cause or a hidden variable on a causal path, which it cannot
        tell apart. It takes no tiers and no required or forbidden edges.
    """

    significance_level: float = 0.01
    """
    The level below which an independence test's p-value rejects independence.
    """

    maximum_explanatory_count: int = 3
    """
    The most variables regressed on at once to find a variable's parents.
    """

    regression: AdditiveRegression = field(default_factory=AdditiveRegression)
    """
    How a variable is regressed on others.
    """

    @property
    def needs_levels(self) -> bool:
        """
        :return: False: the learner runs on numbers.
        """
        return False

    def learn_edges(
        self,
        *,
        levels: npt.NDArray,
        nodes: list[GraphNode],
        domain_knowledge: CausalLearnKnowledge,
    ) -> list[GraphEdge]:
        """
        :return: A directed edge from each variable to each it causes directly, and a
            bidirected edge between each pair related through a hidden variable.
        """
        search = AdditiveParentSearch(
            columns=levels,
            significance_level=self.significance_level,
            maximum_explanatory_count=self.maximum_explanatory_count,
            regression=self.regression,
        )
        parents = search.parents()
        return [
            GraphEdge.directed_edge(parent=nodes[parent], child=nodes[child])
            for child, child_parents in enumerate(parents)
            for parent in sorted(child_parents)
        ] + [
            GraphEdge.bidirected_edge(first=nodes[first], second=nodes[second])
            for first, second in search.hidden_relations(parents=parents)
        ]


@dataclass(kw_only=True)
class FastCausalInferenceStructureLearner(
    HasIndependenceTest, DiscretizedTableStructureLearner[AncestralGraph]
):
    """
    Fast causal inference :cite:p:`spirtes2000causation`, which learns a partial
    ancestral graph and so allows hidden variables that cause two or more of the table's
    columns.

    .. note::
        Tiers and forbidden edges are rejected: causal-learn turns each into a tail as
        well as an arrow, which claims a cause the data does not show once a hidden
        variable may cause both ends. Required edges are kept.
    """

    maximum_conditioning_set_size: int | None = None
    """
    How many variables a test may condition on; ``None`` for no limit.
    """

    maximum_discriminating_path_length: int | None = None
    """
    How long a discriminating path may be that orients an edge; ``None`` for no limit.
    """

    @classproperty
    def no_limit(cls) -> int:
        """
        :return: The value causal-learn reads as no limit on a size or a length.
        """
        return -1

    def learn_edges(
        self,
        *,
        levels: npt.NDArray,
        nodes: list[GraphNode],
        domain_knowledge: CausalLearnKnowledge,
    ) -> list[GraphEdge]:
        """
        Unlike :meth:`DiscretizedTableStructureLearner.learn_edges`, an arrow that the
        learned edges' own directed paths contradict is learned as a circle, see
        :meth:`AncestralGraph.weaken_contradicted_arrows`.
        """
        with contextlib.redirect_stdout(io.StringIO()):
            graph, _ = fast_causal_inference(
                levels,
                independence_test_method=self.independence_test,
                alpha=self.significance_level,
                depth=self.limit_of(maximum=self.maximum_conditioning_set_size),
                max_path_length=self.limit_of(
                    maximum=self.maximum_discriminating_path_length
                ),
                show_progress=False,
                node_names=[node.name for node in nodes],
                background_knowledge=domain_knowledge,
            )
        return (
            AncestralGraph.from_edges(
                nodes=nodes,
                edges=self.read_adjacency_matrix(graph=graph.graph, nodes=nodes),
            )
            .weaken_contradicted_arrows()
            .edges()
        )

    def limit_of(self, *, maximum: int | None) -> int:
        """
        :param maximum: A limit, or ``None`` for none.
        :return: The limit as causal-learn takes it.
        """
        return self.no_limit if maximum is None else maximum

    @staticmethod
    def to_causal_learn_knowledge(
        *,
        domain_knowledge: DomainCausalKnowledge,
    ) -> CausalLearnKnowledge:
        """
        :raises UnsupportedKnowledgeUnderLatentConfounding: If the knowledge has tiers
            or forbidden edges.
        """
        if any(domain_knowledge.tiers):
            raise UnsupportedKnowledgeUnderLatentConfounding(kind=KnowledgeKind.TIERS)
        if domain_knowledge.forbidden_edges:
            raise UnsupportedKnowledgeUnderLatentConfounding(
                kind=KnowledgeKind.FORBIDDEN_EDGES
            )
        return DiscretizedTableStructureLearner.to_causal_learn_knowledge(
            domain_knowledge=domain_knowledge
        )


# %% what is learned


@dataclass(frozen=True, kw_only=True)
class PartOfCollection:
    """
    One part of a collection, as a query's variable names it.
    """

    collection: str
    """
    The name of the collection.
    """

    index: int
    """
    The position of the part in it.
    """

    def __str__(self) -> str:
        """
        :return: The name of the part, as :class:`Index` names an element.
        """
        return Index._name_of_element_(container_name=self.collection, key=self.index)


@dataclass(kw_only=True)
class LearnedCausalStructure:
    """
    The causal structure learned for one class, ready to choose the variables a causal
    query about the class adjusts for.

    Its edges are the causal relations of the class in a class diagram, read as they are
    when asked.
    """

    relations: CausalRelationsOfClass
    """
    The causal relations of the class.
    """

    nodes: list[GraphNode]
    """
    A node for each variable of the class's model.
    """

    training_rows: pd.DataFrame
    """
    The model's training rows, one column per example-level node, named as the graph's
    nodes are, which rank the valid adjustment sets by their support.
    """

    graph_class: type[EdgeMarkedGraph] = CausalGraph
    """
    The kind of graph the causal relations are read as; one not closed under union is
    learned once per scope, for the class table and for each collection.
    """

    @property
    def selector(self) -> AdjustmentSelector:
        """
        :return: What chooses an adjustment set from the class's causal relations, of
            the class table's graph for a graph learned once per scope.
        """
        return self.selector_of(scope=None)

    def selector_covering(self, *, variable_names: list[str]) -> AdjustmentSelector:
        """
        :param variable_names: The names of a query's cause, effect and declared
            confounders.
        :return: What chooses an adjustment set among them: :attr:`selector`, or for a
            graph learned once per scope, that of the collection whose part they reach.
        :raises QuerySpansSeveralParts: If, for a graph learned once per scope, they
            reach two collections or two parts of one.
        """
        if self.graph_class.is_closed_under_union:
            return self.selector
        return self.selector_of(scope=self.scope_of(variable_names=variable_names))

    def selector_of(self, *, scope: str | None) -> AdjustmentSelector:
        """
        :param scope: The collection whose table a graph was learned from, or ``None``
            for the class table.
        :return: What chooses an adjustment set from the graph of that scope, over its
            nodes: every node for a graph that is closed under union, else the class
            table's nodes and those of the collection's parts.
        """
        nodes = (
            self.nodes
            if self.graph_class.is_closed_under_union
            else [node for node in self.nodes if node.collection in (None, scope)]
        )
        return AdjustmentSelector(
            graph=self.relations.causal_graph(
                nodes=nodes, graph_class=self.graph_class, scope=scope
            )
        )

    def scope_of(self, *, variable_names: list[str]) -> str | None:
        """
        :param variable_names: The names of a query's variables.
        :return: The collection whose one part the variables reach; ``None`` if they
            reach no part.
        :raises QuerySpansSeveralParts: If they reach two collections or two parts of
            one.
        """
        parts = {
            PartOfCollection(collection=node.collection, index=index)
            for name in variable_names
            for node in self.nodes
            if (index := node.part_index_of(variable_name=name)) is not None
        }
        if not parts:
            return None
        if len(parts) > 1:
            raise QuerySpansSeveralParts(
                variable_names=variable_names,
                parts=sorted(str(part) for part in parts),
            )
        [part] = parts
        return part.collection


# %% learning from a relational circuit's tables


@dataclass(kw_only=True)
class RelationalCausalStructureLearner:
    """
    Learns a causal graph over a relational circuit's variables: over the instances'
    attributes and aggregation statistics from the class table, and over each
    exchangeable part's attributes, with the statistics, from that part's table.

    A part attribute is one template node for every part of its collection, named
    ``Class.collection.attribute``. The circuit lets an instance's attributes reach a
    part's attributes only through the aggregation statistics, so without an
    :attr:`example_to_part_check` no edge joins an instance attribute and a part
    attribute.

    The learned graph is kept in a class diagram, as causal relations of the circuit's
    class.
    """

    class_diagram: ClassDiagram
    """
    The diagram that keeps the learned relations, holding every class an attribute of
    the circuit's variables belongs to.
    """

    learner: CausalStructureLearner = field(default_factory=PeterClarkStructureLearner)
    """
    What learns the graph of each table.
    """

    example_to_part_check: ExampleToPartCheck | None = None
    """
    What finds the instance attributes that depend on a part attribute even given the
    aggregation statistics and any one other attribute the dependence could run through.

    Each such pair is joined by an edge from the instance attribute to the part
    attribute, as the circuit draws an instance before its parts, unless the domain
    causal knowledge's tiers place the part attribute first.
    """

    part_draw_seed: int = 0
    """
    The seed of the draw of one part per instance, for a learner that learns one graph
    per scope.
    """

    def learn(
        self,
        *,
        circuit: RelationalProbabilisticCircuit,
        instances: list[Any],
        domain_knowledge: DomainCausalKnowledge | None = None,
    ) -> LearnedCausalStructure:
        """
        :param circuit: A fitted relational circuit.
        :param instances: The instances it was fitted on.
        :param domain_knowledge: What is known about the structure in advance, naming part
            attributes by their template node.
        :return: The structure learned from the circuit's training tables.
        """
        domain_knowledge = domain_knowledge or DomainCausalKnowledge()
        tables = circuit.training_tables(
            instances=instances
        ).without_position_variables(circuit=circuit)
        statistic_names = {
            variable.name
            for template in circuit.collection_distribution_templates.values()
            for variable in template.latent_variables
        }
        position_variables = set(circuit.position_variables)
        example_nodes = [
            GraphNode(
                variable=variable,
                level=(
                    NodeLevel.AGGREGATION_STATISTIC
                    if variable.name in statistic_names
                    else NodeLevel.EXAMPLE_ATTRIBUTE
                ),
            )
            for variable in circuit.class_probabilistic_circuit.variables
            if variable not in position_variables
        ]
        if not self.learner.graph_class.is_closed_under_union:
            return self.learn_per_scope(
                circuit=circuit,
                tables=tables,
                example_nodes=example_nodes,
                domain_knowledge=domain_knowledge,
            )
        example_names = [node.name for node in example_nodes]
        example_graph = self.learner.learn(
            rows=tables.example_rows,
            nodes=example_nodes,
            domain_knowledge=domain_knowledge.restricted_to(names=example_names),
        )
        nodes, edges = list(example_nodes), example_graph.edges()
        for part, table in tables.part_tables.items():
            part_node_of_column = self.part_node_of_column(
                part=part, part_nodes=self.create_part_nodes(circuit=circuit, part=part)
            )
            part_edges = self.learn_part_edges(
                rows=table.rows,
                part_node_of_column=part_node_of_column,
                example_nodes=example_nodes,
                domain_knowledge=domain_knowledge,
            )
            nodes += part_node_of_column.values()
            edges += part_edges + self.learn_example_to_part_edges(
                part=part,
                tables=tables,
                part_node_of_column=part_node_of_column,
                part_edges=part_edges,
                example_nodes=example_nodes,
                domain_knowledge=domain_knowledge,
            )
        return LearnedCausalStructure(
            relations=self.record_in_class_diagram(
                circuit=circuit, edges_by_scope={None: edges}
            ),
            nodes=nodes,
            training_rows=tables.example_rows,
        )

    def learn_per_scope(
        self,
        *,
        circuit: RelationalProbabilisticCircuit,
        tables: RelationalTrainingTables,
        example_nodes: list[GraphNode],
        domain_knowledge: DomainCausalKnowledge,
    ) -> LearnedCausalStructure:
        """
        :param circuit: A fitted relational circuit.
        :param tables: Its training tables.
        :param example_nodes: The nodes of the class table.
        :param domain_knowledge: What is known about the structure in advance.
        :return: The structure of one graph learned from the class table, and one per
            collection from a table that pairs every instance with one of its parts,
            drawn at random, as a learner whose graphs are not closed under union
            needs.
        :raises UnsupportedKnowledgeUnderLatentConfounding: If an
            :attr:`example_to_part_check` is given.
        """
        if self.example_to_part_check is not None:
            raise UnsupportedKnowledgeUnderLatentConfounding(
                kind=KnowledgeKind.EXAMPLE_TO_PART_CHECK
            )
        example_names = [node.name for node in example_nodes]
        edges_by_scope = {
            None: self.learner.learn(
                rows=tables.example_rows,
                nodes=example_nodes,
                domain_knowledge=domain_knowledge.restricted_to(names=example_names),
            ).edges()
        }
        nodes = list(example_nodes)
        for part, table in tables.part_tables.items():
            part_node_of_column = self.part_node_of_column(
                part=part, part_nodes=self.create_part_nodes(circuit=circuit, part=part)
            )
            part_nodes = list(part_node_of_column.values())
            scope_nodes = example_nodes + part_nodes
            edges_by_scope[part] = self.learner.learn(
                rows=self.collection_rows(
                    example_rows=tables.example_rows,
                    table=table.one_part_per_example(seed=self.part_draw_seed),
                    part_node_of_column=part_node_of_column,
                ),
                nodes=scope_nodes,
                domain_knowledge=domain_knowledge.restricted_to(
                    names=[node.name for node in scope_nodes]
                ),
            ).edges()
            nodes += part_nodes
        return LearnedCausalStructure(
            relations=self.record_in_class_diagram(
                circuit=circuit, edges_by_scope=edges_by_scope
            ),
            nodes=nodes,
            training_rows=tables.example_rows,
            graph_class=self.learner.graph_class,
        )

    @staticmethod
    def collection_rows(
        *,
        example_rows: pd.DataFrame,
        table: PartTrainingTable,
        part_node_of_column: dict[str, GraphNode],
    ) -> pd.DataFrame:
        """
        :param example_rows: The class table.
        :param table: A part table with one row per instance.
        :param part_node_of_column: The template nodes of the part's attributes, by
            column.
        :return: Each instance's row of the class table, followed by its part's
            attributes, named by their template nodes.
        """
        parts = table.rows.drop(columns=table.aggregation_names).rename(
            columns={column: node.name for column, node in part_node_of_column.items()}
        )
        return pd.concat(
            [
                example_rows.iloc[table.example_positions].reset_index(drop=True),
                parts.reset_index(drop=True),
            ],
            axis=1,
        )

    def record_in_class_diagram(
        self,
        *,
        circuit: RelationalProbabilisticCircuit,
        edges_by_scope: dict[str | None, list[GraphEdge]],
    ) -> CausalRelationsOfClass:
        """
        Replace the causal relations of the circuit's class in :attr:`class_diagram`
        with the learned edges.

        :param circuit: A fitted relational circuit.
        :param edges_by_scope: The learned edges of each scope: ``None`` for the class
            table or for a graph not learned per scope, else the collection's name.
        :return: The causal relations of the class.
        """
        relations = CausalRelationsOfClass(
            class_diagram=self.class_diagram,
            owner=self.class_diagram.get_wrapped_class(clazz=circuit.class_),
        )
        endpoints = self.create_endpoints(
            extractor=circuit.feature_extractor,
            relations=circuit.collection_associations,
            collection=None,
        )
        for part, template in circuit.collection_distribution_templates.items():
            endpoints += self.create_endpoints(
                extractor=template.template_distribution.feature_extractor,
                relations=template.template_distribution.collection_associations,
                collection=relations.owner.get_field(name=part),
            )
        endpoint_of = {endpoint.name: endpoint for endpoint in endpoints}
        relations.replace_relations(
            relations=[
                CausalRelation(
                    source=relations.owner,
                    target=relations.owner,
                    first=endpoint_of[edge.first.name],
                    second=endpoint_of[edge.second.name],
                    mark_at_first=edge.mark_at_first,
                    mark_at_second=edge.mark_at_second,
                    scope=scope,
                )
                for scope, edges in edges_by_scope.items()
                for edge in edges
            ]
        )
        return relations

    def create_endpoints(
        self,
        *,
        extractor: FeatureExtractor,
        relations: list[CollectionAssociation],
        collection: WrappedField | None,
    ) -> list[CausalEndpoint]:
        """
        :param extractor: The feature extractor of the circuit's class, or of the parts
            in one of its collections.
        :param relations: The collection relations of the circuit's class, or of the
            parts in that collection, whose counts the circuit models.
        :param collection: The field of the class holding those parts, or ``None`` for
            the class itself.
        :return: The variable of the class each feature and each count is.
        """
        prefix = () if collection is None else (collection,)
        count_endpoints: list[CausalEndpoint] = [
            PartClassCountEndpoint(
                relation=relation, part_class=part_class, collection=collection
            )
            for relation in relations
            for part_class in relation.counted_part_classes
        ]
        count_endpoints += [
            SuccessionCountEndpoint(
                relation=relation,
                predecessor_class=predecessor_class,
                successor_class=successor_class,
                collection=collection,
            )
            for relation in relations
            for predecessor_class, successor_class in relation.counted_successions
        ]
        return count_endpoints + [
            (
                StatisticEndpoint(statistic=feature, collection=collection)
                if feature in extractor.aggregation_features
                else AttributeEndpoint(
                    fields=prefix
                    + AttributeEndpoint.along(
                        class_diagram=self.class_diagram,
                        access_path=feature._access_path_,
                    ).fields
                )
            )
            for feature in extractor.features
        ]

    @staticmethod
    def create_part_nodes(
        *, circuit: RelationalProbabilisticCircuit, part: str
    ) -> list[GraphNode]:
        """
        :param circuit: A fitted relational circuit.
        :param part: One of its exchangeable parts.
        :return: One template node per attribute of the part, the classes at the
            positions of its relations left out.
        """
        template = circuit.collection_distribution_templates[part]
        statistic_names = {variable.name for variable in template.latent_variables}
        part_circuit = template.template_distribution
        position_variables = set(part_circuit.position_variables)
        return [
            GraphNode(
                variable=replace(
                    variable,
                    name=f"{circuit.class_.__name__}.{part}.{variable.name}",
                ),
                level=NodeLevel.PART_ATTRIBUTE,
                collection=part,
            )
            for variable in part_circuit.class_probabilistic_circuit.variables
            if variable.name not in statistic_names
            and variable not in position_variables
        ]

    @staticmethod
    def part_node_of_column(
        *, part: str, part_nodes: list[GraphNode]
    ) -> dict[str, GraphNode]:
        """
        :param part: An exchangeable part.
        :param part_nodes: The template nodes of its attributes.
        :return: Each template node by the name the part's training table gives its
            column.
        """
        return {node.name.split(f".{part}.", 1)[1]: node for node in part_nodes}

    def learn_part_edges(
        self,
        *,
        rows: pd.DataFrame,
        part_node_of_column: dict[str, GraphNode],
        example_nodes: list[GraphNode],
        domain_knowledge: DomainCausalKnowledge,
    ) -> list[GraphEdge]:
        """
        :param rows: The training table of an exchangeable part.
        :param part_node_of_column: The template nodes of its attributes, by column.
        :param example_nodes: The nodes of the class table.
        :param domain_knowledge: What is known about the structure in advance.
        :return: The edges learned from the part's table that touch a part attribute.
        """
        part_nodes = list(part_node_of_column.values())
        statistic_nodes = [node for node in example_nodes if node.name in rows.columns]
        renamed = rows.rename(
            columns={column: node.name for column, node in part_node_of_column.items()}
        )
        names = [node.name for node in statistic_nodes + part_nodes]
        graph = self.learner.learn(
            rows=renamed,
            nodes=statistic_nodes + part_nodes,
            domain_knowledge=domain_knowledge.restricted_to(names=names),
        )
        return [
            edge
            for edge in graph.edges()
            if edge.first in part_nodes or edge.second in part_nodes
        ]

    def learn_example_to_part_edges(
        self,
        *,
        part: str,
        tables: RelationalTrainingTables,
        part_node_of_column: dict[str, GraphNode],
        part_edges: list[GraphEdge],
        example_nodes: list[GraphNode],
        domain_knowledge: DomainCausalKnowledge,
    ) -> list[GraphEdge]:
        """
        :param part: An exchangeable part.
        :param tables: The circuit's training tables.
        :param part_node_of_column: The template nodes of the part's attributes, by
            column.
        :param part_edges: The edges learned from the part's table.
        :param example_nodes: The nodes of the class table.
        :param domain_knowledge: What is known about the structure in advance.
        :return: An edge for every dependence :attr:`example_to_part_check` keeps
            between an instance attribute and an attribute of the part; none without a
            check.
        """
        if self.example_to_part_check is None:
            return []
        example_node_of = {node.name: node for node in example_nodes}
        return [
            domain_knowledge.orient_edge(
                cause=example_node_of[dependence.example_attribute],
                adjacent=part_node_of_column[dependence.part_attribute],
            )
            for dependence in self.example_to_part_check.dependences_given_another_attribute(
                example_rows=tables.example_rows,
                part_collection=part,
                table=tables.part_tables[part],
                adjacency=PartAttributeAdjacency.from_part_edges(
                    part_edges=part_edges, part_node_of_column=part_node_of_column
                ),
            )
        ]
