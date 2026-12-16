"""
The truth a learned graph is compared with: the true graph in every class a learner may
learn, and whether a set of observed nodes adjusts for an effect in the true graph.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property

from causallearn.utils.DAG2CPDAG import dag2cpdag

from krrood.probabilistic_models.causal_structure.ancestral_graph import AncestralGraph
from krrood.probabilistic_models.causal_structure.domain_causal_knowledge import (
    DomainCausalKnowledge,
    KnownEdge,
)
from krrood.probabilistic_models.causal_structure.graph import (
    CausalGraph,
    EdgeMarkedGraph,
    GraphNode,
    MemberGraph,
)
from krrood.probabilistic_models.causal_structure.hidden_variable_graph import (
    DirectedGraphWithHiddenNodes,
)
from krrood.probabilistic_models.causal_structure.identification import (
    AdjustmentCheck,
    AdjustmentSelector,
    AdjustmentSet,
    IdentifiedEffect,
)
from krrood.probabilistic_models.causal_structure.learning import (
    DiscretizedTableStructureLearner,
)
from krrood.probabilistic_models.causal_structure.mixed_graph import (
    AcyclicDirectedMixedGraph,
)

# %% the truth of a dataset


@dataclass(kw_only=True)
class GraphTruth:
    """
    The true graph of a dataset, in every class a learner may learn, over the observed
    nodes.
    """

    graph: DirectedGraphWithHiddenNodes
    """
    The true directed acyclic graph, hidden nodes included.
    """

    context_name: str | None = None
    """
    The node of the context the rows were recorded in, such as their regime, which
    nothing causes and no score covers; ``None`` without a context.
    """

    @cached_property
    def observed_nodes(self) -> list[GraphNode]:
        """
        :return: The nodes the rows record, in the order of their names.
        """
        return [self.graph.node_named(name=name) for name in self.graph.observed_names]

    @cached_property
    def scored_nodes(self) -> list[GraphNode]:
        """
        :return: The observed nodes other than the context, in the order of their names.
        """
        return [node for node in self.observed_nodes if node.name != self.context_name]

    @cached_property
    def directed_acyclic_graph(self) -> MemberGraph:
        """
        :return: The true graph, hidden nodes included.
        """
        [member] = self.graph.causal_graph().member_graphs()
        return member

    @cached_property
    def maximal_ancestral_graph(self) -> AncestralGraph:
        """
        :return: The maximal ancestral graph over the observed nodes.
        """
        return self.graph.maximal_ancestral_graph()

    @cached_property
    def observed_graph(self) -> CausalGraph | None:
        """
        :return: The true graph over the observed nodes; ``None`` with hidden nodes,
            whose effects no graph over the observed nodes shows.
        """
        if self.graph.hidden:
            return None
        return self.graph.causal_graph()

    def equivalence_class(self, *, knowledge: DomainCausalKnowledge) -> CausalGraph:
        """
        :param knowledge: What a learner is told in advance.
        :return: The completed partially directed graph of the true graph, its undirected
            edges oriented by the knowledge, away from the context, and the orientations
            they imply: the maximally oriented graph
            :cite:p:`perkovic2017interpreting`. Only defined without hidden nodes.
        """
        if self.context_name is not None:
            knowledge = replace(
                knowledge,
                forbidden_edges=[
                    *knowledge.forbidden_edges,
                    *(
                        KnownEdge(parent=node.name, child=self.context_name)
                        for node in self.scored_nodes
                    ),
                ],
            )
        return CausalGraph.from_edges(
            nodes=self.observed_nodes,
            edges=DiscretizedTableStructureLearner.edges_oriented_by_knowledge(
                equivalence_class=dag2cpdag(self.graph.causal_learn_graph()),
                nodes=self.observed_nodes,
                domain_knowledge=DiscretizedTableStructureLearner.to_causal_learn_knowledge(
                    domain_knowledge=knowledge
                ),
            ),
        )

    def graph_in_class_of(
        self, *, learned: EdgeMarkedGraph, knowledge: DomainCausalKnowledge
    ) -> EdgeMarkedGraph | None:
        """
        :param learned: A learned graph.
        :param knowledge: What its learner was told in advance.
        :return: The true graph in the learned graph's class: the maximally oriented
            graph for a causal graph, the partial ancestral graph for an ancestral graph
            learned without tiers, the latent projection for a mixed graph of directed
            and bidirected edges; ``None`` where the class has no true graph, such as a
            causal graph's with hidden nodes.
        """
        if isinstance(learned, AcyclicDirectedMixedGraph):
            return self.graph.latent_projection()
        if isinstance(learned, AncestralGraph):
            if any(knowledge.tiers):
                return None
            return self.graph.partial_ancestral_graph()
        if self.graph.hidden:
            return None
        return self.equivalence_class(knowledge=knowledge)

    def is_valid_adjustment(
        self, *, cause: GraphNode, effect: GraphNode, adjustment: AdjustmentSet
    ) -> bool:
        """
        :return: Whether the set meets the adjustment criterion in the true graph, hidden
            nodes included :cite:p:`shpitser2010validity`.
        """
        return (
            AdjustmentCheck(
                member_graph=self.directed_acyclic_graph, cause=cause, effect=effect
            ).failure_reason(adjustment=adjustment)
            is None
        )

    def smallest_valid_adjustment(
        self, *, cause: GraphNode, effect: GraphNode, maximum_adjustment_size: int
    ) -> AdjustmentSet | None:
        """
        :return: The smallest set of observed nodes that is valid in the true graph, the
            first by name among those of its size; ``None`` if none of at most
            ``maximum_adjustment_size`` nodes is.
        """
        identification = AdjustmentSelector(
            graph=self.graph.causal_graph(),
            maximum_adjustment_size=maximum_adjustment_size,
        ).identify(cause=cause, effect=effect, eligible=set(self.observed_nodes))
        if not isinstance(identification, IdentifiedEffect):
            return None
        return identification.adjustment

    def ancestral_pairs(self) -> list[tuple[GraphNode, GraphNode]]:
        """
        :return: Every ordered pair of scored nodes of which the first is an ancestor of
            the second in the true graph.
        """
        return [
            (cause, effect)
            for cause in self.scored_nodes
            for effect in self.scored_nodes
            if cause in self.directed_acyclic_graph.ancestors(node=effect)
        ]
