"""
The adjustment identification distance between a learned graph and the true graph
:cite:p:`henckel2024adjustment`: the share of ordered pairs of nodes whose effect the
learned graph infers wrongly, when it identifies each by one adjustment strategy.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from enum import StrEnum
from functools import cached_property

from krrood.probabilistic_models.causal_structure.graph import CausalGraph, GraphNode
from krrood.probabilistic_models.causal_structure.identification import AdjustmentSet

from experiments.causal_structure_learning.truth import GraphTruth

# %% what a learned graph claims about an effect


class IdentificationStrategy(StrEnum):
    """
    How a learned graph identifies the effect of one node on another, each strategy of
    the adjustment identification distance :cite:p:`henckel2024adjustment`; each
    first checks that the graph is amenable to the pair.
    """

    PARENT = "parent"
    """
    Adjust for the cause's parents, or claim no effect where the effect is among them.
    """

    ANCESTOR = "ancestor"
    """
    Adjust for the cause's ancestors where the effect is its descendant, else claim no
    effect.
    """

    OPTIMAL = "optimal"
    """
    Adjust for the optimal set :cite:p:`henckel2022graphical` where the effect is the
    cause's descendant, else claim no effect.
    """


class EffectClaimKind(StrEnum):
    """
    What a learned graph claims about the effect of one node on another.
    """

    NOT_IDENTIFIABLE = "not identifiable"
    """
    The graph cannot tell the effect.
    """

    NO_EFFECT = "no effect"
    """
    The effect is not the cause's descendant, so intervening on the cause leaves it.
    """

    ADJUSTMENT = "adjustment"
    """
    Adjusting for a set of nodes gives the effect.
    """


@dataclass(frozen=True, kw_only=True)
class EffectClaim:
    """
    A learned graph's claim about the effect of one node on another.
    """

    kind: EffectClaimKind
    """
    What it claims.
    """

    adjustment: AdjustmentSet = field(default_factory=AdjustmentSet)
    """
    The set it adjusts for, for an adjustment claim.
    """


# %% the relations among the nodes of a learned graph


@dataclass(kw_only=True)
class PartiallyDirectedRelations:
    """
    The relations among the nodes of a graph of directed and undirected edges that the
    adjustment identification distance reads :cite:p:`henckel2024adjustment`: along its
    directed edges, and along possibly directed paths, which also take undirected ones.
    """

    graph: CausalGraph
    """
    The graph.
    """

    @cached_property
    def neighbours_of(self) -> dict[GraphNode, set[GraphNode]]:
        """
        :return: Each node's neighbours along undirected edges.
        """
        neighbours = {node: set() for node in self.graph.nodes()}
        for edge in self.graph.edges():
            if edge.is_undirected:
                neighbours[edge.first].add(edge.second)
                neighbours[edge.second].add(edge.first)
        return neighbours

    def parents(self, *, node: GraphNode) -> set[GraphNode]:
        """
        :return: The node's parents along directed edges.
        """
        return set(self.graph.directed_part.predecessors(node=node))

    def descendants(self, *, node: GraphNode) -> set[GraphNode]:
        """
        :return: The node and every node a directed path leads to from it.
        """
        return self.graph.directed_part.descendants(node=node) | {node}

    def ancestors_avoiding(
        self, *, node: GraphNode, avoided: GraphNode
    ) -> set[GraphNode]:
        """
        :return: The node and every node a directed path that does not pass the avoided
            node leads from to it.
        """
        reached, frontier = {node}, [node]
        while frontier:
            for parent in self.parents(node=frontier.pop()) - reached - {avoided}:
                reached.add(parent)
                frontier.append(parent)
        return reached

    def is_amenable(self, *, cause: GraphNode, effect: GraphNode) -> bool:
        """
        :return: Whether every possibly directed path from the cause to the effect
            starts with an edge directed out of the cause.
        """
        reached, frontier = set(), list(self.neighbours_of[cause])
        while frontier:
            node = frontier.pop()
            if node in reached or node == cause:
                continue
            reached.add(node)
            frontier.extend(
                set(self.graph.directed_part.successors(node=node))
                | self.neighbours_of[node]
            )
        return effect not in reached

    def claim(
        self, *, strategy: IdentificationStrategy, cause: GraphNode, effect: GraphNode
    ) -> EffectClaim:
        """
        :return: What the graph claims about the effect of the cause on the effect by
            the strategy.
        """
        if not self.is_amenable(cause=cause, effect=effect):
            return EffectClaim(kind=EffectClaimKind.NOT_IDENTIFIABLE)
        if strategy is IdentificationStrategy.PARENT:
            if effect in self.parents(node=cause):
                return EffectClaim(kind=EffectClaimKind.NO_EFFECT)
            return self.adjustment_claim(nodes=self.parents(node=cause))
        descendants = self.descendants(node=cause)
        if effect not in descendants:
            return EffectClaim(kind=EffectClaimKind.NO_EFFECT)
        if strategy is IdentificationStrategy.ANCESTOR:
            return self.adjustment_claim(
                nodes=self.graph.directed_part.ancestors(node=cause)
            )
        causal = descendants & self.ancestors_avoiding(node=effect, avoided=cause)
        return self.adjustment_claim(
            nodes=set().union(*(self.parents(node=node) for node in causal))
            - descendants
        )

    @staticmethod
    def adjustment_claim(*, nodes: set[GraphNode]) -> EffectClaim:
        """
        :return: The claim that adjusting for the nodes gives the effect.
        """
        return EffectClaim(
            kind=EffectClaimKind.ADJUSTMENT,
            adjustment=AdjustmentSet(nodes=frozenset(nodes)),
        )


# %% the distance


@dataclass(kw_only=True)
class AdjustmentIdentificationDistance:
    """
    Verifies a learned graph's claims about every ordered pair of distinct nodes
    against the true directed acyclic graph, as the adjustment identification distance
    does :cite:p:`henckel2024adjustment`; the true graph identifies every effect, so a
    claim that an effect is not identifiable is always wrong.
    """

    truth: GraphTruth
    """
    The true graph, without hidden nodes.
    """

    def distance(
        self, *, learned: CausalGraph, strategy: IdentificationStrategy
    ) -> float:
        """
        :param learned: A graph learned over the truth's scored nodes.
        :param strategy: How the learned graph identifies each effect.
        :return: The share of ordered pairs of distinct nodes whose claim is wrong.
        """
        relations = PartiallyDirectedRelations(graph=learned)
        pairs = list(itertools.permutations(learned.nodes(), 2))
        wrong = sum(
            not self.holds(
                claim=relations.claim(strategy=strategy, cause=cause, effect=effect),
                cause=cause,
                effect=effect,
            )
            for cause, effect in pairs
        )
        return wrong / len(pairs)

    def holds(self, *, claim: EffectClaim, cause: GraphNode, effect: GraphNode) -> bool:
        """
        :return: Whether the true graph confirms the claim.
        """
        match claim.kind:
            case EffectClaimKind.NOT_IDENTIFIABLE:
                return False
            case EffectClaimKind.NO_EFFECT:
                return effect not in self.truth.directed_acyclic_graph.descendants(
                    node=cause
                )
            case EffectClaimKind.ADJUSTMENT:
                return self.truth.is_valid_adjustment(
                    cause=cause, effect=effect, adjustment=claim.adjustment
                )
