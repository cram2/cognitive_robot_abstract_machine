"""
An acyclic directed mixed graph over the variables of a fitted model: which variables
cause which directly, and which pairs a hidden variable causes both of.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

from krrood.patterns.classproperty import classproperty
from typing_extensions import Iterable

from krrood.probabilistic_models.causal_structure.exceptions import (
    CyclicDirectedEdges,
    NeitherDirectedNorBidirectedEdge,
)
from krrood.probabilistic_models.causal_structure.graph import (
    GraphEdge,
    GraphNode,
    GraphWithMembers,
    HiddenCommonCause,
    MemberGraph,
)

# %% the graph


@dataclass(eq=False, kw_only=True)
class AcyclicDirectedMixedGraph(GraphWithMembers):
    """
    A graph of directed and bidirected edges whose directed edges form no cycle
    :cite:p:`richardson2003markov`.

    A directed edge says its parent causes its child directly and no hidden variable
    causes both. A bidirected edge says a hidden variable causes both ends, and leaves
    open whether one also causes the other directly. Two nodes without an edge share
    neither.
    """

    @classproperty
    def is_closed_under_union(cls) -> bool:
        """
        :return: False, unlike :meth:`EdgeMarkedGraph.is_closed_under_union`: a
            bidirected edge may stand for a variable that a table over more variables
            records.
        """
        return False

    def add_nodes_and_edges(
        self, *, nodes: Iterable[GraphNode], edges: Iterable[GraphEdge]
    ) -> None:
        """
        :raises NeitherDirectedNorBidirectedEdge: Also if an edge is neither directed
            nor bidirected.
        """
        edges = list(edges)
        for edge in edges:
            if not (edge.is_directed or edge.is_bidirected):
                raise NeitherDirectedNorBidirectedEdge(edge=edge)
        super().add_nodes_and_edges(nodes=nodes, edges=edges)

    def explain_missing_member_graphs(self) -> CyclicDirectedEdges:
        return CyclicDirectedEdges(cycle=self.directed_part.cycle())

    @cached_property
    def directed_part(self) -> MemberGraph:
        """
        :return: The graph's nodes and directed edges.
        """
        directed = MemberGraph()
        directed.add_nodes_from(nodes=self.nodes())
        directed.add_edges_from(
            edges=(
                (edge.parent, edge.child) for edge in self.edges() if edge.is_directed
            )
        )
        return directed

    @cached_property
    def _member_graphs(self) -> list[MemberGraph]:
        """
        :return: The member graphs, as :meth:`GraphWithMembers._member_graphs` lists
            them: the directed edges, a :class:`HiddenCommonCause` of the ends of each
            bidirected edge, and per bidirected edge no direct edge or one either way,
            wherever that is acyclic; none if the directed edges form a cycle.
        """
        if not self.directed_part.is_acyclic:
            return []
        bidirected = [edge for edge in self.edges() if edge.is_bidirected]
        confounded = self.directed_part.copy()
        for edge in bidirected:
            hidden = HiddenCommonCause(edge=edge)
            confounded.add_edge(parent=hidden, child=edge.first)
            confounded.add_edge(parent=hidden, child=edge.second)
        members = []
        partial_members = [(confounded, 0)]
        while partial_members:
            partial, settled_count = partial_members.pop()
            if settled_count == len(bidirected):
                members.append(partial)
                if len(members) > self.maximum_member_graphs:
                    return members
                continue
            edge = bidirected[settled_count]
            partial_members.append((partial, settled_count + 1))
            for parent, child in ((edge.first, edge.second), (edge.second, edge.first)):
                extended = partial.copy()
                extended.add_edge(parent=parent, child=child)
                if extended.is_acyclic:
                    partial_members.append((extended, settled_count + 1))
        return members
