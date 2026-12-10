"""
Graphs whose nodes are the objects they hold, as Bayesian networks and causal graphs
have them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import rustworkx as rx
from krrood.patterns.field_metadata import JSONMetadata
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric
from typing_extensions import Generic, Iterable, Iterator, TypeVar

NodeType = TypeVar("NodeType")

# %% the graph


@dataclass(kw_only=True)
class Graph(Generic[NodeType], SubClassSafeGeneric):
    """
    A graph whose nodes are the objects it holds, each held once.
    """

    graph: rx.PyDiGraph = field(
        default_factory=lambda: rx.PyDiGraph(multigraph=False),
        kw_only=True,
        metadata=JSONMetadata(serialize=False).as_dict(),
    )
    """
    The graph, whose node data are the nodes.
    """

    indices: dict[NodeType, int] = field(
        default_factory=dict,
        repr=False,
        kw_only=True,
        metadata=JSONMetadata(serialize=False).as_dict(),
    )
    """
    The index of every node in :attr:`graph`.
    """

    def __len__(self) -> int:
        return len(self.graph)

    def __iter__(self) -> Iterator[NodeType]:
        return iter(self.graph.nodes())

    def __eq__(self, other: object) -> bool:
        """
        :param other: Another object.
        :return: Whether it is a graph of the same nodes, in the same order, and the
            same edges.
        """
        return (
            isinstance(other, Graph)
            and self.nodes() == other.nodes()
            and list(self.graph.weighted_edge_list())
            == list(other.graph.weighted_edge_list())
        )

    def index_of(self, *, node: NodeType) -> int:
        """
        :param node: A node of the graph.
        :return: Its index in :attr:`graph`.
        """
        return self.indices[node]

    def add_node(self, *, node: NodeType) -> None:
        """
        Add a node, unless the graph already has it.

        :param node: The node.
        """
        if node not in self.indices:
            self.indices[node] = self.graph.add_node(node)

    def add_nodes_from(self, *, nodes: Iterable[NodeType]) -> None:
        """
        :param nodes: The nodes to add, as :meth:`add_node` adds each.
        """
        for node in nodes:
            self.add_node(node=node)

    def nodes(self) -> list[NodeType]:
        """
        :return: The nodes, in the order they were added.
        """
        return self.graph.nodes()


# %% directed acyclic graphs


@dataclass(eq=False, kw_only=True)
class DirectedAcyclicGraph(Graph[NodeType]):
    """
    A graph whose edges each lead from a parent to a child, with no directed cycle.
    """

    def add_edge(self, *, parent: NodeType, child: NodeType) -> None:
        """
        Add an edge, and its nodes if the graph lacks them.

        :param parent: The node the edge leaves.
        :param child: The node it enters.
        """
        self.add_node(node=parent)
        self.add_node(node=child)
        self.graph.add_edge(self.index_of(node=parent), self.index_of(node=child), None)

    def add_edges_from(self, *, edges: Iterable[tuple[NodeType, NodeType]]) -> None:
        """
        :param edges: The edges to add, as :meth:`add_edge` adds each.
        """
        for parent, child in edges:
            self.add_edge(parent=parent, child=child)

    def edges(self) -> list[tuple[NodeType, NodeType]]:
        """
        :return: The edges, each as its parent and its child.
        """
        return [
            (self.graph[parent], self.graph[child])
            for parent, child in self.graph.edge_list()
        ]

    def successors(self, *, node: NodeType) -> list[NodeType]:
        """
        :param node: A node.
        :return: Its children.
        """
        return self.graph.successors(self.index_of(node=node))

    def predecessors(self, *, node: NodeType) -> list[NodeType]:
        """
        :param node: A node.
        :return: Its parents.
        """
        return self.graph.predecessors(self.index_of(node=node))

    def descendants(self, *, node: NodeType) -> set[NodeType]:
        """
        :param node: A node.
        :return: The nodes a directed path leads to from it.
        """
        return {
            self.graph[index]
            for index in rx.descendants(self.graph, self.index_of(node=node))
        }

    def ancestors(self, *, node: NodeType) -> set[NodeType]:
        """
        :param node: A node.
        :return: The nodes a directed path leads from to it.
        """
        return {
            self.graph[index]
            for index in rx.ancestors(self.graph, self.index_of(node=node))
        }

    def in_degree(self, *, node: NodeType) -> int:
        """
        :param node: A node.
        :return: How many parents it has.
        """
        return self.graph.in_degree(self.index_of(node=node))

    def has_edge(self, *, parent: NodeType, child: NodeType) -> bool:
        """
        :param parent: A node.
        :param child: Another node.
        :return: Whether an edge leads from the first to the second.
        """
        return self.graph.has_edge(
            self.index_of(node=parent), self.index_of(node=child)
        )

    @property
    def is_acyclic(self) -> bool:
        """
        :return: Whether no directed path leads from a node back to itself.
        """
        return rx.is_directed_acyclic_graph(self.graph)

    def cycle(self) -> list[NodeType]:
        """
        :return: The nodes of one directed cycle, in its order; none if there is none.
        """
        return [self.graph[parent] for parent, _ in rx.digraph_find_cycle(self.graph)]

    def is_directionally_separated(
        self, *, first: set[NodeType], second: set[NodeType], given: set[NodeType]
    ) -> bool:
        """
        :param first: Nodes.
        :param second: Other nodes, none of them in the first.
        :param given: The nodes conditioned on, none of them in the first or second.
        :return: Whether the given nodes d-separate the first from the second: every
            path between them is blocked (Koller and Friedman, 2009, algorithm 3.1).
        """
        opens_colliders = set(given).union(
            *(self.ancestors(node=node) for node in given)
        )
        reached: set[NodeType] = set()
        visited: set[tuple[NodeType, bool]] = set()
        to_visit = [(node, True) for node in first]
        while to_visit:
            node, from_a_child = to_visit.pop()
            if (node, from_a_child) in visited:
                continue
            visited.add((node, from_a_child))
            if node not in given:
                reached.add(node)
            if from_a_child and node not in given:
                to_visit.extend(
                    (parent, True) for parent in self.predecessors(node=node)
                )
                to_visit.extend((child, False) for child in self.successors(node=node))
            elif not from_a_child:
                if node not in given:
                    to_visit.extend(
                        (child, False) for child in self.successors(node=node)
                    )
                if node in opens_colliders:
                    to_visit.extend(
                        (parent, True) for parent in self.predecessors(node=node)
                    )
        return not reached & set(second)
