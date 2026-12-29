"""
A causal graph over the variables of a fitted model: which variables cause which, as far
as the data settles it, and the directed acyclic graphs it stands for.
"""

from __future__ import annotations

import itertools
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import cached_property

from causallearn.graph.Edge import Edge as CausalLearnEdge
from causallearn.graph.Endpoint import Endpoint
from causallearn.graph.GeneralGraph import GeneralGraph
from causallearn.graph.GraphNode import GraphNode as CausalLearnNode
from krrood.adapters.json_serializer import (
    DataclassJSONSerializer,
    SubclassJSONSerializer,
    from_json,
    to_json,
)
from krrood.patterns.classproperty import classproperty
from krrood.random_events.variable import Variable
from typing_extensions import Any, Iterable, Self, TypeVar

from krrood.probabilistic_models.exceptions import ProbabilisticModelException
from krrood.probabilistic_models.graph import DirectedAcyclicGraph, Graph
from krrood.probabilistic_models.causal_structure.exceptions import (
    EquivalenceClassTooLarge,
    InconsistentGraph,
    NotADirectedEdge,
    NotAnEndOfTheEdge,
    NotAPartAttribute,
    UnknownGraphNode,
)

# %% nodes and edges


class EdgeMark(StrEnum):
    """
    What an edge shows at one of its ends.
    """

    TAIL = "tail"
    """
    The node at this end is not caused by the node at the other.
    """

    ARROW = "arrow"
    """
    The node at this end is caused by the node at the other.
    """

    CIRCLE = "circle"
    """
    The data leaves open whether the node at this end is caused by the node at the
    other.
    """

    @property
    def symbol_at_start(self) -> str:
        """
        :return: How the mark is drawn at the left end of an edge, as in ``o->``.
        """
        match self:
            case EdgeMark.TAIL:
                return "-"
            case EdgeMark.ARROW:
                return "<"
            case EdgeMark.CIRCLE:
                return "o"

    @property
    def symbol_at_end(self) -> str:
        """
        :return: How the mark is drawn at the right end of an edge, as in ``o->``.
        """
        match self:
            case EdgeMark.TAIL:
                return "-"
            case EdgeMark.ARROW:
                return ">"
            case EdgeMark.CIRCLE:
                return "o"


class NodeLevel(StrEnum):
    """
    What a node of a relational model's graph stands for.
    """

    EXAMPLE_ATTRIBUTE = "example_attribute"
    """
    An attribute of the modelled object itself.
    """

    AGGREGATION_STATISTIC = "aggregation_statistic"
    """
    A statistic over the parts of one of its collections, such as how many there are.
    """

    PART_ATTRIBUTE = "part_attribute"
    """
    An attribute shared by every part of one of its collections.
    """


@dataclass(frozen=True, kw_only=True)
class GraphNode:
    """
    A node of a causal graph, standing for one variable.
    """

    variable: Variable
    """
    The variable, named as a query's parameters name it.
    """

    level: NodeLevel
    """
    What the variable stands for.
    """

    collection: str | None = None
    """
    The name of the collection whose parts the variable is an attribute of, for a
    :attr:`NodeLevel.PART_ATTRIBUTE` node.
    """

    @property
    def name(self) -> str:
        """
        :return: The name of the node's variable.
        """
        return self.variable.name

    def __lt__(self, other: GraphNode) -> bool:
        """
        Order nodes by name, wherever an order is needed.
        """
        return self.name < other.name

    def variable_of_part(self, *, index: int) -> Variable:
        """
        :param index: The position of one part in the collection.
        :return: The variable of that part's copy of the attribute, named
            ``Class.collection[index].attribute`` after the node's
            ``Class.collection.attribute``.
        :raises NotAPartAttribute: If the node is not an attribute of a collection's
            parts.
        """
        if self.level is not NodeLevel.PART_ATTRIBUTE:
            raise NotAPartAttribute(node=self)
        return replace(
            self.variable,
            name=f"{self._part_variable_name_start}{index}{self._part_variable_name_end}",
        )

    def part_index_of(self, *, variable_name: str) -> int | None:
        """
        :param variable_name: The name of a query's variable.
        :return: The position of the part whose copy of the attribute the variable is,
            the inverse of :meth:`variable_of_part`; ``None`` if it is no such copy.
        """
        if self.level is not NodeLevel.PART_ATTRIBUTE:
            return None
        start, end = self._part_variable_name_start, self._part_variable_name_end
        if not (variable_name.startswith(start) and variable_name.endswith(end)):
            return None
        index = variable_name[len(start) : len(variable_name) - len(end)]
        return int(index) if index.isdigit() else None

    @property
    def _part_variable_name_start(self) -> str:
        """
        :return: What a part's copy of the attribute is named before the part's
            position, ``Class.collection[``.
        """
        return self.name.split(f".{self.collection}.", 1)[0] + f".{self.collection}["

    @property
    def _part_variable_name_end(self) -> str:
        """
        :return: What a part's copy of the attribute is named after the part's
            position, ``].attribute``.
        """
        return "]." + self.name.split(f".{self.collection}.", 1)[1]


@dataclass(frozen=True, kw_only=True)
class GraphEdge:
    """
    An edge between two nodes, with what it shows at each end.
    """

    first: GraphNode
    """
    The node at one end.
    """

    second: GraphNode
    """
    The node at the other end.
    """

    mark_at_first: EdgeMark
    """
    What the edge shows at :attr:`first`.
    """

    mark_at_second: EdgeMark
    """
    What the edge shows at :attr:`second`.
    """

    @classmethod
    def directed_edge(cls, *, parent: GraphNode, child: GraphNode) -> GraphEdge:
        """
        :param parent: The cause.
        :param child: What it causes.
        :return: The edge ``parent → child``.
        """
        return cls(
            first=parent,
            second=child,
            mark_at_first=EdgeMark.TAIL,
            mark_at_second=EdgeMark.ARROW,
        )

    @classmethod
    def undirected_edge(cls, *, first: GraphNode, second: GraphNode) -> GraphEdge:
        """
        :param first: The node at one end.
        :param second: The node at the other end.
        :return: The edge ``first — second``, whose direction the data leaves open.
        """
        return cls(
            first=first,
            second=second,
            mark_at_first=EdgeMark.TAIL,
            mark_at_second=EdgeMark.TAIL,
        )

    @classmethod
    def bidirected_edge(cls, *, first: GraphNode, second: GraphNode) -> GraphEdge:
        """
        :param first: The node at one end.
        :param second: The node at the other end.
        :return: The edge ``first ↔ second``: neither causes the other, and a hidden
            variable causes both.
        """
        return cls(
            first=first,
            second=second,
            mark_at_first=EdgeMark.ARROW,
            mark_at_second=EdgeMark.ARROW,
        )

    @classmethod
    def partially_directed_edge(
        cls, *, circle_end: GraphNode, arrow_end: GraphNode
    ) -> GraphEdge:
        """
        :param circle_end: The node that may or may not cause the other.
        :param arrow_end: The node that does not cause the other.
        :return: The edge ``circle_end o→ arrow_end``.
        """
        return cls(
            first=circle_end,
            second=arrow_end,
            mark_at_first=EdgeMark.CIRCLE,
            mark_at_second=EdgeMark.ARROW,
        )

    @classmethod
    def nondirected_edge(cls, *, first: GraphNode, second: GraphNode) -> GraphEdge:
        """
        :param first: The node at one end.
        :param second: The node at the other end.
        :return: The edge ``first o–o second``, about which the data settles nothing.
        """
        return cls(
            first=first,
            second=second,
            mark_at_first=EdgeMark.CIRCLE,
            mark_at_second=EdgeMark.CIRCLE,
        )

    @property
    def is_directed(self) -> bool:
        """
        :return: Whether the edge shows a tail at one end and an arrow at the other.
        """
        return {self.mark_at_first, self.mark_at_second} == {
            EdgeMark.TAIL,
            EdgeMark.ARROW,
        }

    @property
    def is_undirected(self) -> bool:
        """
        :return: Whether the edge shows a tail at both ends.
        """
        return self.mark_at_first is self.mark_at_second is EdgeMark.TAIL

    @property
    def is_bidirected(self) -> bool:
        """
        :return: Whether the edge shows an arrow at both ends.
        """
        return self.mark_at_first is self.mark_at_second is EdgeMark.ARROW

    @property
    def is_partially_directed(self) -> bool:
        """
        :return: Whether the edge shows a circle at one end and an arrow at the other.
        """
        return {self.mark_at_first, self.mark_at_second} == {
            EdgeMark.CIRCLE,
            EdgeMark.ARROW,
        }

    @property
    def is_nondirected(self) -> bool:
        """
        :return: Whether the edge shows a circle at both ends.
        """
        return self.mark_at_first is self.mark_at_second is EdgeMark.CIRCLE

    @property
    def implies_selection_bias(self) -> bool:
        """
        :return: Whether, read as an edge of an ancestral graph, the edge says the rows
            were selected by a variable both ends cause: a tail at one end and no arrow
            at the other.
        """
        marks = {self.mark_at_first, self.mark_at_second}
        return EdgeMark.TAIL in marks and EdgeMark.ARROW not in marks

    @property
    def parent(self) -> GraphNode:
        """
        :return: The node at the tail of a directed edge.
        :raises NotADirectedEdge: If the edge is not directed.
        """
        if not self.is_directed:
            raise NotADirectedEdge(edge=self)
        return self.first if self.mark_at_first is EdgeMark.TAIL else self.second

    @property
    def child(self) -> GraphNode:
        """
        :return: The node at the arrow of a directed edge.
        :raises NotADirectedEdge: If the edge is not directed.
        """
        if not self.is_directed:
            raise NotADirectedEdge(edge=self)
        return self.second if self.mark_at_first is EdgeMark.TAIL else self.first

    def mark_at(self, *, node: GraphNode) -> EdgeMark:
        """
        :param node: One end of the edge.
        :return: What the edge shows at that end.
        :raises NotAnEndOfTheEdge: If the node is neither end.
        """
        if node == self.first:
            return self.mark_at_first
        if node == self.second:
            return self.mark_at_second
        raise NotAnEndOfTheEdge(node=node, edge=self)

    def other_end(self, *, node: GraphNode) -> GraphNode:
        """
        :param node: One end of the edge.
        :return: The node at the other end.
        :raises NotAnEndOfTheEdge: If the node is neither end.
        """
        if node == self.first:
            return self.second
        if node == self.second:
            return self.first
        raise NotAnEndOfTheEdge(node=node, edge=self)

    def __str__(self) -> str:
        """
        :return: The edge drawn between its nodes' names, such as ``V o-> X``.
        """
        return (
            f"{self.first.name} {self.mark_at_first.symbol_at_start}-"
            f"{self.mark_at_second.symbol_at_end} {self.second.name}"
        )


# %% the directed acyclic graphs a causal graph stands for


@dataclass(frozen=True, kw_only=True)
class ColliderPatternInCausalGraph:
    """
    Two nodes that both cause a third: ``first_parent → child ← second_parent``.
    """

    first_parent: GraphNode
    """
    The parent whose name sorts first.
    """

    child: GraphNode
    """
    The node both parents cause.
    """

    second_parent: GraphNode
    """
    The other parent.
    """


@dataclass(frozen=True, kw_only=True)
class HiddenCommonCause:
    """
    A hidden variable that causes the two ends of a bidirected edge and nothing else.
    """

    edge: GraphEdge
    """
    The bidirected edge it stands for.
    """


@dataclass(eq=False, kw_only=True)
class MemberGraph(DirectedAcyclicGraph[GraphNode | HiddenCommonCause]):
    """
    One of the directed acyclic graphs a causal graph stands for, over its nodes and the
    hidden common causes it adds.
    """

    def copy(self) -> MemberGraph:
        """
        :return: A graph with the same nodes and edges, changed independently of this
            one.
        """
        return MemberGraph(graph=self.graph.copy(), indices=dict(self.indices))

    def without_edges(
        self, *, edges: Iterable[tuple[GraphNode, GraphNode]]
    ) -> MemberGraph:
        """
        :param edges: Edges of the graph, each as its parent and its child.
        :return: A copy of the graph without them.
        """
        result = self.copy()
        for parent, child in edges:
            result.graph.remove_edge(
                self.index_of(node=parent), self.index_of(node=child)
            )
        return result


@dataclass(frozen=True, kw_only=True)
class NodeReference:
    """
    A graph node as a query's variable refers to it: a part attribute's template node
    together with the position of the part the variable is a copy for.
    """

    node: GraphNode
    """
    The node.
    """

    part_index: int | None = None
    """
    The position of the part, for a part attribute's node; ``None`` otherwise.
    """

    @property
    def variable(self) -> Variable:
        """
        :return: The variable the reference stands for.
        """
        if self.part_index is None:
            return self.node.variable
        return self.node.variable_of_part(index=self.part_index)


# %% the graph


class CausalGraphJSONKey(StrEnum):
    """
    The keys of an edge-marked graph's JSON dict.
    """

    NODES = "nodes"
    """
    The nodes, in the graph's order.
    """

    EDGES = "edges"
    """
    The edges, in the graph's order.
    """


@dataclass(eq=False, kw_only=True)
class EdgeMarkedGraph(Graph[GraphNode], SubclassJSONSerializer, ABC):
    """
    A graph over the variables of a model whose edges show at each end what the data
    settles about that end; a subclass says what the marks mean.
    """

    @classmethod
    def from_edges(
        cls, *, nodes: Iterable[GraphNode], edges: Iterable[GraphEdge]
    ) -> Self:
        """
        :param nodes: The nodes, one per variable.
        :param edges: The edges between them, at most one between two nodes.
        :return: The graph.
        :raises UnknownGraphNode: If an edge joins a node that is not among the nodes.
        """
        graph = cls()
        graph.add_nodes_and_edges(nodes=nodes, edges=edges)
        return graph

    def add_nodes_and_edges(
        self, *, nodes: Iterable[GraphNode], edges: Iterable[GraphEdge]
    ) -> None:
        """
        :param nodes: Nodes to add.
        :param edges: Edges to add between the graph's nodes and those.
        :raises UnknownGraphNode: If an edge joins a node the graph then lacks.
        """
        self.add_nodes_from(nodes=nodes)
        for edge in edges:
            self.add_edge(edge=edge)

    @classproperty
    def is_closed_under_union(cls) -> bool:
        """
        :return: Whether the edges of graphs of this kind, learned from tables over
            overlapping variables, together form a graph of this kind again.
        """
        return True

    def add_edge(self, *, edge: GraphEdge) -> None:
        """
        :param edge: An edge between two of the graph's nodes.
        :raises UnknownGraphNode: If the graph lacks one of them.
        """
        for node in (edge.first, edge.second):
            if node not in self.indices:
                raise UnknownGraphNode(name=node.name, known_names=self.node_names)
        self.graph.add_edge(
            self.index_of(node=edge.first), self.index_of(node=edge.second), edge
        )

    def edges(self) -> list[GraphEdge]:
        """
        :return: The edges, in the order they were added.
        """
        return self.graph.edges()

    def node(self, *, name: str) -> GraphNode:
        """
        :param name: The name of a node's variable.
        :return: The node.
        :raises UnknownGraphNode: If the graph has no such node.
        """
        for node in self.nodes():
            if node.name == name:
                return node
        raise UnknownGraphNode(name=name, known_names=self.node_names)

    def reference_of(self, *, variable_name: str) -> NodeReference | None:
        """
        :param variable_name: The name of a query's variable.
        :return: The node the variable stands for, with the part's position for one
            part's copy of a part attribute; ``None`` if the graph has no node for it.
        """
        for node in self.nodes():
            if node.name == variable_name:
                return NodeReference(node=node)
            part_index = node.part_index_of(variable_name=variable_name)
            if part_index is not None:
                return NodeReference(node=node, part_index=part_index)
        return None

    @property
    def node_names(self) -> list[str]:
        """
        :return: The names of the nodes, in the graph's order.
        """
        return [node.name for node in self.nodes()]

    def to_json(self, **kwargs: Any) -> dict[str, Any]:
        """
        Extends :meth:`DataclassJSONSerializer.to_json` with the nodes and the edges.
        """
        return {
            **DataclassJSONSerializer.to_json(instance=self, **kwargs),
            CausalGraphJSONKey.NODES: to_json(self.nodes(), **kwargs),
            CausalGraphJSONKey.EDGES: to_json(self.edges(), **kwargs),
        }

    @classmethod
    def _from_json(cls, *, data: dict[str, Any], **kwargs: Any) -> Self:
        """
        :return: The graph :meth:`DataclassJSONSerializer.from_json` reads, over the
            nodes and the edges in *data*.
        """
        graph = DataclassJSONSerializer.from_json(data=data, clazz=cls, **kwargs)
        graph.add_nodes_and_edges(
            nodes=from_json(data[CausalGraphJSONKey.NODES], **kwargs),
            edges=from_json(data[CausalGraphJSONKey.EDGES], **kwargs),
        )
        return graph

    def edge_between(self, *, first: GraphNode, second: GraphNode) -> GraphEdge | None:
        """
        :param first: A node.
        :param second: Another node.
        :return: The edge between them, or ``None`` if they are not adjacent.
        """
        for edge in self.edges():
            if {edge.first, edge.second} == {first, second}:
                return edge
        return None

    def adjacent(self, *, first: GraphNode, second: GraphNode) -> bool:
        """
        :param first: A node.
        :param second: Another node.
        :return: Whether an edge joins them.
        """
        return self.edge_between(first=first, second=second) is not None

    def induced_subgraph(self, *, names: list[str]) -> Self:
        """
        :param names: Names of nodes of the graph.
        :return: The graph over those nodes, in that order, with the edges between them.
        :raises UnknownGraphNode: If a name is not a node's.
        """
        kept = set(names)
        return type(self).from_edges(
            nodes=[self.node(name=name) for name in names],
            edges=[
                edge
                for edge in self.edges()
                if {edge.first.name, edge.second.name} <= kept
            ],
        )

    def edges_at(self, *, node: GraphNode) -> list[GraphEdge]:
        """
        :param node: A node of the graph.
        :return: The edges with the node at one end.
        """
        index = self.index_of(node=node)
        return [edge for _, _, edge in self.graph.in_edges(index)] + [
            edge for _, _, edge in self.graph.out_edges(index)
        ]

    @cached_property
    def directed_part(self) -> MemberGraph:
        """
        :return: The graph's nodes and its directed edges, each from its parent to its
            child.
        """
        directed = MemberGraph()
        directed.add_nodes_from(nodes=self.nodes())
        directed.add_edges_from(
            edges=(
                (edge.parent, edge.child) for edge in self.edges() if edge.is_directed
            )
        )
        return directed

    def to_causal_learn_graph(self) -> GeneralGraph:
        """
        :return: The same graph as causal-learn holds it, its nodes named as here and in
            the same order.
        """
        node_of = {name: CausalLearnNode(name) for name in self.node_names}
        translated = GeneralGraph(list(node_of.values()))
        for edge in self.edges():
            translated.add_edge(
                CausalLearnEdge(
                    node_of[edge.first.name],
                    node_of[edge.second.name],
                    Endpoint[edge.mark_at_first.name],
                    Endpoint[edge.mark_at_second.name],
                )
            )
        return translated

    @abstractmethod
    def possible_ancestors(self, *, node: GraphNode) -> set[GraphNode]:
        """
        :param node: A node of the graph.
        :return: The nodes, other than itself, that may cause it as far as the graph
            settles.
        """


MarkedGraphType = TypeVar("MarkedGraphType", bound=EdgeMarkedGraph)


@dataclass(eq=False, kw_only=True)
class GraphWithMembers(EdgeMarkedGraph, ABC):
    """
    A graph that stands for a list of directed acyclic graphs, its member graphs; a
    subclass says which.
    """

    maximum_member_graphs: int = 1000
    """
    How many directed acyclic graphs the graph may stand for and still have them
    listed.
    """

    def possible_ancestors(self, *, node: GraphNode) -> set[GraphNode]:
        """
        :return: The nodes of the graph with a directed path to it in at least one
            member graph.
        """
        nodes = set(self.nodes())
        return {
            ancestor
            for member in self.member_graphs()
            for ancestor in member.ancestors(node=node)
            if ancestor in nodes
        }

    def member_graphs(self) -> list[MemberGraph]:
        """
        :return: Every directed acyclic graph the graph stands for.
        :raises EquivalenceClassTooLarge: If the graph stands for more than
            :attr:`maximum_member_graphs` directed acyclic graphs.
        :raises ProbabilisticModelException: The exception
            :meth:`explain_missing_member_graphs` gives, if it stands for none.
        """
        if self.has_too_many_member_graphs:
            raise EquivalenceClassTooLarge(
                maximum_member_graphs=self.maximum_member_graphs
            )
        if not self.has_member_graphs:
            raise self.explain_missing_member_graphs()
        return self._member_graphs

    @property
    def has_member_graphs(self) -> bool:
        """
        :return: Whether the graph stands for at least one directed acyclic graph. A
            graph learned from a finite sample may stand for none, for instance when its
            directed edges already form a cycle.
        """
        return bool(self._member_graphs)

    @property
    def has_too_many_member_graphs(self) -> bool:
        """
        :return: Whether the graph stands for more than :attr:`maximum_member_graphs`
            directed acyclic graphs, too many to list.
        """
        return len(self._member_graphs) > self.maximum_member_graphs

    @property
    @abstractmethod
    def _member_graphs(self) -> list[MemberGraph]:
        """
        :return: The member graphs, each listed once, up to one more than
            :attr:`maximum_member_graphs` of them; none if the graph stands for none.
        """

    @abstractmethod
    def explain_missing_member_graphs(self) -> ProbabilisticModelException:
        """
        :return: The exception that says why the graph stands for no directed acyclic
            graph.
        """


@dataclass(eq=False, kw_only=True)
class CausalGraph(GraphWithMembers):
    """
    A causal graph: a directed acyclic graph, or the equivalence class of those the data
    cannot tell apart, whose undirected edges any of them may orient either way.
    """

    def unshielded_colliders(self) -> set[ColliderPatternInCausalGraph]:
        """
        :return: Every collider among the directed edges whose two parents are not
            adjacent.
        """
        directed = MemberGraph()
        directed.add_nodes_from(nodes=self.nodes())
        directed.add_edges_from(
            edges=(
                (edge.parent, edge.child) for edge in self.edges() if edge.is_directed
            )
        )
        return self.colliders_of(directed=directed)

    def colliders_of(
        self, *, directed: MemberGraph
    ) -> set[ColliderPatternInCausalGraph]:
        """
        :param directed: Directed edges over the graph's nodes.
        :return: Every collider among the directed edges whose two parents are not
            :meth:`adjacent` in this graph.
        """
        return {
            ColliderPatternInCausalGraph(
                first_parent=first_parent, child=child, second_parent=second_parent
            )
            for child in directed.nodes()
            for first_parent, second_parent in itertools.combinations(
                sorted(directed.predecessors(node=child)), 2
            )
            if not self.adjacent(first=first_parent, second=second_parent)
        }

    def explain_missing_member_graphs(self) -> InconsistentGraph:
        return InconsistentGraph(
            undirected_edge_count=len(
                [edge for edge in self.edges() if edge.is_undirected]
            )
        )

    @cached_property
    def _member_graphs(self) -> list[MemberGraph]:
        """
        :return: The member graphs, as :meth:`GraphWithMembers._member_graphs` lists
            them: each orientation of the undirected edges that is acyclic and has
            exactly the graph's unshielded colliders.
        """
        undirected = self.undirected_edges_in_connected_order()
        directed = MemberGraph()
        directed.add_nodes_from(nodes=self.nodes())
        directed.add_edges_from(
            edges=(
                (edge.parent, edge.child) for edge in self.edges() if edge.is_directed
            )
        )
        if not directed.is_acyclic:
            return []
        if not undirected:
            return [directed]
        colliders = self.unshielded_colliders()
        members = []
        partial_orientations = [directed]
        while partial_orientations:
            partial = partial_orientations.pop()
            oriented_count = len(partial.edges()) - len(directed.edges())
            if oriented_count == len(undirected):
                members.append(partial)
                if len(members) > self.maximum_member_graphs:
                    return members
                continue
            edge = undirected[oriented_count]
            for parent, child in ((edge.second, edge.first), (edge.first, edge.second)):
                extended = partial.copy()
                extended.add_edge(parent=parent, child=child)
                if (
                    extended.is_acyclic
                    and self.colliders_of(directed=extended) == colliders
                ):
                    partial_orientations.append(extended)
        return members

    def undirected_edges_in_connected_order(self) -> list[GraphEdge]:
        """
        :return: The undirected edges, each sharing a node with an earlier one where
            any of the rest does.
        """
        remaining = [edge for edge in self.edges() if edge.is_undirected]
        ordered, reached = [], set()
        while remaining:
            edge = next(
                (edge for edge in remaining if {edge.first, edge.second} & reached),
                remaining[0],
            )
            remaining.remove(edge)
            ordered.append(edge)
            reached |= {edge.first, edge.second}
        return ordered
