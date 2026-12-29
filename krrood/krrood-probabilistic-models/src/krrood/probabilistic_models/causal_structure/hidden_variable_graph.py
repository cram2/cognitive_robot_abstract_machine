"""
A directed acyclic graph over recorded and hidden variables, the truth that the graphs a
learner gives over the recorded variables are derived from and compared with.
"""

from __future__ import annotations

import contextlib
import io
import itertools
from dataclasses import dataclass, field

from causallearn.graph.Dag import Dag
from causallearn.graph.GraphNode import GraphNode as CausalLearnNode
from causallearn.utils.DAG2PAG import dag2pag
from krrood.random_events.variable import Continuous

from krrood.probabilistic_models.causal_structure.ancestral_graph import AncestralGraph
from krrood.probabilistic_models.causal_structure.graph import (
    CausalGraph,
    EdgeMark,
    GraphEdge,
    GraphNode,
    MemberGraph,
    NodeLevel,
)
from krrood.probabilistic_models.causal_structure.mixed_graph import (
    AcyclicDirectedMixedGraph,
)

# %% the graph


@dataclass(kw_only=True)
class DirectedGraphWithHiddenNodes:
    """
    A directed acyclic graph over observed and hidden nodes, each node standing for a
    variable of its name.
    """

    directed: list[tuple[str, str]]
    """
    The edges, each as its parent and its child.
    """

    hidden: list[str] = field(default_factory=list)
    """
    The nodes the data does not record.
    """

    isolated: list[str] = field(default_factory=list)
    """
    Nodes no edge touches.
    """

    @staticmethod
    def node_named(*, name: str) -> GraphNode:
        """
        :param name: The name of a variable.
        :return: The example attribute node of a continuous variable of that name.
        """
        return GraphNode(
            variable=Continuous(name=name), level=NodeLevel.EXAMPLE_ATTRIBUTE
        )

    @property
    def names(self) -> list[str]:
        """
        :return: Every node's name, sorted.
        """
        return sorted(
            {name for edge in self.directed for name in edge} | set(self.isolated)
        )

    @property
    def observed_names(self) -> list[str]:
        """
        :return: The names of the recorded nodes, sorted.
        """
        return [name for name in self.names if name not in self.hidden]

    def causal_graph(self) -> CausalGraph:
        """
        :return: The graph itself, hidden nodes included, as a causal graph.
        """
        return CausalGraph.from_edges(
            nodes=[self.node_named(name=name) for name in self.names],
            edges=[
                GraphEdge.directed_edge(
                    parent=self.node_named(name=parent),
                    child=self.node_named(name=child),
                )
                for parent, child in self.directed
            ],
        )

    def maximal_ancestral_graph(self) -> AncestralGraph:
        """
        :return: The maximal ancestral graph over the observed nodes: two are adjacent
            if their observed ancestors do not d-separate them, and an edge shows a
            tail at a node that is an ancestor of the other end, an arrow otherwise.
        """
        [dag] = self.causal_graph().member_graphs()
        observed = [
            dag_node for dag_node in dag.nodes() if dag_node.name in self.observed_names
        ]
        edges = []
        for first, second in itertools.combinations(observed, 2):
            ancestors = (dag.ancestors(node=first) | dag.ancestors(node=second)) & set(
                observed
            )
            if dag.is_directionally_separated(
                first={first}, second={second}, given=ancestors - {first, second}
            ):
                continue
            edges.append(
                GraphEdge(
                    first=first,
                    second=second,
                    mark_at_first=EdgeMark.TAIL
                    if first in dag.ancestors(node=second)
                    else EdgeMark.ARROW,
                    mark_at_second=EdgeMark.TAIL
                    if second in dag.ancestors(node=first)
                    else EdgeMark.ARROW,
                )
            )
        return AncestralGraph.from_edges(nodes=observed, edges=edges)

    def latent_projection(self) -> AcyclicDirectedMixedGraph:
        """
        :return: The graph over the observed nodes with a directed edge where a directed
            path leads from one to the other through hidden nodes only, and a bidirected
            edge where a hidden node has such paths to both; a pair with both shows the
            bidirected edge, which leaves the direct edge open.
        """
        [dag] = self.causal_graph().member_graphs()
        observed = [
            dag_node for dag_node in dag.nodes() if dag_node.name in self.observed_names
        ]
        hidden = [dag_node for dag_node in dag.nodes() if dag_node.name in self.hidden]
        reached_from = {
            start: self.observed_reached_through_hidden(dag=dag, start=start)
            for start in observed + hidden
        }
        confounded = {
            frozenset(pair)
            for start in hidden
            for pair in itertools.combinations(reached_from[start], 2)
        }
        return AcyclicDirectedMixedGraph.from_edges(
            nodes=observed,
            edges=[
                GraphEdge.bidirected_edge(first=first, second=second)
                for first, second in (sorted(pair) for pair in confounded)
            ]
            + [
                GraphEdge.directed_edge(parent=parent, child=child)
                for parent in observed
                for child in reached_from[parent]
                if frozenset((parent, child)) not in confounded
            ],
        )

    def observed_reached_through_hidden(
        self, *, dag: MemberGraph, start: GraphNode
    ) -> set[GraphNode]:
        """
        :param dag: The graph as a member graph of its causal graph.
        :param start: A node of it.
        :return: The observed nodes a directed path from the node leads to through
            hidden nodes only.
        """
        reached, frontier = set(), list(dag.successors(node=start))
        visited = set(frontier)
        while frontier:
            node = frontier.pop()
            if node.name not in self.hidden:
                reached.add(node)
                continue
            for child in dag.successors(node=node):
                if child not in visited:
                    visited.add(child)
                    frontier.append(child)
        return reached

    def causal_learn_graph(self) -> Dag:
        """
        :return: The graph, hidden nodes included, as causal-learn holds a directed
            acyclic graph.
        """
        causal_learn_node_of = {name: CausalLearnNode(name) for name in self.names}
        dag = Dag(list(causal_learn_node_of.values()))
        for parent, child in self.directed:
            dag.add_directed_edge(
                causal_learn_node_of[parent], causal_learn_node_of[child]
            )
        return dag

    def partial_ancestral_graph(self) -> AncestralGraph:
        """
        :return: The partial ancestral graph over the observed nodes that causal-learn
            derives from the graph.
        """
        dag = self.causal_learn_graph()
        with contextlib.redirect_stdout(io.StringIO()):
            pag = dag2pag(dag, islatent=[dag.get_node(name) for name in self.hidden])
        return AncestralGraph.from_edges(
            nodes=[self.node_named(name=name) for name in self.observed_names],
            edges=[
                GraphEdge(
                    first=self.node_named(name=edge.get_node1().get_name()),
                    second=self.node_named(name=edge.get_node2().get_name()),
                    mark_at_first=EdgeMark[edge.get_endpoint1().name],
                    mark_at_second=EdgeMark[edge.get_endpoint2().name],
                )
                for edge in pag.get_graph_edges()
            ],
        )
