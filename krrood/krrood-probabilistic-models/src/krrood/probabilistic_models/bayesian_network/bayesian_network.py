"""
Bayesian networks whose nodes are conditional probability tables or conditional
circuits.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import rustworkx as rx
from matplotlib import pyplot as plt
from krrood.random_events.variable import HasVariables, Symbolic, Variable
from typing_extensions import Any, Self

from krrood.probabilistic_models.graph import DirectedAcyclicGraph
from krrood.probabilistic_models.distributions.distributions import SymbolicDistribution
from krrood.probabilistic_models.distributions.helper import make_dirac
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    ProbabilisticCircuit,
    ProductUnit,
    SumUnit,
    leaf,
)


@dataclass(kw_only=True)
class Node(HasVariables):
    """
    A node in the bayesian network These distributions do not inherit from probabilistic
    models, since inference in Bayesian Networks is intractable.

    For inference, convert the bayesian network to a probabilistic circuit.
    """

    bayesian_network: BayesianNetwork | None = field(
        kw_only=True, repr=False, default=None
    )
    """
    The bayesian network this node is part of.
    """

    index: int | None = field(kw_only=True, default=None, repr=False)
    """
    The index of the node in the graph of its circuit.
    """

    product_units: dict[int, ProductUnit] = field(
        init=False, default_factory=dict, repr=False
    )
    """
    The product unit of every value of the variable, by the position of the value in the
    domain of the variable.

    Only needed during conversion to probabilistic circuits.
    """

    def __post_init__(self):
        """
        Add this node to its network, if it names one.
        """
        if self.bayesian_network is not None:
            self.bayesian_network.add_node(node=self)

    def __hash__(self):
        if self.bayesian_network is not None and self.index is not None:
            return hash((self.index, id(self.bayesian_network)))
        else:
            return id(self)

    @property
    def parent(self) -> Node:
        """
        :return: The parent of this node in its tree.
        """
        return self.bayesian_network.predecessors(node=self)[0]

    @property
    def variables(self) -> tuple[Variable, ...]:
        raise NotImplementedError

    def add_units(self, *, result: ProbabilisticCircuit) -> None:
        """
        Add this node to the probabilistic circuit.

        This also creates all the edges implied by this node.

        :param result: The probabilistic circuit to add the nodes to.
        """
        raise NotImplementedError


@dataclass(kw_only=True)
class BayesianNetwork(DirectedAcyclicGraph[Node]):
    """
    Class for Bayesian Networks that are rooted, tree shaped and have univariate inner
    nodes.

    This class does not inherit from ProbabilisticModel since it cannot perform
    inference. Bayesian Networks can be converted to a probabilistic circuit which can
    perform inference.
    """

    @property
    def leaves(self) -> list[Node]:
        """
        :return: The nodes without successors.
        """
        return [node for node in self.nodes() if len(self.successors(node=node)) == 0]

    def is_valid(self) -> bool:
        """
        Check if this graph is:

        - acyclic
        - connected

        :return: True if the graph is valid, False otherwise.
        """
        return (
            rx.is_connected(self.graph)
            and (len(self.edges()) == (len(self.nodes()) - 1))
            and self.root
        )

    def add_node(self, *, node: Node) -> None:
        """
        Add a node to this network.

        A node already in this network is left as it is.

        :param node: The node.
        :raises NotImplementedError: If the node belongs to another network.
        """
        if node.bayesian_network is self and node.index is not None:
            return
        elif node.bayesian_network is not None and node.bayesian_network is not self:
            raise NotImplementedError(
                "Cannot add a node that already belongs to another bayesian network."
            )

        node.index = self.graph.add_node(node)

        # write self as the nodes bn
        node.bayesian_network = self
        self.indices[node] = node.index

    def in_edges(self, *, node: Node) -> list[tuple[Node, Node, float | None]]:
        """
        :param node: A node of this network.
        :return: Parent, node and edge data of every edge that ends at the node.
        """
        return [
            (
                self.graph.get_node_data(parent_index),
                node,
                edge_data,
            )
            for parent_index, _, edge_data in self.graph.in_edges(node.index)
        ]

    @property
    def root(self) -> Root:
        """
        The root of the circuit is the node with in-degree 0.

        This is the output node, that will perform the final computation.

        :return: The root of the circuit.
        """
        possible_roots = [
            node for node in self.nodes() if self.in_degree(node=node) == 0
        ]
        if len(possible_roots) == 1:
            if not isinstance(possible_roots[0], Root):
                raise ValueError("The root is not an instance of Root.")
            return possible_roots[0]
        elif len(possible_roots) > 1:
            raise ValueError(
                f"More than one root found. Possible roots are {possible_roots}"
            )
        else:
            raise ValueError(f"No root found.")

    def __eq__(self, other: Self):
        raise NotImplementedError

    def __repr__(self):
        return f"{self.__class__.__name__} with {len(self.nodes())} nodes and {len(self.edges())} edges"

    def to_probabilistic_circuit(self) -> ProbabilisticCircuit:
        """
        Convert the bayesian network to a probabilistic circuit.

        :return: The probabilistic circuit.
        """
        result = ProbabilisticCircuit()

        for node in rx.topological_sort(self.graph):
            node = self.graph[node]
            node.add_units(result=result)

        result.remove_unreachable_nodes(root=self.root.root)
        result.simplify()

        return result

    def plot(self):
        import rustworkx.visualization

        rustworkx.visualization.mpl_draw(
            self.graph,
            with_labels=True,
            labels=lambda node: ", ".join(v.name for v in node.variables),
        )
        plt.show()


@dataclass(kw_only=True)
class Root(Node):
    """
    A node without a parent, with an unconditional distribution.
    """

    distribution: SymbolicDistribution

    root: SumUnit | None = field(init=False, repr=False, default=None)
    """
    The root of the circuit that is generated by the add_units method.
    """

    __hash__ = Node.__hash__

    @property
    def variable(self) -> Symbolic:
        return self.distribution.variable

    @property
    def variables(self) -> tuple[Variable, ...]:
        return self.distribution.variables

    def add_units(self, *, result: ProbabilisticCircuit) -> None:
        """
        See :meth:`Node.add_units`.

        The root becomes a sum unit over one product unit per value of its variable.

        :param result: The circuit to add the units to.
        """
        self.root = SumUnit(probabilistic_circuit=result)
        all_elements = self.variable.domain.all_elements
        for value, probability in self.distribution.probabilities.items():
            prod = ProductUnit(probabilistic_circuit=result)
            distribution = leaf(
                make_dirac(
                    self.variable,
                    all_elements[value],
                ),
                result,
            )
            self.root.add_subcircuit(
                subcircuit=prod,
                log_weight=np.log(probability),
            )
            prod.add_subcircuit(subcircuit=distribution)
            self.product_units[value] = prod


@dataclass(kw_only=True)
class ConditionalProbabilityTable(Node):
    """
    Conditional probability distribution for Bayesian Network nodes given their parents.

    The parent in this case must be exactly one node.
    """

    conditional_probability_distributions: dict[int, SymbolicDistribution] = field(
        default_factory=dict
    )
    """
    The distribution of this node under every value of the parent, by the position of
    that value in the domain of the parent's variable.
    """

    __hash__ = Node.__hash__

    @property
    def variable(self) -> Symbolic:
        return list(self.conditional_probability_distributions.values())[0].variable

    @property
    def variables(self) -> tuple[Variable, ...]:
        return (self.variable,)

    def __repr__(self):
        return f"P({self.variable.name}|{self.parent.variable.name})"

    def to_tabulate(self) -> list[list[str]]:
        """
        Tabulate the truncated probability table.

        :return: A table with the truncated probability table that can be printed using
            tabulate.
        """
        table = [[self.parent.variable.name, self.variable.name, repr(self)]]

        parent_elements = self.parent.variable.domain.all_elements
        own_elements = self.variable.domain.all_elements

        for (
            parent_index,
            distribution,
        ) in self.conditional_probability_distributions.items():
            for own_index, probability in distribution.probabilities.items():
                table.append(
                    [
                        str(parent_elements[parent_index]),
                        str(own_elements[own_index]),
                        str(probability),
                    ]
                )
        return table

    def add_units(self, *, result: ProbabilisticCircuit) -> None:
        """
        See :meth:`Node.add_units`.

        Every value of the parent gets the distribution of this node under that value.

        :param result: The circuit to add the units to.
        """
        for value in self.variable.domain:
            prod = ProductUnit(probabilistic_circuit=result)
            distribution = leaf(
                make_dirac(
                    self.variable,
                    value.element,
                ),
                result,
            )
            prod.add_subcircuit(subcircuit=distribution)
            self.product_units[value.element_index] = prod

        parent = self.parent

        for (
            key,
            conditional_distribution,
        ) in self.conditional_probability_distributions.items():
            sum_unit = SumUnit(probabilistic_circuit=result)
            parent.product_units[key].add_subcircuit(subcircuit=sum_unit)

            for value, probability in conditional_distribution.probabilities.items():
                sum_unit.add_subcircuit(
                    subcircuit=self.product_units[value], log_weight=np.log(probability)
                )


@dataclass(kw_only=True)
class ConditionalProbabilisticCircuit(Node):
    """
    Conditional probability distribution represented as Circuit for Bayesian Network
    nodes given their parents.
    """

    conditional_probability_distributions: dict[int, ProbabilisticCircuit] = field(
        default_factory=dict
    )
    """
    The circuit of this node under every value of the parent, by the position of that
    value in the domain of the parent's variable.
    """

    __hash__ = Node.__hash__

    @property
    def parent(self) -> ConditionalProbabilityTable:
        return super().parent

    @property
    def variables(self) -> tuple[Variable, ...]:
        return tuple(
            list(self.conditional_probability_distributions.values())[0].variables
        )

    def __repr__(self):
        return f"P({', '.join([v.name for v in self.variables])} | {self.parent.variable.name})"

    def add_units(self, *, result: ProbabilisticCircuit) -> None:
        """
        See :meth:`Node.add_units`.

        Every value of the parent gets the circuit of this node under that value.

        :param result: The circuit to add the units to.
        """
        parent = self.parent

        for (
            key,
            conditional_distribution,
        ) in self.conditional_probability_distributions.items():
            old_root = conditional_distribution.root
            node_remap = result.mount(other=old_root)
            root_in_result = node_remap[old_root.index]
            parent.product_units[key].add_subcircuit(subcircuit=root_in_result)
