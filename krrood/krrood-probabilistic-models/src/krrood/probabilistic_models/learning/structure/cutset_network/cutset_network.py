"""
Cutset networks :cite:`rahman2014cutset`: OR trees that condition on one variable per
node, with a Chow-Liu tree :cite:`chow1968approximating` over the remaining variables at
every leaf; learned top down, pruned on validation rows, and mixed.
"""

from __future__ import annotations

# %% imports
import copy
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy.special import entr
from sortedcontainers import SortedSet

from krrood.probabilistic_models.learning.structure.hidden_chow_liu_tree.hidden_chow_liu_tree import (
    ChowLiuTree,
)
from krrood.probabilistic_models.learning.structure.mutual_information import (
    BinnedMutualInformation,
)
from krrood.probabilistic_models.learning.structure.variable_states import (
    StateDiscretization,
    VariableStates,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.base import (
    Layer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.edge_matrix import (
    SparseEntries,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.inner_layer_edge import (
    InnerLayerEdges,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.product_layer import (
    ProductLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.sum_layer import (
    SumLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    ComponentValues,
    ConditionalStateValues,
    HostSampleArray,
    HostSampleValues,
    SampleRows,
    SampleStateIndices,
    StateValues,
    VariableIndices,
    VariableValues,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.layered_probabilistic_circuit import (
    LayeredProbabilisticCircuit,
)
from krrood.probabilistic_models.seed_sequence import DependsOnSeedSequence


# %% weighted states of rows


@dataclass(kw_only=True)
class WeightedStates:
    """
    The state of every variable in some rows, and the weight every row counts with.
    """

    states: SampleStateIndices
    """
    The state of every variable in every row, one column per variable.
    """

    number_of_states: VariableValues
    """
    The number of states of every variable.
    """

    weights: HostSampleValues
    """
    The weight of every row.
    """

    @classmethod
    def from_states(
        cls,
        *,
        states: SampleStateIndices,
        number_of_states: VariableValues,
        weights: HostSampleValues | None = None,
    ) -> WeightedStates:
        """
        :param states: The state of every variable in every row.
        :param number_of_states: The number of states of every variable.
        :param weights: The weight of every row, one each if ``None``.
        :return: The weighted states.
        """
        return cls(
            states=np.asarray(states, dtype=np.int64),
            number_of_states=np.asarray(number_of_states, dtype=np.int64),
            weights=(
                np.ones(len(states))
                if weights is None
                else np.asarray(weights, dtype=np.float64)
            ),
        )

    @property
    def total_weight(self) -> float:
        """
        :return: The summed weight of the rows.
        """
        return float(self.weights.sum())

    def selected_rows(self, *, rows: SampleRows) -> WeightedStates:
        """
        :param rows: The indices of some rows.
        :return: The states and weights of those rows.
        """
        return WeightedStates(
            states=self.states[rows],
            number_of_states=self.number_of_states,
            weights=self.weights[rows],
        )

    def rows_by_state(self, *, column: int) -> list[SampleRows]:
        """
        :param column: The column of a variable.
        :return: The indices of the rows in every state of the variable, empty for a
            state no row is in.
        """
        values = self.states[:, column]
        return [
            np.flatnonzero(values == state)
            for state in range(int(self.number_of_states[column]))
        ]

    def state_weights(self, *, column: int) -> StateValues:
        """
        :param column: The column of a variable.
        :return: The summed weight of the rows in every state of the variable.
        """
        return np.bincount(
            self.states[:, column],
            weights=self.weights,
            minlength=int(self.number_of_states[column]),
        )

    def entropies(self, *, columns: VariableIndices) -> VariableValues:
        """
        :param columns: The columns of some variables.
        :return: The entropy in nats of the weighted frequencies of the states of every
            one of the variables, zero without weight.
        """
        if self.total_weight <= 0:
            return np.zeros(len(columns))
        most_states = int(self.number_of_states[columns].max())
        positions = self.states[:, columns] + most_states * np.arange(len(columns))
        state_weights = np.bincount(
            positions.ravel(),
            weights=np.repeat(self.weights, len(columns)),
            minlength=most_states * len(columns),
        ).reshape(len(columns), most_states)
        frequencies = state_weights / self.total_weight
        return entr(frequencies).sum(axis=1)

    def mean_entropy(self, *, columns: VariableIndices) -> float:
        """
        :param columns: The columns of some variables.
        :return: The entropy of the rows over the variables, approximated by the mean
            entropy of the variables (eq. 4 of :cite:`rahman2014cutset`).
        """
        return float(self.entropies(columns=columns).mean())

    def information_gains(
        self,
        *,
        columns: VariableIndices,
        mutual_information: BinnedMutualInformation,
    ) -> VariableValues:
        """
        :param columns: The columns of the variables of the rows.
        :param mutual_information: The estimator of the mutual information of the
            states.
        :return: The information gain of conditioning on every one of the variables: the
            mean entropy of the rows minus the expected mean entropy of the rows in one
            state of the variable (section 4.1 of :cite:`rahman2014cutset`), which is
            the mean mutual information of the variable with every variable.
        """
        if self.total_weight <= 0:
            return np.zeros(len(columns))
        pairwise = mutual_information.estimate_from_levels(
            levels=self.states[:, columns], row_counts=self.weights
        )
        # the mutual information of a variable with itself is its entropy
        return (pairwise.sum(axis=1) + self.entropies(columns=columns)) / len(columns)


# %% layers of the circuit


@dataclass(kw_only=True, eq=False)
class ConditionalVariable:
    """
    A variable of a cutset network, distributed over its states given every state of its
    parent, with the variables below it given each of its states.

    Variables are equal only to themselves.
    """

    column: int
    """
    The column of the variable.
    """

    log_weights: ConditionalStateValues
    """
    The logarithm of the probability of every state of the variable given every state of
    its parent, one row for a variable without parent.
    """

    children: list[list[ConditionedSum]]
    """
    The sums of the variables below the variable given each of its states.
    """

    height: int
    """
    The length of the longest path from the variable down to a variable without
    children.
    """

    @classmethod
    def from_children(
        cls,
        *,
        column: int,
        log_weights: ConditionalStateValues,
        children: list[list[ConditionedSum]],
    ) -> ConditionalVariable:
        """
        :param column: The column of the variable.
        :param log_weights: The logarithm of the probability of every state of the
            variable given every state of its parent.
        :param children: The sums of the variables below it given each of its states.
        :return: The variable, with its height above its children.
        """
        heights = [child.variable.height for sums in children for child in sums]
        return cls(
            column=column,
            log_weights=log_weights,
            children=children,
            height=1 + max(heights) if heights else 0,
        )


@dataclass(kw_only=True, frozen=True)
class ConditionedSum:
    """
    The distribution of a variable of a cutset network and the variables below it, given
    one state of the variable's parent.
    """

    variable: ConditionalVariable
    """
    The variable.
    """

    parent_state: int
    """
    The state of the parent, ``0`` for a variable without parent.
    """


@dataclass(kw_only=True)
class CircuitLayers:
    """
    The layers of the circuit of a cutset network: per height of its variables, a
    product layer whose nodes are the states of the variables, each the indicator of the
    state times the sums of the variables below it given that state, and a sum layer
    whose nodes are the variables given every state of their parents.
    """

    variable_states: list[VariableStates]
    """
    The states of every variable, one per column.
    """

    variables: list[ConditionalVariable] = field(default_factory=list)
    """
    The variables of the network, every one after those below it.
    """

    def add(self, *, variable: ConditionalVariable) -> ConditionedSum:
        """
        :param variable: A variable whose children were added before it.
        :return: Its sum given the first state of its parent.
        """
        self.variables.append(variable)
        return ConditionedSum(variable=variable, parent_state=0)

    def circuit(self, *, variables: SortedSet) -> LayeredProbabilisticCircuit:
        """
        :param variables: The variables of the network, one per column.
        :return: The circuit rooted at the sum of the variable added last, the root of
            the network.
        """
        input_layers = [
            states.leaf_layer(
                variable_index=column, states=np.arange(states.number_of_states)
            )
            for column, states in enumerate(self.variable_states)
        ]
        first_sums: dict[ConditionalVariable, int] = {}
        sum_layers: list[SumLayer] = []
        for height in range(self.variables[-1].height + 1):
            level = [
                variable for variable in self.variables if variable.height == height
            ]
            products = self.product_layer(
                level=level,
                input_layers=input_layers,
                sum_layers=sum_layers,
                first_sums=first_sums,
            )
            sum_layers.append(
                self.sum_layer(level=level, products=products, first_sums=first_sums)
            )
        return LayeredProbabilisticCircuit(
            variables=SortedSet(variables), root=sum_layers[-1]
        )

    @staticmethod
    def product_layer(
        *,
        level: list[ConditionalVariable],
        input_layers: list[Layer],
        sum_layers: list[SumLayer],
        first_sums: dict[ConditionalVariable, int],
    ) -> ProductLayer:
        """
        :param level: The variables of one height.
        :param input_layers: The indicators of the states of every column.
        :param sum_layers: The sum layers of the heights below.
        :param first_sums: The first node of every variable below in its sum layer.
        :return: The layer with a node per state of every variable of the level, in
            order, the indicator of the state times the sums below given it.
        """
        child_layers: list[Layer] = []
        index_of_child_layer: dict[int, int] = {}

        def child_layer_index(layer: Layer) -> int:
            """
            :param layer: A layer a product of the level multiplies.
            :return: Its index among the child layers.
            """
            if id(layer) not in index_of_child_layer:
                index_of_child_layer[id(layer)] = len(child_layers)
                child_layers.append(layer)
            return index_of_child_layer[id(layer)]

        nodes, child_layer_indices, child_nodes = [], [], []
        node = 0
        for variable in level:
            for state, children in enumerate(variable.children):
                nodes.append(node)
                child_layer_indices.append(
                    child_layer_index(input_layers[variable.column])
                )
                child_nodes.append(state)
                for child in children:
                    nodes.append(node)
                    child_layer_indices.append(
                        child_layer_index(sum_layers[child.variable.height])
                    )
                    child_nodes.append(first_sums[child.variable] + child.parent_state)
                node += 1
        return ProductLayer.from_edges(
            child_layers=child_layers,
            edges=InnerLayerEdges(
                nodes=np.array(nodes, dtype=np.int64),
                child_layer_indices=np.array(child_layer_indices, dtype=np.int64),
                child_nodes=np.array(child_nodes, dtype=np.int64),
            ),
            number_of_nodes=node,
        )

    @staticmethod
    def sum_layer(
        *,
        level: list[ConditionalVariable],
        products: ProductLayer,
        first_sums: dict[ConditionalVariable, int],
    ) -> SumLayer:
        """
        :param level: The variables of one height.
        :param products: Their product layer.
        :param first_sums: The first sum node of every variable, filled in for the level.
        :return: The layer with a node per variable of the level and state of its
            parent, the mixture of the variable's products weighted by its log weights.
        """
        rows, columns, log_weights = [], [], []
        first_sum, first_product = 0, 0
        for variable in level:
            first_sums[variable] = first_sum
            parent_states, states = variable.log_weights.shape
            weight_rows, weight_columns = np.indices((parent_states, states))
            rows.append(first_sum + weight_rows.ravel())
            columns.append(first_product + weight_columns.ravel())
            log_weights.append(variable.log_weights.ravel())
            first_sum += parent_states
            first_product += states
        return SumLayer.from_entries(
            child_layers=[products],
            log_weights=SparseEntries(
                data=np.concatenate(log_weights),
                rows=np.concatenate(rows),
                columns=np.concatenate(columns),
            ),
            number_of_nodes=first_sum,
        )


# %% nodes


@dataclass(kw_only=True, eq=False)
class CutsetNetworkNode(ABC):
    """
    A node of a cutset network, a distribution over the states of some variables.

    Nodes are equal only to themselves.
    """

    columns: VariableIndices
    """
    The columns of the variables the node is a distribution over.
    """

    @abstractmethod
    def add_variables(
        self, *, layers: CircuitLayers, child_sums: list[ConditionedSum]
    ) -> ConditionedSum:
        """
        :param layers: The layers of the circuit being built.
        :param child_sums: The sums of the node's children, in order.
        :return: The sum of the node, whose variables were added to the layers.
        """


@dataclass(kw_only=True, eq=False)
class ChowLiuLeaf(CutsetNetworkNode):
    """
    A Chow-Liu tree over the states of the variables of a leaf of the OR tree.
    """

    tree: ChowLiuTree
    """
    The tree, over the positions of the variables in :attr:`columns`.
    """

    log_probabilities: list[ConditionalStateValues]
    """
    The logarithm of the probability of every state of every variable of the tree given
    every state of its parent, shape (#states of the parent or 1 for the root, #states).
    """

    def log_likelihoods(self, *, states: SampleStateIndices) -> HostSampleValues:
        """
        :param states: The state of every variable of the network in some rows.
        :return: The log-probability of the states of the leaf's variables in every row.
        """
        local_states = states[:, self.columns]
        result = np.zeros(len(states))
        for position, parent in enumerate(self.tree.parents.tolist()):
            parent_states = 0 if parent < 0 else local_states[:, parent]
            result += self.log_probabilities[position][
                parent_states, local_states[:, position]
            ]
        return result

    def add_variables(
        self, *, layers: CircuitLayers, child_sums: list[ConditionedSum]
    ) -> ConditionedSum:
        """
        :param child_sums: Unused, since a leaf has no children.
        :return: The sum of the root of the tree, after the variables of the tree were
            added children first, each conditioned on its parent in the tree.
        """
        variables: dict[int, ConditionalVariable] = {}
        for position in self.tree.order[::-1].tolist():
            children = [
                variables[child]
                for child in np.flatnonzero(self.tree.parents == position).tolist()
            ]
            log_probabilities = self.log_probabilities[position]
            variables[position] = ConditionalVariable.from_children(
                column=int(self.columns[position]),
                log_weights=log_probabilities,
                children=[
                    [
                        ConditionedSum(variable=child, parent_state=state)
                        for child in children
                    ]
                    for state in range(log_probabilities.shape[1])
                ],
            )
            layers.add(variable=variables[position])
        return ConditionedSum(
            variable=variables[int(self.tree.order[0])], parent_state=0
        )


@dataclass(kw_only=True, eq=False)
class OrNode(CutsetNetworkNode):
    """
    A node of the OR tree that conditions on the state of one of its variables.
    """

    column: int
    """
    The column of the variable conditioned on.
    """

    log_weights: StateValues
    """
    The logarithm of the probability of every state of the variable.
    """

    children: list[CutsetNetworkNode] = field(default_factory=list)
    """
    The distribution of the other variables given every state of the variable.
    """

    def add_variables(
        self, *, layers: CircuitLayers, child_sums: list[ConditionedSum]
    ) -> ConditionedSum:
        """
        :return: The sum of the variable conditioned on, after it was added with the
            sum of the child given every one of its states below it.
        """
        return layers.add(
            variable=ConditionalVariable.from_children(
                column=self.column,
                log_weights=self.log_weights[None, :],
                children=[[child_sum] for child_sum in child_sums],
            )
        )


@dataclass(kw_only=True, frozen=True)
class ParentBranch:
    """
    The branch of an OR node that a node of a cutset network is the child in.
    """

    parent: OrNode
    """
    The OR node.
    """

    state: int
    """
    The state of the OR node's variable the branch is taken in.
    """

    def replace_child(self, *, replacement: CutsetNetworkNode) -> None:
        """
        :param replacement: The node that becomes the child in the branch.
        """
        self.parent.children[self.state] = replacement


@dataclass(kw_only=True, frozen=True)
class NodePlacement:
    """
    Where a node sits in a cutset network.
    """

    node: CutsetNetworkNode
    """
    The node.
    """

    branch: ParentBranch | None
    """
    The branch the node is the child in, ``None`` for the root.
    """


# %% cutset networks


@dataclass(kw_only=True)
class CutsetNetwork:
    """
    An OR tree over the states of variables with a Chow-Liu tree at every leaf.
    """

    variables: SortedSet
    """
    The variables, one per column of the rows.
    """

    variable_states: list[VariableStates]
    """
    The states of every variable, one per column.
    """

    root: CutsetNetworkNode
    """
    The root of the OR tree.
    """

    def placements(self) -> list[NodePlacement]:
        """
        :return: Every node of the network with its parent, parents before children.
        """
        result = []
        pending = [NodePlacement(node=self.root, branch=None)]
        while pending:
            placement = pending.pop()
            result.append(placement)
            if isinstance(placement.node, OrNode):
                pending.extend(
                    NodePlacement(
                        node=child,
                        branch=ParentBranch(parent=placement.node, state=state),
                    )
                    for state, child in enumerate(placement.node.children)
                )
        return result

    def rows_reaching_nodes(
        self, *, placements: list[NodePlacement], states: SampleStateIndices
    ) -> dict[CutsetNetworkNode, SampleRows]:
        """
        :param placements: The nodes of the network, parents before children.
        :param states: The state of every variable in some rows.
        :return: The indices of the rows that reach every node.
        """
        result = {self.root: np.arange(len(states))}
        for placement in placements:
            node = placement.node
            if not isinstance(node, OrNode):
                continue
            rows = result[node]
            values = states[rows, node.column]
            for state, child in enumerate(node.children):
                result[child] = rows[values == state]
        return result

    def states_of_rows(self, *, data: HostSampleArray) -> SampleStateIndices:
        """
        :param data: Rows encoded as the circuits read them.
        :return: The state of every value.
        :raises ValueOutsideDomainError: If no state holds a value.
        """
        return StateDiscretization().states_of_rows(
            variable_states=self.variable_states, data=data
        )

    def state_log_probabilities(self, *, data: HostSampleArray) -> HostSampleValues:
        """
        :param data: Rows encoded as the circuits read them.
        :return: The log-probability of the states of every row; the density of a
            continuous value within its interval is left out.
        """
        states = self.states_of_rows(data=data)
        placements = self.placements()
        rows_of_nodes = self.rows_reaching_nodes(placements=placements, states=states)
        result = np.zeros(len(states))
        for placement in placements:
            node = placement.node
            rows = rows_of_nodes[node]
            if isinstance(node, OrNode):
                result[rows] += node.log_weights[states[rows, node.column]]
                continue
            result[rows] += node.log_likelihoods(states=states[rows])
        return result

    def to_circuit(self) -> LayeredProbabilisticCircuit:
        """
        :return: The smooth and deterministic circuit of the network with numpy
            parameters.
        """
        layers = CircuitLayers(variable_states=self.variable_states)
        sums: dict[CutsetNetworkNode, ConditionedSum] = {}
        for placement in reversed(self.placements()):
            node = placement.node
            child_sums = (
                [sums.pop(child) for child in node.children]
                if isinstance(node, OrNode)
                else []
            )
            sums[node] = node.add_variables(layers=layers, child_sums=child_sums)
        return layers.circuit(variables=self.variables)


# %% learning


@dataclass(kw_only=True)
class ChowLiuLeafFitting:
    """
    Fits a Chow-Liu tree to the states of weighted rows.
    """

    pseudocount: float = 1.0
    """
    The count added to every state of a variable given every state of its parent.
    """

    mutual_information: BinnedMutualInformation = field(
        default_factory=BinnedMutualInformation
    )
    """
    The estimator of the mutual information of the states that the tree is spanned over.
    """

    def fit(self, *, states: WeightedStates, columns: VariableIndices) -> ChowLiuLeaf:
        """
        :param states: The weighted states of the rows.
        :param columns: The columns of the variables of the tree.
        :return: The Chow-Liu tree of the weighted states, with smoothed conditional
            probabilities.
        """
        local_states = states.states[:, columns]
        mutual_information = (
            self.mutual_information.estimate_from_levels(
                levels=local_states, row_counts=states.weights
            )
            if len(columns) > 1 and states.total_weight > 0
            else np.zeros((len(columns), len(columns)))
        )
        tree = ChowLiuTree.from_mutual_information(
            mutual_information=mutual_information
        )
        number_of_states = states.number_of_states[columns]
        log_probabilities = []
        for position, parent in enumerate(tree.parents.tolist()):
            parent_states = 1 if parent < 0 else int(number_of_states[parent])
            counts = np.full(
                (parent_states, int(number_of_states[position])), self.pseudocount
            )
            np.add.at(
                counts,
                (
                    0 if parent < 0 else local_states[:, parent],
                    local_states[:, position],
                ),
                states.weights,
            )
            log_probabilities.append(
                np.log(counts) - np.log(counts.sum(axis=1, keepdims=True))
            )
        return ChowLiuLeaf(
            columns=np.asarray(columns, dtype=np.int64),
            tree=tree,
            log_probabilities=log_probabilities,
        )


@dataclass(kw_only=True)
class CutsetNetworkLearning(StateDiscretization):
    """
    Learns a cutset network top down :cite:`rahman2014cutset`: rows are conditioned on
    the variable of the highest information gain until they weigh too little or their
    mean entropy is too small, and then fitted by a Chow-Liu tree.
    """

    minimum_rows_to_split: float = 10.0
    """
    The least weight of rows that are conditioned further.
    """

    minimum_mean_entropy: float = 0.01
    """
    The mean entropy of the variables at or below which rows are not conditioned
    further.
    """

    pseudocount: float = 1.0
    """
    The count added to every state of an OR node.
    """

    leaf_fitting: ChowLiuLeafFitting = field(default_factory=ChowLiuLeafFitting)
    """
    The fitting of the Chow-Liu trees at the leaves.
    """

    def learn(
        self,
        *,
        variables: SortedSet,
        data: HostSampleArray,
        row_weights: HostSampleValues | None = None,
    ) -> CutsetNetwork:
        """
        :param variables: The symbolic and continuous variables, one per column.
        :param data: The training rows, encoded as the circuits read them.
        :param row_weights: The weight of every row, one each if ``None``.
        :return: The learned cutset network.
        :raises UnsupportedStructureVariableError: If a variable is neither symbolic nor
            continuous.
        """
        variable_states = self.variable_states_of_training_rows(
            variables=variables, data=data
        )
        states = WeightedStates.from_states(
            states=self.states_of_rows(variable_states=variable_states, data=data),
            number_of_states=np.array(
                [states.number_of_states for states in variable_states]
            ),
            weights=row_weights,
        )
        root = self.node(states=states, columns=np.arange(len(variables)))
        # breadth first, so that the children of a node are learned in their order
        pending = deque([(root, states)])
        while pending:
            parent, parent_states = pending.popleft()
            if not isinstance(parent, OrNode):
                continue
            child_columns = parent.columns[parent.columns != parent.column]
            for rows in parent_states.rows_by_state(column=parent.column):
                child_states = parent_states.selected_rows(rows=rows)
                child = self.node(states=child_states, columns=child_columns)
                parent.children.append(child)
                pending.append((child, child_states))
        return CutsetNetwork(
            variables=SortedSet(variables), variable_states=variable_states, root=root
        )

    def node(
        self, *, states: WeightedStates, columns: VariableIndices
    ) -> CutsetNetworkNode:
        """
        :param states: The weighted states of the rows reaching the node.
        :param columns: The columns of the variables of the node.
        :return: A Chow-Liu tree of the rows if they are not conditioned further,
            otherwise an OR node without children yet on the variable of the highest
            information gain, whose weights are the smoothed frequencies of its states.
        """
        if self.is_leaf(states=states, columns=columns):
            return self.leaf_fitting.fit(states=states, columns=columns)
        column = int(
            columns[
                np.argmax(
                    states.information_gains(
                        columns=columns,
                        mutual_information=self.leaf_fitting.mutual_information,
                    )
                )
            ]
        )
        counts = states.state_weights(column=column) + self.pseudocount
        return OrNode(
            columns=columns,
            column=column,
            log_weights=np.log(counts) - np.log(counts.sum()),
        )

    def is_leaf(self, *, states: WeightedStates, columns: VariableIndices) -> bool:
        """
        :param states: The weighted states of the rows reaching a node.
        :param columns: The columns of the variables of the node.
        :return: Whether the rows are fitted by a Chow-Liu tree instead of conditioned.
        """
        return (
            len(columns) < 2
            or states.total_weight < self.minimum_rows_to_split
            or states.mean_entropy(columns=columns) <= self.minimum_mean_entropy
        )


# %% reduced error pruning


@dataclass(kw_only=True)
class ReducedErrorPruning:
    """
    Visits the OR nodes of a cutset network bottom up and replaces every one by the
    Chow-Liu tree of its training rows where that raises the log-likelihood of the
    validation rows reaching it (section 4.2 of :cite:`rahman2014cutset`).
    """

    leaf_fitting: ChowLiuLeafFitting = field(default_factory=ChowLiuLeafFitting)
    """
    The fitting of the Chow-Liu trees that replace OR nodes.
    """

    def prune(
        self,
        *,
        network: CutsetNetwork,
        data: HostSampleArray,
        validation_data: HostSampleArray,
        row_weights: HostSampleValues | None = None,
    ) -> CutsetNetwork:
        """
        :param network: The network, which is left unchanged.
        :param data: The rows the network was learned from.
        :param validation_data: The validation rows.
        :param row_weights: The weight of every training row, one each if ``None``.
        :return: The pruned copy of the network.
        """
        result = copy.deepcopy(network)
        states = WeightedStates.from_states(
            states=result.states_of_rows(data=data),
            number_of_states=np.array(
                [states.number_of_states for states in result.variable_states]
            ),
            weights=row_weights,
        )
        validation_states = result.states_of_rows(data=validation_data)
        placements = result.placements()
        training_rows = result.rows_reaching_nodes(
            placements=placements, states=states.states
        )
        validation_rows = result.rows_reaching_nodes(
            placements=placements, states=validation_states
        )
        log_likelihoods: dict[CutsetNetworkNode, float] = {}
        for placement in reversed(placements):
            node = placement.node
            rows = validation_rows[node]
            if isinstance(node, ChowLiuLeaf):
                log_likelihoods[node] = float(
                    node.log_likelihoods(states=validation_states[rows]).sum()
                )
                continue
            kept = float(
                node.log_weights[validation_states[rows, node.column]].sum()
            ) + sum(log_likelihoods.pop(child) for child in node.children)
            replacement = self.leaf_fitting.fit(
                states=states.selected_rows(rows=training_rows[node]),
                columns=node.columns,
            )
            replaced = float(
                replacement.log_likelihoods(states=validation_states[rows]).sum()
            )
            if replaced <= kept:
                log_likelihoods[node] = kept
                continue
            log_likelihoods[replacement] = replaced
            if placement.branch is None:
                result.root = replacement
                continue
            placement.branch.replace_child(replacement=replacement)
        return result


# %% mixtures


@dataclass(kw_only=True)
class WeightedCutsetNetworks:
    """
    The components of a mixture of cutset networks and their weights.
    """

    networks: list[CutsetNetwork]
    """
    The components.
    """

    log_weights: ComponentValues
    """
    The logarithm of the weight of every component.
    """


@dataclass(kw_only=True)
class MixtureOfCutsetNetworks(DependsOnSeedSequence):
    """
    The initial mixture of the expectation maximization of :cite:`rahman2014cutset`:

    every row is given random responsibilities of the components, and every component is
    learned from the rows weighted by its responsibilities.
    """

    number_of_components: int = 5
    """
    The number of cutset networks mixed.
    """

    learning: CutsetNetworkLearning = field(default_factory=CutsetNetworkLearning)
    """
    The learning of every component.
    """

    def learn_components(
        self, *, variables: SortedSet, data: HostSampleArray
    ) -> WeightedCutsetNetworks:
        """
        :param variables: The variables, one per column.
        :param data: The training rows, encoded as the circuits read them.
        :return: The components learned from the rows weighted by random
            responsibilities, each weighted by its mean responsibility.
        """
        responsibilities = self.seed_sequence.random_number_generator().dirichlet(
            np.ones(self.number_of_components), size=len(data)
        )
        return WeightedCutsetNetworks(
            networks=[
                self.learning.learn(
                    variables=variables, data=data, row_weights=component_weights
                )
                for component_weights in responsibilities.T
            ],
            log_weights=np.log(responsibilities.mean(axis=0)),
        )

    def build_circuit(
        self, *, variables: SortedSet, data: HostSampleArray
    ) -> LayeredProbabilisticCircuit:
        """
        :param variables: The variables, one per column.
        :param data: The training rows, encoded as the circuits read them.
        :return: The circuit of the mixture of the components, with numpy parameters.
        """
        components = self.learn_components(variables=variables, data=data)
        return LayeredProbabilisticCircuit.mixture_of(
            components=[network.to_circuit() for network in components.networks],
            log_weights=components.log_weights,
        )
