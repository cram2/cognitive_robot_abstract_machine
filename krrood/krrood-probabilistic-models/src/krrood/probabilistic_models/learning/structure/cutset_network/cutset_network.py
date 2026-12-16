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
import numpy.typing as npt
from sortedcontainers import SortedSet

from krrood.probabilistic_models.adapters.circuit_representations import (
    CircuitRepresentations,
)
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
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    ProbabilisticCircuit,
    ProductUnit,
    SumUnit,
    Unit,
    leaf,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    ConditionalStateValues,
    HostSampleValues,
    SampleRows,
    SampleStateIndices,
    StatePairValues,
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

    most_chunk_bytes: int = 2**27
    """
    The most memory the indicators of one chunk of rows take while their joint weights
    are summed.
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
            most_chunk_bytes=self.most_chunk_bytes,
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
        total = self.total_weight
        if total <= 0:
            return np.zeros(len(columns))
        return np.array(
            [
                total_entropy_of_counts(counts=self.state_weights(column=column))
                / total
                for column in columns.tolist()
            ]
        )

    def mean_entropy(self, *, columns: VariableIndices) -> float:
        """
        :param columns: The columns of some variables.
        :return: The entropy of the rows over the variables, approximated by the mean
            entropy of the variables (eq. 4 of :cite:`rahman2014cutset`).
        """
        return float(self.entropies(columns=columns).mean())

    def joint_weights(self, *, columns: VariableIndices) -> StatePairValues:
        """
        :param columns: The columns of some variables.
        :return: The summed weight of the rows in every pair of states of the variables,
            the states of all variables numbered one after the other; the diagonal holds
            the weight of every state.
        """
        number_of_states = self.number_of_states[columns]
        offsets = np.concatenate([[0], np.cumsum(number_of_states)[:-1]])
        total_states = int(number_of_states.sum())
        result = np.zeros((total_states, total_states))
        # two float32 arrays of a chunk's indicators, plain and weighted, are alive at once
        rows_per_chunk = max(1, self.most_chunk_bytes // (8 * total_states))
        for start in range(0, len(self.states), rows_per_chunk):
            chunk = self.states[start : start + rows_per_chunk][:, columns]
            indicators = np.zeros((len(chunk), total_states), dtype=np.float32)
            indicators[np.arange(len(chunk))[:, None], chunk + offsets] = 1.0
            weighted = indicators * self.weights[
                start : start + len(chunk), None
            ].astype(np.float32)
            result += weighted.T @ indicators
        return result

    def information_gains(self, *, columns: VariableIndices) -> VariableValues:
        """
        :param columns: The columns of the variables of the rows.
        :return: The information gain of conditioning on every one of the variables: the
            mean entropy of the rows minus the expected mean entropy of the rows in one
            state of the variable (section 4.1 of :cite:`rahman2014cutset`).
        """
        total = self.total_weight
        if total <= 0:
            return np.zeros(len(columns))
        joint = self.joint_weights(columns=columns)
        state_weights = np.diag(joint)
        # the mean entropy of the rows in state r is log n_r - S_r / (n_r |V|), where
        # S_r sums c log c over the weights c of state r and every state of every variable
        summed_terms = entropy_terms(counts=joint).sum(axis=1)
        expected_entropy_terms = (
            entropy_terms(counts=state_weights) - summed_terms / len(columns)
        ) / total
        variable_of_states = np.repeat(
            np.arange(len(columns)), self.number_of_states[columns]
        )
        expected_entropies = np.bincount(
            variable_of_states, weights=expected_entropy_terms, minlength=len(columns)
        )
        return self.mean_entropy(columns=columns) - expected_entropies


def entropy_terms(
    *, counts: StateValues | StatePairValues
) -> StateValues | StatePairValues:
    """
    :param counts: Non-negative counts.
    :return: Every count times its logarithm, zero for a count of zero.
    """
    positive = counts > 0
    return np.where(positive, counts * np.log(np.where(positive, counts, 1.0)), 0.0)


def total_entropy_of_counts(*, counts: StateValues) -> float:
    """
    :param counts: The non-negative counts of the states of a variable.
    :return: The entropy in nats of the frequencies of the states times the total count.
    """
    total = float(counts.sum())
    if total <= 0:
        return 0.0
    return total * np.log(total) - float(entropy_terms(counts=counts).sum())


# %% assembly of the circuit


@dataclass(kw_only=True, frozen=True)
class VariableState:
    """
    One state of one variable of a cutset network.
    """

    column: int
    """
    The column of the variable.
    """

    state: int
    """
    The index of the state among the states of the variable.
    """


@dataclass(kw_only=True)
class CircuitAssembly:
    """
    A circuit being assembled from the nodes of a cutset network, with one leaf per
    state of every variable shared by every unit that needs it.
    """

    variable_states: list[VariableStates]
    """
    The states of every variable, one per column.
    """

    circuit: ProbabilisticCircuit = field(default_factory=ProbabilisticCircuit)
    """
    The circuit.
    """

    leaves: dict[VariableState, Unit] = field(default_factory=dict)
    """
    The leaf of every state of every variable.
    """

    def state_leaf(self, *, variable_state: VariableState) -> Unit:
        """
        :param variable_state: A state of a variable.
        :return: The leaf of the state, zero outside it.
        """
        if variable_state not in self.leaves:
            self.leaves[variable_state] = leaf(
                self.variable_states[variable_state.column].leaf_distribution(
                    state=variable_state.state
                ),
                self.circuit,
            )
        return self.leaves[variable_state]

    def product(self, *, children: list[Unit]) -> ProductUnit:
        """
        :param children: Units over disjoint scopes.
        :return: A new product unit of them.
        """
        unit = ProductUnit(probabilistic_circuit=self.circuit)
        for child in children:
            unit.add_subcircuit(subcircuit=child)
        return unit

    def weighted_sum(
        self, *, log_weights: StateValues, children: list[Unit]
    ) -> SumUnit:
        """
        :param log_weights: The logarithm of the weight of every child.
        :param children: Units over one scope.
        :return: A new sum unit of them.
        """
        unit = SumUnit(probabilistic_circuit=self.circuit)
        for log_weight, child in zip(log_weights.tolist(), children):
            unit.add_subcircuit(subcircuit=child, log_weight=log_weight)
        return unit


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
    def add_to(self, *, assembly: CircuitAssembly, child_units: list[Unit]) -> Unit:
        """
        :param assembly: The circuit being assembled.
        :param child_units: The units of the node's children, in order.
        :return: The unit of the node, added to the circuit.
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

    def add_to(self, *, assembly: CircuitAssembly, child_units: list[Unit]) -> Unit:
        """
        :param child_units: Unused, since a leaf has no children.
        :return: Per variable and state of its parent, a sum over the variable's states,
            each the product of the state's leaf and the sums of the variable's children
            given that state.
        """
        sums_given_parent_state: dict[int, list[SumUnit]] = {}
        for position in self.tree.order[::-1].tolist():
            column = int(self.columns[position])
            children_sums = [
                sums_given_parent_state.pop(child)
                for child in np.flatnonzero(self.tree.parents == position).tolist()
            ]
            log_probabilities = self.log_probabilities[position]
            products = [
                assembly.product(
                    children=[
                        assembly.state_leaf(
                            variable_state=VariableState(column=column, state=state)
                        )
                    ]
                    + [sums[state] for sums in children_sums]
                )
                for state in range(log_probabilities.shape[1])
            ]
            sums_given_parent_state[position] = [
                assembly.weighted_sum(log_weights=row, children=products)
                for row in log_probabilities
            ]
        [root_sum] = sums_given_parent_state[int(self.tree.order[0])]
        return root_sum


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

    def add_to(self, *, assembly: CircuitAssembly, child_units: list[Unit]) -> Unit:
        """
        :return: The sum over the states of the variable, each the product of the
            state's leaf and the unit of the child given that state.
        """
        return assembly.weighted_sum(
            log_weights=self.log_weights,
            children=[
                assembly.product(
                    children=[
                        assembly.state_leaf(
                            variable_state=VariableState(
                                column=self.column, state=state
                            )
                        ),
                        unit,
                    ]
                )
                for state, unit in enumerate(child_units)
            ],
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

    def states_of_rows(self, *, data: npt.NDArray[np.float64]) -> SampleStateIndices:
        """
        :param data: Rows encoded as the circuits read them.
        :return: The state of every value.
        :raises ValueOutsideDomainError: If no state holds a value.
        """
        return StateDiscretization().states_of_rows(
            variable_states=self.variable_states, data=data
        )

    def state_log_probabilities(
        self, *, data: npt.NDArray[np.float64]
    ) -> HostSampleValues:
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
        assembly = CircuitAssembly(variable_states=self.variable_states)
        units: dict[CutsetNetworkNode, Unit] = {}
        for placement in reversed(self.placements()):
            node = placement.node
            child_units = (
                [units.pop(child) for child in node.children]
                if isinstance(node, OrNode)
                else []
            )
            units[node] = node.add_to(assembly=assembly, child_units=child_units)
        return CircuitRepresentations().convert(
            circuit=assembly.circuit, representation=LayeredProbabilisticCircuit
        )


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
        data: npt.NDArray[np.float64],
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
        column = int(columns[np.argmax(states.information_gains(columns=columns))])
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
        data: npt.NDArray[np.float64],
        validation_data: npt.NDArray[np.float64],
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

    log_weights: npt.NDArray[np.float64]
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
        self, *, variables: SortedSet, data: npt.NDArray[np.float64]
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
        self, *, variables: SortedSet, data: npt.NDArray[np.float64]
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
