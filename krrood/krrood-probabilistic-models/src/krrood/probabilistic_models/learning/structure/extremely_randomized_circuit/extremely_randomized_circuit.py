"""
Extremely randomized probabilistic circuits (XPCs) :cite:`dimauro2021random`: smooth and
decomposable circuits over a random partitioning of the training rows by logical
constraints, optionally deterministic or structured decomposable, and uniform mixtures
of them.
"""

from __future__ import annotations

# %% imports
import itertools
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_array
from sortedcontainers import SortedSet
from typing_extensions import Self

from krrood.probabilistic_models.learning.structure.exceptions import NoRowsToFitError
from krrood.probabilistic_models.learning.structure.hidden_chow_liu_tree.hidden_chow_liu_tree import (
    ChowLiuTree,
    ChowLiuTreeParameters,
)
from krrood.probabilistic_models.learning.structure.mutual_information import (
    BinnedMutualInformation,
)
from krrood.probabilistic_models.learning.structure.region_graph.region_graph import (
    BipartiteRegionGraph,
    Partition,
    VariableRegion,
)
from krrood.probabilistic_models.learning.structure.variable_states import (
    StateDiscretization,
    VariableStates,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    DenseEdgeValues,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.folding import (
    LayerFolding,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.base import (
    Layer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.edge_matrix import (
    DenseEdgeMatrix,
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
from krrood.probabilistic_models.probabilistic_circuit.tensorized.layered_probabilistic_circuit import (
    LayeredProbabilisticCircuit,
)
from krrood.probabilistic_models.seed_sequence import DependsOnSeedSequence


# %% random region graph


@dataclass(eq=False, kw_only=True)
class SliceRegion(VariableRegion):
    """
    A region over a slice of the training rows, split by logical constraints over some
    of its variables or left a leaf (the paper's *S*-region, or the root).
    """

    rows: npt.NDArray[np.int64]
    """
    The indices of the training rows of the region.
    """


@dataclass(eq=False, kw_only=True)
class ConstrainedRegion(VariableRegion):
    """
    The leaf region over the variables a split constrains, below one of its partitions
    (the paper's *Q*- or *R*-region).
    """


@dataclass(eq=False, kw_only=True)
class ConstraintPartition(Partition):
    """
    The rows of a region that satisfy one logical constraint, or the rows that satisfy
    none of its siblings' constraints.
    """

    rows: npt.NDArray[np.int64]
    """
    The indices of the training rows of the partition.
    """

    constraint: tuple[int, ...] | None
    """
    The state of every constrained column, in the order of the columns, that the rows
    satisfy; ``None`` for the rows that satisfy no constraint of the siblings.
    """


@dataclass(eq=False, kw_only=True)
class RandomConditioningRegionGraph(BipartiteRegionGraph, DependsOnSeedSequence):
    """
    A random region graph whose regions are split horizontally by logical constraints,
    every partition then vertically into a region over the constrained variables and a
    region over the rest (Algorithm 1 of :cite:`dimauro2021random`).
    """

    variables: SortedSet
    """
    The variables of the circuit, one per column of the rows.
    """

    ordering: list[int]
    """
    The order of the columns that the columns of every region follow.
    """

    states: npt.NDArray[np.int64]
    """
    The state of every column in every training row the graph partitions.
    """

    conjunction_length: int = 2
    """
    The number of columns a logical constraint assigns a state to (the paper's *l*).
    """

    number_of_constraints: int = 2
    """
    The most constraints a region is split by, one partition each and one for the rest
    (the paper's *k*).
    """

    minimum_rows: int = 64
    """
    The fewest rows a constraint's partition and the rest each keep (the paper's δ).
    """

    maximum_leaf_regions: int = 200
    """
    The number of leaf regions past which the graph grows no further.
    """

    constrains_leading_columns: bool = False
    """
    Whether every region is split on its first columns in :attr:`ordering` instead of
    random ones, so that the graph respects one vtree.
    """

    def columns(self, *, region: VariableRegion) -> tuple[int, ...]:
        """
        :param region: A region of the graph.
        :return: The columns of the region's variables, in the order of
            :attr:`ordering`.
        """
        columns = {self.variables.index(variable) for variable in region.variables}
        return tuple(column for column in self.ordering if column in columns)

    def slice_region(
        self, *, columns: tuple[int, ...], rows: npt.NDArray[np.int64]
    ) -> SliceRegion:
        """
        :param columns: Columns.
        :param rows: Indices of training rows.
        :return: A new region over the variables of the columns and the rows.
        """
        return SliceRegion(
            variables=SortedSet(self.variables[column] for column in columns),
            rows=rows,
        )

    def constrained_region(
        self, *, partition: ConstraintPartition
    ) -> ConstrainedRegion:
        """
        :param partition: A partition of the graph.
        :return: The region over the variables its split constrains.
        """
        return next(
            child
            for child in self.successors(node=partition)
            if isinstance(child, ConstrainedRegion)
        )

    def remaining_region(self, *, partition: ConstraintPartition) -> SliceRegion | None:
        """
        :param partition: A partition of the graph.
        :return: The region over the variables its split leaves unconstrained, ``None``
            if it constrains every variable.
        """
        return next(
            (
                child
                for child in self.successors(node=partition)
                if isinstance(child, SliceRegion)
            ),
            None,
        )

    def leaf_slice_regions(self) -> list[SliceRegion]:
        """
        :return: The regions over slices of the rows that are not split.
        """
        return [
            region
            for region in self.regions()
            if isinstance(region, SliceRegion) and not self.successors(node=region)
        ]

    def constrained_prefix_length(self) -> int:
        """
        :return: The number of leading columns of :attr:`ordering` that a split
            constrains, when the circuit is structured decomposable.
        """
        constrained_positions = [
            self.ordering.index(column)
            for region in self.regions()
            if isinstance(region, ConstrainedRegion)
            for column in self.columns(region=region)
        ]
        return max(constrained_positions, default=-1) + 1

    def create_random_region_graph(self) -> Self:
        """
        Grow the graph, in place, from a root over every row and column by splitting a
        random leaf region over remaining columns, until more than
        :attr:`maximum_leaf_regions` regions are leaves or none can be split.

        :return: This region graph.
        """
        generator = self.seed_sequence.random_number_generator()
        root = self.slice_region(
            columns=tuple(self.ordering), rows=np.arange(len(self.states))
        )
        self.add_node(node=root)
        splittable = [root]
        number_of_leaf_regions = 1
        while splittable and number_of_leaf_regions <= self.maximum_leaf_regions:
            region = splittable.pop(int(generator.integers(len(splittable))))
            columns = self.columns(region=region)
            if len(columns) < self.conjunction_length:
                continue
            remaining = self.split(
                region=region,
                constrained_columns=self.constrained_columns(
                    columns=columns, generator=generator
                ),
                generator=generator,
            )
            if remaining is None:
                continue
            number_of_partitions = len(self.successors(node=region))
            number_of_leaf_regions += number_of_partitions + len(remaining) - 1
            splittable.extend(remaining)
        return self

    def constrained_columns(
        self, *, columns: tuple[int, ...], generator: np.random.Generator
    ) -> tuple[int, ...]:
        """
        :param columns: The columns of a region, at least :attr:`conjunction_length`.
        :param generator: The source of the random choice.
        :return: The first columns if :attr:`constrains_leading_columns`, else random
            ones, in the order of the columns.
        """
        if self.constrains_leading_columns:
            return columns[: self.conjunction_length]
        chosen = set(
            generator.choice(
                columns, size=self.conjunction_length, replace=False
            ).tolist()
        )
        return tuple(column for column in columns if column in chosen)

    def split(
        self,
        *,
        region: SliceRegion,
        constrained_columns: tuple[int, ...],
        generator: np.random.Generator,
    ) -> list[SliceRegion] | None:
        """
        Split the region into up to :attr:`number_of_constraints` partitions of the rows
        that satisfy a constraint over the constrained columns and the partition of the
        rest, each with at least :attr:`minimum_rows` rows (Algorithm 2 of
        :cite:`dimauro2021random`), the constraints tried in random order.

        :param region: A leaf region.
        :param constrained_columns: The columns the constraints assign.
        :param generator: The source of the order the constraints are tried in.
        :return: The new regions over the columns left unconstrained, ``None`` if no
            constraint qualifies and the region stays a leaf.
        """
        assignments, assignment_of_rows, counts = np.unique(
            self.states[np.ix_(region.rows, constrained_columns)],
            axis=0,
            return_inverse=True,
            return_counts=True,
        )
        assignment_of_rows = assignment_of_rows.reshape(-1)
        rows_left = len(region.rows)
        accepted = []
        for assignment in generator.permutation(len(assignments)).tolist():
            if len(accepted) == self.number_of_constraints:
                break
            count = int(counts[assignment])
            if count >= self.minimum_rows and rows_left - count >= self.minimum_rows:
                accepted.append(assignment)
                rows_left -= count
        if not accepted:
            return None
        remaining_columns = tuple(
            column
            for column in self.columns(region=region)
            if column not in constrained_columns
        )
        rows_of_partitions = [
            (tuple(assignments[assignment].tolist()), assignment_of_rows == assignment)
            for assignment in accepted
        ] + [(None, ~np.isin(assignment_of_rows, accepted))]
        remaining = []
        for constraint, in_partition in rows_of_partitions:
            partition = ConstraintPartition(
                rows=region.rows[in_partition], constraint=constraint
            )
            self.add_edge(parent=region, child=partition)
            self.add_edge(
                parent=partition,
                child=ConstrainedRegion(
                    variables=SortedSet(
                        self.variables[column] for column in constrained_columns
                    )
                ),
            )
            if remaining_columns:
                remaining_region = self.slice_region(
                    columns=remaining_columns, rows=partition.rows
                )
                self.add_edge(parent=partition, child=remaining_region)
                remaining.append(remaining_region)
        return remaining


# %% vtree


@dataclass(kw_only=True)
class SharedDependencyTree:
    """
    The first-order dependency tree every Chow-Liu tree of a structured decomposable XPC
    is a sub-tree of :cite:`dimauro2021random`: one tree per block of constrained
    columns and one over the columns no constraint assigns, each block's root a child of
    the previous block's root.
    """

    parents: npt.NDArray[np.int64]
    """
    The parent column of every column, ``-1`` for the root.
    """

    @classmethod
    def from_region_graphs(
        cls,
        *,
        region_graphs: list[RandomConditioningRegionGraph],
        states: npt.NDArray[np.int64],
        conjunction_length: int,
        mutual_information: BinnedMutualInformation,
    ) -> SharedDependencyTree:
        """
        :param region_graphs: The region graphs that share the tree, over one ordering.
        :param states: The state of every column in every training row.
        :param conjunction_length: The number of columns of a constraint.
        :param mutual_information: The estimator of the mutual information.
        :return: The tree whose blocks maximize the mutual information summed over the
            slices of the leaf regions of every graph (Theorem 1 of the paper).
        """
        number_of_columns = states.shape[1]
        summed_information = np.zeros((number_of_columns, number_of_columns))
        for region_graph in region_graphs:
            for region in region_graph.leaf_slice_regions():
                columns = np.array(region_graph.columns(region=region))
                summed_information[np.ix_(columns, columns)] += (
                    mutual_information.estimate_from_levels(
                        levels=states[np.ix_(region.rows, columns)]
                    )
                )
        ordering = region_graphs[0].ordering
        constrained = max(
            region_graph.constrained_prefix_length() for region_graph in region_graphs
        )
        blocks = [
            ordering[start : start + conjunction_length]
            for start in range(0, constrained, conjunction_length)
        ] + ([ordering[constrained:]] if ordering[constrained:] else [])
        parents = np.full(number_of_columns, -1, dtype=np.int64)
        for previous, block in zip([None] + blocks[:-1], blocks):
            tree = ChowLiuTree.from_mutual_information(
                mutual_information=summed_information[np.ix_(block, block)]
            )
            for position, parent in enumerate(tree.parents.tolist()):
                if parent >= 0:
                    parents[block[position]] = block[parent]
            if previous is not None:
                parents[block[0]] = previous[0]
        return cls(parents=parents)

    def chow_liu_tree(self, *, columns: tuple[int, ...]) -> ChowLiuTree:
        """
        :param columns: The columns of a suffix of the ordering.
        :return: The sub-tree over the columns, its variables indexed by their position
            among the columns.
        """
        position = {column: index for index, column in enumerate(columns)}
        local_parents = np.array(
            [position.get(int(self.parents[column]), -1) for column in columns]
        )
        children = np.flatnonzero(local_parents >= 0)
        edges = csr_array(
            (np.ones(len(children)), (children, local_parents[children])),
            shape=(len(columns), len(columns)),
        )
        return ChowLiuTree.from_spanning_tree(
            spanning_tree=edges, root=int(np.flatnonzero(local_parents < 0)[0])
        )


# %% parameters


@dataclass(kw_only=True)
class SmoothedStateTransitions(ChowLiuTreeParameters):
    """
    The parameters of a Chow-Liu tree over states :cite:`chow1968approximating`: every
    variable's units are the leaves of its states, and the weight of a transition is the
    count of the parent's and the child's state in the rows plus the smoothing.
    """

    leaf_layers: list[Layer]
    """
    The layer of the leaves of every state of every variable of the tree, by its index
    in the tree.
    """

    states: npt.NDArray[np.int64]
    """
    The state of every variable of the tree in every row it is fitted to, one column per
    variable of the tree.
    """

    smoothing: float
    """
    The count added to every transition.
    """

    def input_layer(self, *, variable_index: int) -> Layer:
        return self.leaf_layers[variable_index]

    def transition_weights(self, *, parent: int | None, child: int) -> DenseEdgeValues:
        child_states = self.leaf_layers[child].number_of_nodes
        if parent is None:
            return (
                np.bincount(self.states[:, child], minlength=child_states)[None, :]
                + self.smoothing
            )
        counts = np.full(
            (self.leaf_layers[parent].number_of_nodes, child_states),
            self.smoothing,
        )
        np.add.at(counts, (self.states[:, parent], self.states[:, child]), 1.0)
        return counts


# %% compilation


@dataclass(kw_only=True)
class RegionGraphCompilation:
    """
    Compiles random region graphs into layers whose parameters are smoothed counts of
    the training rows.
    """

    variable_states: list[VariableStates]
    """
    The states of every variable, one per column.
    """

    states: npt.NDArray[np.int64]
    """
    The state of every column in every training row.
    """

    smoothing: float
    """
    The count added to every state, transition or assignment (Laplace correction).
    """

    deterministic: bool
    """
    Whether the constrained regions are compiled so that every sum is deterministic.
    """

    shared_tree: SharedDependencyTree | None
    """
    The tree every Chow-Liu tree is a sub-tree of, ``None`` to learn every tree on its
    own slice.
    """

    mutual_information: BinnedMutualInformation
    """
    The estimator of the mutual information a tree of its own is spanned over.
    """

    leaf_layers_of_columns: dict[int, Layer] = field(init=False, default_factory=dict)
    """
    The layer of the leaves of every state of every column built so far, which every
    unit over the column shares.
    """

    def region_layer(
        self, *, region_graph: RandomConditioningRegionGraph, region: SliceRegion
    ) -> Layer:
        """
        :param region_graph: The region graph.
        :param region: A region over a slice of the rows.
        :return: The single unit of the region: a Chow-Liu tree for a leaf, else a sum
            over its partitions weighted by their shares of its rows.
        """
        partitions = region_graph.successors(node=region)
        if not partitions:
            return self.chow_liu_tree_layer(
                columns=region_graph.columns(region=region), rows=region.rows
            )
        constraints = [
            partition.constraint
            for partition in partitions
            if partition.constraint is not None
        ]
        partition_layers = []
        for partition in partitions:
            factors = [
                self.constrained_layer(
                    columns=region_graph.columns(
                        region=region_graph.constrained_region(partition=partition)
                    ),
                    partition=partition,
                    constraints=constraints,
                )
            ]
            remaining = region_graph.remaining_region(partition=partition)
            if remaining is not None:
                factors.append(
                    self.region_layer(region_graph=region_graph, region=remaining)
                )
            partition_layers.append(
                ProductLayer.node_wise_product_or_only_child(child_layers=factors)
            )
        return self.mixture_layer(
            child_layers=partition_layers,
            log_weights=np.log([len(partition.rows) for partition in partitions])
            - np.log(len(region.rows)),
        )

    def chow_liu_tree_layer(
        self, *, columns: tuple[int, ...], rows: npt.NDArray[np.int64]
    ) -> SumLayer:
        """
        :param columns: Columns.
        :param rows: Indices of training rows.
        :return: The Chow-Liu tree over the columns with conditional probabilities from
            the smoothed counts of the rows.
        """
        region_states = self.states[np.ix_(rows, columns)]
        tree = (
            self.shared_tree.chow_liu_tree(columns=columns)
            if self.shared_tree is not None
            else ChowLiuTree.from_mutual_information(
                mutual_information=self.mutual_information.estimate_from_levels(
                    levels=region_states
                )
            )
        )
        return tree.build_layers(
            parameters=self.smoothed_transitions(columns=columns, rows=rows)
        )

    def constrained_layer(
        self,
        *,
        columns: tuple[int, ...],
        partition: ConstraintPartition,
        constraints: list[tuple[int, ...]],
    ) -> Layer:
        """
        :param columns: The constrained columns.
        :param partition: A partition of a split region.
        :param constraints: The constraints of the partitions of the region.
        :return: The distribution of the constrained columns in the partition: the
            product of their smoothed univariate distributions, or when deterministic
            the constraint's point mass and, for the rest, a mixture of the point
            masses of the assignments no constraint takes.
        """
        if not self.deterministic:
            return ProductLayer.node_wise_product_or_only_child(
                child_layers=[
                    self.univariate_layer(column=column, rows=partition.rows)
                    for column in columns
                ]
            )
        if partition.constraint is not None:
            return self.point_masses_layer(
                columns=columns, assignments=np.array([partition.constraint])
            )
        return self.unconstrained_assignments_layer(
            columns=columns, rows=partition.rows, constraints=constraints
        )

    def univariate_layer(self, *, column: int, rows: npt.NDArray[np.int64]) -> SumLayer:
        """
        :param column: A column.
        :param rows: Indices of training rows.
        :return: The distribution of the column's states, each weighted by its count in
            the rows plus the smoothing.
        """
        return ChowLiuTree(
            parents=np.array([-1], dtype=np.int64), order=np.array([0], dtype=np.int64)
        ).build_layers(
            parameters=self.smoothed_transitions(columns=(column,), rows=rows)
        )

    def unconstrained_assignments_layer(
        self,
        *,
        columns: tuple[int, ...],
        rows: npt.NDArray[np.int64],
        constraints: list[tuple[int, ...]],
    ) -> SumLayer:
        """
        :param columns: The constrained columns.
        :param rows: The rows that satisfy no constraint.
        :param constraints: The constraints.
        :return: The mixture of the point masses of every assignment of the columns
            that no constraint takes, each weighted by its count in the rows plus the
            smoothing; zero on every constraint.
        """
        assignments, counts = np.unique(
            self.states[np.ix_(rows, columns)], axis=0, return_counts=True
        )
        count_of_assignments = {
            tuple(assignment.tolist()): int(count)
            for assignment, count in zip(assignments, counts)
        }
        taken = set(constraints)
        free_assignments = [
            assignment
            for assignment in itertools.product(
                *[
                    range(self.variable_states[column].number_of_states)
                    for column in columns
                ]
            )
            if assignment not in taken
        ]
        weights = np.array(
            [
                count_of_assignments.get(assignment, 0) + self.smoothing
                for assignment in free_assignments
            ]
        )
        return self.mixture_layer(
            child_layers=[
                self.point_masses_layer(
                    columns=columns, assignments=np.array(free_assignments)
                )
            ],
            log_weights=np.log(weights) - np.log(weights.sum()),
        )

    # %% layers

    def smoothed_transitions(
        self, *, columns: tuple[int, ...], rows: npt.NDArray[np.int64]
    ) -> SmoothedStateTransitions:
        """
        :param columns: The columns of a tree.
        :param rows: Indices of the training rows the tree is fitted to.
        :return: The tree's parameters from the smoothed counts of the rows.
        """
        return SmoothedStateTransitions(
            leaf_layers=[self.leaf_layer(column=column) for column in columns],
            states=self.states[np.ix_(rows, columns)],
            smoothing=self.smoothing,
        )

    def point_masses_layer(
        self, *, columns: tuple[int, ...], assignments: npt.NDArray[np.int64]
    ) -> Layer:
        """
        :param columns: Columns.
        :param assignments: Assignments of a state to every column, one per row.
        :return: The layer whose node ``i`` is the product of the leaves of the states
            of assignment ``i``.
        """
        number_of_assignments = len(assignments)
        return ProductLayer.from_edges(
            child_layers=[self.leaf_layer(column=column) for column in columns],
            edges=InnerLayerEdges(
                nodes=np.tile(np.arange(number_of_assignments), len(columns)),
                child_layer_indices=np.repeat(
                    np.arange(len(columns)), number_of_assignments
                ),
                child_nodes=assignments.T.reshape(-1),
            ),
            number_of_nodes=number_of_assignments,
        )

    def leaf_layer(self, *, column: int) -> Layer:
        """
        :param column: A column.
        :return: The layer whose node ``i`` is the leaf of state ``i`` of the column,
            one layer per column.
        """
        if column not in self.leaf_layers_of_columns:
            variable_states = self.variable_states[column]
            self.leaf_layers_of_columns[column] = variable_states.leaf_layer(
                variable_index=column,
                states=np.arange(variable_states.number_of_states),
            )
        return self.leaf_layers_of_columns[column]

    @staticmethod
    def mixture_layer(
        *, child_layers: list[Layer], log_weights: npt.NDArray[np.float64]
    ) -> SumLayer:
        """
        :param child_layers: Layers over one scope.
        :param log_weights: The logarithm of the weight of every node of the layers, in
            the order of the layers.
        :return: The layer of one sum unit over every node of the layers.
        """
        return SumLayer.from_entries(
            child_layers=child_layers,
            log_weights=SparseEntries(
                data=np.asarray(log_weights, dtype=float),
                rows=np.zeros(len(log_weights), dtype=np.int64),
                columns=np.arange(len(log_weights)),
            ),
            number_of_nodes=1,
            edge_matrix_type=DenseEdgeMatrix,
        )


# %% learner


@dataclass(kw_only=True)
class LearnExtremelyRandomizedCircuit(StateDiscretization, DependsOnSeedSequence):
    """
    Learns an extremely randomized probabilistic circuit (XPC), or the uniform mixture
    of several (EXPC), :cite:`dimauro2021random` without optimizing a parameter: a
    random region graph over the rows partitioned by logical constraints, compiled with
    smoothed counts.
    """

    conjunction_length: int = 2
    """
    The number of columns a logical constraint assigns a state to (the paper's *l*).
    """

    number_of_constraints: int = 2
    """
    The most constraints a region is split by, one partition each and one for the rest
    (the paper's *k*).
    """

    minimum_rows: int = 64
    """
    The fewest rows a constraint's partition and the rest each keep (the paper's δ).
    """

    maximum_leaf_regions: int = 200
    """
    The number of leaf regions past which the region graph grows no further.
    """

    smoothing: float = 0.01
    """
    The count added to every state, transition or assignment (the paper's α).
    """

    deterministic: bool = False
    """
    Whether the circuit is deterministic.
    """

    structured_decomposable: bool = False
    """
    Whether the circuit is structured decomposable: the constrained columns are drawn in
    a fixed greedy order and every Chow-Liu tree is a sub-tree of one shared tree.
    """

    number_of_components: int = 1
    """
    The number of XPCs mixed with equal weights; one XPC alone if one.
    """

    mutual_information: BinnedMutualInformation = field(
        default_factory=BinnedMutualInformation
    )
    """
    The estimator of the mutual information of the states that orders the columns and
    spans the Chow-Liu trees.
    """

    def learn(
        self, *, variables: SortedSet, data: npt.NDArray[np.float64]
    ) -> LayeredProbabilisticCircuit:
        """
        :param variables: The symbolic and continuous variables, one per column of the
            rows.
        :param data: The training rows, encoded as the circuits read them.
        :return: The circuit, with numpy parameters.
        :raises NoRowsToFitError: If the rows are empty.
        :raises UnsupportedStructureVariableError: If a variable is neither symbolic nor
            continuous.
        """
        if len(data) == 0:
            raise NoRowsToFitError()
        variable_states = self.variable_states_of_training_rows(
            variables=variables, data=data
        )
        states = self.states_of_rows(variable_states=variable_states, data=data)
        region_graphs = self.random_region_graphs(variables=variables, states=states)
        compilation = RegionGraphCompilation(
            variable_states=variable_states,
            states=states,
            smoothing=self.smoothing,
            deterministic=self.deterministic,
            shared_tree=(
                SharedDependencyTree.from_region_graphs(
                    region_graphs=region_graphs,
                    states=states,
                    conjunction_length=self.conjunction_length,
                    mutual_information=self.mutual_information,
                )
                if self.structured_decomposable
                else None
            ),
            mutual_information=self.mutual_information,
        )
        components = [
            compilation.region_layer(
                region_graph=region_graph, region=region_graph.root
            )
            for region_graph in region_graphs
        ]
        root = (
            components[0]
            if len(components) == 1
            else compilation.mixture_layer(
                child_layers=components,
                log_weights=np.full(len(components), -np.log(len(components))),
            )
        )
        return LayeredProbabilisticCircuit(
            variables=SortedSet(variables),
            root=LayerFolding(root=root).folded_root(),
        )

    def random_region_graphs(
        self, *, variables: SortedSet, states: npt.NDArray[np.int64]
    ) -> list[RandomConditioningRegionGraph]:
        """
        :param variables: The variables, one per column.
        :param states: The state of every column in every training row.
        :return: One random region graph per component, each from a child of the seed
            sequence, over the greedy ordering when structured decomposable.
        """
        ordering = (
            self.greedy_ordering(states=states)
            if self.structured_decomposable
            else list(range(states.shape[1]))
        )
        return [
            RandomConditioningRegionGraph(
                variables=variables,
                ordering=ordering,
                states=states,
                conjunction_length=self.conjunction_length,
                number_of_constraints=self.number_of_constraints,
                minimum_rows=self.minimum_rows,
                maximum_leaf_regions=self.maximum_leaf_regions,
                constrains_leading_columns=self.structured_decomposable,
                seed_sequence=seed_sequence,
            ).create_random_region_graph()
            for seed_sequence in self.seed_sequence.children(
                number=self.number_of_components
            )
        ]

    def greedy_ordering(self, *, states: npt.NDArray[np.int64]) -> list[int]:
        """
        :param states: The state of every column in every training row.
        :return: The columns in blocks of :attr:`conjunction_length`: each block starts
            with the remaining column of the highest mutual information summed over
            every other column, followed by the remaining columns that share the most
            with it.
        """
        information = self.mutual_information.estimate_from_levels(levels=states)
        summed_information = information.sum(axis=1)
        remaining = list(range(states.shape[1]))
        ordering = []
        while remaining:
            first = max(remaining, key=lambda column: summed_information[column])
            remaining.remove(first)
            partners = sorted(
                remaining, key=lambda column: -information[first, column]
            )[: self.conjunction_length - 1]
            ordering.extend([first, *partners])
            remaining = [column for column in remaining if column not in partners]
        return ordering
