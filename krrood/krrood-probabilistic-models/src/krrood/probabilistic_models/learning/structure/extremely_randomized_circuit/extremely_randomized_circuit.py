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

from krrood.probabilistic_models.learning.structure.exceptions import NoRowsToFitError
from krrood.probabilistic_models.learning.structure.hidden_chow_liu_tree.hidden_chow_liu_tree import (
    ChowLiuTree,
)
from krrood.probabilistic_models.learning.structure.mutual_information import (
    BinnedMutualInformation,
)
from krrood.probabilistic_models.learning.structure.strudel.strudel import (
    DistinctStates,
    StructuredDeterministicCircuit,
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
from krrood.probabilistic_models.seed_sequence import DependsOnSeedSequence


# %% random region graph


@dataclass(kw_only=True)
class SlicePartition:
    """
    A partition of a random region graph: the rows of its region that satisfy one
    logical constraint, or the rows that satisfy none of its siblings' constraints.
    """

    rows: npt.NDArray[np.int64]
    """
    The indices of the training rows of the partition.
    """

    constraint: tuple[int, ...] | None
    """
    The state of every constrained column of the region that the rows satisfy, ``None``
    for the rows that satisfy no constraint of the siblings.
    """

    remaining: SliceRegion | None
    """
    The region over the rows and the columns of the region that are not constrained,
    ``None`` if every column is.
    """


@dataclass(kw_only=True)
class SliceRegion:
    """
    A region of a random region graph: a slice of the training rows over some columns,
    split horizontally into partitions or left as a leaf.
    """

    rows: npt.NDArray[np.int64]
    """
    The indices of the training rows of the region.
    """

    columns: tuple[int, ...]
    """
    The columns of the region's scope, in the order the constrained columns are drawn
    from when the circuit is structured decomposable.
    """

    depth: int
    """
    The number of constraints conditioning the rows of the region.
    """

    constrained_columns: tuple[int, ...] = ()
    """
    The columns the constraints of the partitions assign, empty for a leaf region.
    """

    partitions: list[SlicePartition] = field(default_factory=list)
    """
    The partitions of the rows, empty for a leaf region.
    """

    def leaf_regions_over_remaining_columns(self) -> list[SliceRegion]:
        """
        :return: This region if it is a leaf, else the leaf regions below it over the
            columns no constraint above them assigns.
        """
        if not self.partitions:
            return [self]
        return [
            region
            for partition in self.partitions
            if partition.remaining is not None
            for region in partition.remaining.leaf_regions_over_remaining_columns()
        ]

    def deepest_conditioning(self) -> int:
        """
        :return: The most constraints conditioning the rows of a region below this one,
            this region included.
        """
        return max(
            [self.depth + 1 if self.partitions else self.depth]
            + [
                partition.remaining.deepest_conditioning()
                for partition in self.partitions
                if partition.remaining is not None
            ]
        )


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
    def from_leaf_regions(
        cls,
        *,
        leaf_regions: list[SliceRegion],
        states: npt.NDArray[np.int64],
        ordering: list[int],
        conjunction_length: int,
        conditioned_blocks: int,
        mutual_information: BinnedMutualInformation,
    ) -> SharedDependencyTree:
        """
        :param leaf_regions: The leaf regions over remaining columns of every circuit
            that shares the tree.
        :param states: The state of every column in every training row.
        :param ordering: The order the constrained columns are drawn in.
        :param conjunction_length: The number of columns of a constraint.
        :param conditioned_blocks: The most constraints conditioning a region.
        :param mutual_information: The estimator of the mutual information.
        :return: The tree whose blocks maximize the mutual information summed over the
            slices of the leaf regions.
        """
        number_of_columns = states.shape[1]
        summed_information = np.zeros((number_of_columns, number_of_columns))
        for region in leaf_regions:
            columns = np.array(region.columns)
            summed_information[np.ix_(columns, columns)] += (
                mutual_information.estimate_from_levels(
                    levels=states[np.ix_(region.rows, columns)]
                )
            )
        conditioned = conditioned_blocks * conjunction_length
        blocks = [
            ordering[start : start + conjunction_length]
            for start in range(0, conditioned, conjunction_length)
        ] + ([ordering[conditioned:]] if ordering[conditioned:] else [])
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


# %% compilation


@dataclass(kw_only=True)
class RegionGraphCompilation:
    """
    Compiles random region graphs into one circuit whose parameters are smoothed counts
    of the training rows.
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
    The count added to every state, edge or assignment (Laplace correction).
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

    circuit: ProbabilisticCircuit = field(default_factory=ProbabilisticCircuit)
    """
    The circuit.
    """

    leaves: dict[tuple[int, int], Unit] = field(default_factory=dict)
    """
    The leaf of every state of every column, by column and state.
    """

    def region_unit(self, *, region: SliceRegion) -> Unit:
        """
        :param region: A region.
        :return: The unit of the region: a Chow-Liu tree for a leaf, else a sum over
            its partitions weighted by their shares of its rows.
        """
        if not region.partitions:
            return self.chow_liu_tree_unit(region=region)
        constraints = [
            partition.constraint
            for partition in region.partitions
            if partition.constraint is not None
        ]
        log_weighted_children = []
        for partition in region.partitions:
            constrained = self.constrained_unit(
                columns=region.constrained_columns,
                partition=partition,
                constraints=constraints,
            )
            unit = (
                constrained
                if partition.remaining is None
                else self.new_product(
                    children=[
                        constrained,
                        self.region_unit(region=partition.remaining),
                    ]
                )
            )
            log_weighted_children.append(
                (float(np.log(len(partition.rows)) - np.log(len(region.rows))), unit)
            )
        return self.new_sum(log_weighted_children=log_weighted_children)

    def chow_liu_tree_unit(self, *, region: SliceRegion) -> Unit:
        """
        :param region: A leaf region.
        :return: The circuit of the Chow-Liu tree over the region's columns with
            conditional probabilities from the smoothed counts of its rows.
        """
        region_states = self.states[np.ix_(region.rows, region.columns)]
        tree = (
            self.shared_tree.chow_liu_tree(columns=region.columns)
            if self.shared_tree is not None
            else ChowLiuTree.from_mutual_information(
                mutual_information=self.mutual_information.estimate_from_levels(
                    levels=region_states
                )
            )
        )
        structure = StructuredDeterministicCircuit.from_chow_liu_tree(
            tree=tree,
            variable_states=[self.variable_states[column] for column in region.columns],
        )
        structure.estimate_parameters(
            flows=structure.flows(
                states=DistinctStates.from_states(states=region_states)
            ),
            pseudocount=self.smoothing,
        )
        units = self.circuit.add_from_subgraph(subgraph=structure.circuit.graph)
        return units[structure.circuit.root.index]

    def constrained_unit(
        self,
        *,
        columns: tuple[int, ...],
        partition: SlicePartition,
        constraints: list[tuple[int, ...]],
    ) -> Unit:
        """
        :param columns: The constrained columns.
        :param partition: A partition of the region.
        :param constraints: The constraints of the partitions of the region.
        :return: The distribution of the constrained columns in the partition: the
            product of their smoothed univariate distributions, or when deterministic
            the constraint's point mass and, for the rest, a mixture of the point
            masses of the assignments no constraint takes.
        """
        if not self.deterministic:
            return self.new_product(
                children=[
                    self.univariate_unit(column=column, rows=partition.rows)
                    for column in columns
                ]
            )
        if partition.constraint is not None:
            return self.point_mass_unit(
                columns=columns, assignment=partition.constraint
            )
        return self.unconstrained_assignments_unit(
            columns=columns, rows=partition.rows, constraints=constraints
        )

    def univariate_unit(self, *, column: int, rows: npt.NDArray[np.int64]) -> Unit:
        """
        :param column: A column.
        :param rows: Indices of training rows.
        :return: The distribution of the column's states, each weighted by its count in
            the rows plus the smoothing.
        """
        number_of_states = self.variable_states[column].number_of_states
        counts = (
            np.bincount(self.states[rows, column], minlength=number_of_states)
            + self.smoothing
        )
        log_weights = np.log(counts) - np.log(counts.sum())
        return self.new_sum(
            log_weighted_children=[
                (float(log_weight), self.state_leaf(column=column, state=state))
                for state, log_weight in enumerate(log_weights)
            ]
        )

    def point_mass_unit(
        self, *, columns: tuple[int, ...], assignment: tuple[int, ...]
    ) -> Unit:
        """
        :param columns: Columns.
        :param assignment: A state of every column.
        :return: The product of the leaves of the states.
        """
        return self.new_product(
            children=[
                self.state_leaf(column=column, state=state)
                for column, state in zip(columns, assignment)
            ]
        )

    def unconstrained_assignments_unit(
        self,
        *,
        columns: tuple[int, ...],
        rows: npt.NDArray[np.int64],
        constraints: list[tuple[int, ...]],
    ) -> Unit:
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
        log_weights = np.log(weights) - np.log(weights.sum())
        return self.new_sum(
            log_weighted_children=[
                (
                    float(log_weight),
                    self.point_mass_unit(columns=columns, assignment=assignment),
                )
                for assignment, log_weight in zip(free_assignments, log_weights)
            ]
        )

    # %% units

    def state_leaf(self, *, column: int, state: int) -> Unit:
        """
        :param column: A column.
        :param state: A state of its variable.
        :return: The leaf of the state, zero outside it.
        """
        key = (column, state)
        if key not in self.leaves:
            self.leaves[key] = leaf(
                self.variable_states[column].leaf_distribution(state=state),
                self.circuit,
            )
        return self.leaves[key]

    def new_product(self, *, children: list[Unit]) -> Unit:
        """
        :param children: Units over disjoint scopes.
        :return: The only child, else a new product unit of the children.
        """
        if len(children) == 1:
            return children[0]
        unit = ProductUnit(probabilistic_circuit=self.circuit)
        for child in children:
            unit.add_subcircuit(subcircuit=child)
        return unit

    def new_sum(self, *, log_weighted_children: list[tuple[float, Unit]]) -> SumUnit:
        """
        :param log_weighted_children: Units over one scope, each with the logarithm of
            its weight.
        :return: A new sum unit of them.
        """
        unit = SumUnit(probabilistic_circuit=self.circuit)
        for log_weight, child in log_weighted_children:
            unit.add_subcircuit(subcircuit=child, log_weight=log_weight)
        return unit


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
    The count added to every state, edge or assignment (the paper's α).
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
    ) -> ProbabilisticCircuit:
        """
        :param variables: The symbolic and continuous variables, one per column of the
            rows.
        :param data: The training rows, encoded as the circuits read them.
        :return: The circuit.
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
        ordering = (
            self.greedy_ordering(states=states)
            if self.structured_decomposable
            else list(range(states.shape[1]))
        )
        roots = [
            self.random_region_graph(
                states=states,
                ordering=ordering,
                generator=seed_sequence.random_number_generator(),
            )
            for seed_sequence in self.seed_sequence.children(
                number=self.number_of_components
            )
        ]
        compilation = RegionGraphCompilation(
            variable_states=variable_states,
            states=states,
            smoothing=self.smoothing,
            deterministic=self.deterministic,
            shared_tree=(
                self.shared_dependency_tree(
                    roots=roots, states=states, ordering=ordering
                )
                if self.structured_decomposable
                else None
            ),
            mutual_information=self.mutual_information,
        )
        components = [compilation.region_unit(region=root) for root in roots]
        if len(components) > 1:
            compilation.new_sum(
                log_weighted_children=[
                    (float(-np.log(len(components))), component)
                    for component in components
                ]
            )
        return compilation.circuit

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

    def random_region_graph(
        self,
        *,
        states: npt.NDArray[np.int64],
        ordering: list[int],
        generator: np.random.Generator,
    ) -> SliceRegion:
        """
        :param states: The state of every column in every training row.
        :param ordering: The order the constrained columns are drawn in when the circuit
            is structured decomposable.
        :param generator: The source of the random choices.
        :return: The root of a random region graph over every row and column
            (Algorithm 1 of :cite:`dimauro2021random`), grown by splitting a random
            leaf region over remaining columns until more than
            :attr:`maximum_leaf_regions` regions are leaves or none can be split.
        """
        root = SliceRegion(
            rows=np.arange(len(states)), columns=tuple(ordering), depth=0
        )
        splittable = [root]
        number_of_leaf_regions = 1
        while splittable and number_of_leaf_regions <= self.maximum_leaf_regions:
            region = splittable.pop(int(generator.integers(len(splittable))))
            if len(region.columns) < self.conjunction_length:
                continue
            constrained_columns = self.constrained_columns(
                region=region, generator=generator
            )
            region.partitions = self.partitions(
                states=states,
                region=region,
                constrained_columns=constrained_columns,
                generator=generator,
            )
            if not region.partitions:
                continue
            region.constrained_columns = constrained_columns
            remaining = [
                partition.remaining
                for partition in region.partitions
                if partition.remaining is not None
            ]
            number_of_leaf_regions += len(region.partitions) + len(remaining) - 1
            splittable.extend(remaining)
        return root

    def constrained_columns(
        self, *, region: SliceRegion, generator: np.random.Generator
    ) -> tuple[int, ...]:
        """
        :param region: A region with at least :attr:`conjunction_length` columns.
        :param generator: The source of the random choice.
        :return: The first columns of the region when structured decomposable, else
            random ones, in the order of the region's columns.
        """
        if self.structured_decomposable:
            return region.columns[: self.conjunction_length]
        chosen = set(
            generator.choice(
                region.columns, size=self.conjunction_length, replace=False
            ).tolist()
        )
        return tuple(column for column in region.columns if column in chosen)

    def partitions(
        self,
        *,
        states: npt.NDArray[np.int64],
        region: SliceRegion,
        constrained_columns: tuple[int, ...],
        generator: np.random.Generator,
    ) -> list[SlicePartition]:
        """
        :param states: The state of every column in every training row.
        :param region: A region.
        :param constrained_columns: The columns the constraints assign.
        :param generator: The source of the order the constraints are tried in.
        :return: Up to :attr:`number_of_constraints` partitions of the rows that satisfy
            a constraint and the partition of the rest, each with at least
            :attr:`minimum_rows` rows (Algorithm 2 of :cite:`dimauro2021random`); none
            if no constraint qualifies.
        """
        assignments, assignment_of_rows, counts = np.unique(
            states[np.ix_(region.rows, constrained_columns)],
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
            return []
        remaining_columns = tuple(
            column for column in region.columns if column not in constrained_columns
        )
        rows_of_partitions = [
            (tuple(assignments[assignment].tolist()), assignment_of_rows == assignment)
            for assignment in accepted
        ] + [(None, ~np.isin(assignment_of_rows, accepted))]
        return [
            SlicePartition(
                rows=region.rows[in_partition],
                constraint=constraint,
                remaining=(
                    SliceRegion(
                        rows=region.rows[in_partition],
                        columns=remaining_columns,
                        depth=region.depth + 1,
                    )
                    if remaining_columns
                    else None
                ),
            )
            for constraint, in_partition in rows_of_partitions
        ]

    def shared_dependency_tree(
        self,
        *,
        roots: list[SliceRegion],
        states: npt.NDArray[np.int64],
        ordering: list[int],
    ) -> SharedDependencyTree:
        """
        :param roots: The roots of the region graphs that share the tree.
        :param states: The state of every column in every training row.
        :param ordering: The order the constrained columns are drawn in.
        :return: The tree of the leaf regions over remaining columns of every graph.
        """
        return SharedDependencyTree.from_leaf_regions(
            leaf_regions=[
                region
                for root in roots
                for region in root.leaf_regions_over_remaining_columns()
            ],
            states=states,
            ordering=ordering,
            conjunction_length=self.conjunction_length,
            conditioned_blocks=max(root.deepest_conditioning() for root in roots),
            mutual_information=self.mutual_information,
        )
