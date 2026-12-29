"""
Tests of learning extremely randomized probabilistic circuits (XPCs)
:cite:`dimauro2021random` and their ensembles.
"""

from __future__ import annotations

# %% imports
import itertools

import numpy as np
import pytest
from scipy.special import logsumexp
from sortedcontainers import SortedSet

from krrood.probabilistic_models.adapters.circuit_representations import (
    CircuitRepresentations,
)
from krrood.probabilistic_models.learning.structure.exceptions import NoRowsToFitError
from krrood.probabilistic_models.learning.structure.extremely_randomized_circuit.extremely_randomized_circuit import (
    LearnExtremelyRandomizedCircuit,
    RandomConditioningRegionGraph,
    RegionGraphCompilation,
    SliceRegion,
)
from krrood.probabilistic_models.learning.structure.hidden_chow_liu_tree.hidden_chow_liu_tree import (
    ChowLiuTree,
)
from krrood.probabilistic_models.learning.structure.mutual_information import (
    BinnedMutualInformation,
)
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    ProbabilisticCircuit,
    ProductUnit,
    SumUnit,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.product_layer import (
    ProductLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.sum_layer import (
    SumLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.base import (
    UnivariateInputLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.layered_probabilistic_circuit import (
    LayeredProbabilisticCircuit,
)

from ..test_hidden_chow_liu_tree.dependent_bits import DependentBits


# %% fixtures and helpers


@pytest.fixture
def bits() -> DependentBits:
    """
    Six binary variables in three pairs that copy each other.
    """
    return DependentBits()


@pytest.fixture
def learner() -> LearnExtremelyRandomizedCircuit:
    """
    A learner whose regions keep at least 16 rows, so the 600 rows split several times.
    """
    return LearnExtremelyRandomizedCircuit(minimum_rows=16)


def states_of_rows(
    *, learner: LearnExtremelyRandomizedCircuit, bits: DependentBits
) -> np.ndarray:
    """
    :return: The state of every variable in every row of the dataset.
    """
    rows = bits.rows()
    return learner.states_of_rows(
        variable_states=learner.variable_states_of_training_rows(
            variables=bits.variables, data=rows
        ),
        data=rows,
    )


def first_region_graph(
    *, learner: LearnExtremelyRandomizedCircuit, bits: DependentBits
) -> RandomConditioningRegionGraph:
    """
    :return: The region graph of the first component the learner draws.
    """
    return learner.random_region_graphs(
        variables=bits.variables, states=states_of_rows(learner=learner, bits=bits)
    )[0]


def split_regions(*, region_graph: RandomConditioningRegionGraph) -> list[SliceRegion]:
    """
    :return: The regions of the graph that are split into partitions.
    """
    return [
        region
        for region in region_graph.regions()
        if isinstance(region, SliceRegion) and region_graph.successors(node=region)
    ]


def node_circuit(*, circuit: LayeredProbabilisticCircuit) -> ProbabilisticCircuit:
    """
    :return: The circuit with one node per unit.
    """
    return CircuitRepresentations().convert(
        circuit=circuit, representation=ProbabilisticCircuit
    )


def total_probability(
    *, circuit: LayeredProbabilisticCircuit, bits: DependentBits
) -> float:
    """
    :return: The probability the circuit gives every assignment of the bits, summed.
    """
    return float(
        np.exp(logsumexp(circuit.log_likelihood(events=bits.every_assignment())))
    )


# %% random region graph


def test_partitions_hold_the_rows_satisfying_their_constraint_and_the_rest(
    learner, bits
):
    """
    Every partition holds exactly the rows of its region whose constrained columns take
    its constraint's states; the rest holds the rows that satisfy none, and every
    partition keeps at least the minimum number of rows.
    """
    states = states_of_rows(learner=learner, bits=bits)
    region_graph = first_region_graph(learner=learner, bits=bits)

    regions = split_regions(region_graph=region_graph)
    assert regions
    for region in regions:
        partitions = region_graph.successors(node=region)
        constrained_columns = region_graph.columns(
            region=region_graph.constrained_region(partition=partitions[0])
        )
        region_states = states[np.ix_(region.rows, constrained_columns)]
        satisfied = {
            partition.constraint: region.rows[
                np.all(region_states == partition.constraint, axis=1)
            ]
            for partition in partitions
            if partition.constraint is not None
        }
        rest = region.rows[
            ~np.isin(region.rows, np.concatenate(list(satisfied.values())))
        ]
        for partition in partitions:
            expected = (
                rest
                if partition.constraint is None
                else satisfied[partition.constraint]
            )
            assert sorted(partition.rows.tolist()) == sorted(expected.tolist())
            assert len(partition.rows) >= learner.minimum_rows


def test_a_region_has_at_most_one_partition_per_constraint_and_the_rest(learner, bits):
    """
    A split region has between two and the number of constraints plus one partitions,
    exactly one of them the rest.
    """
    region_graph = first_region_graph(learner=learner, bits=bits)

    for region in split_regions(region_graph=region_graph):
        partitions = region_graph.successors(node=region)
        assert 2 <= len(partitions) <= learner.number_of_constraints + 1
        assert [partition.constraint for partition in partitions].count(None) == 1


def test_a_partition_splits_its_region_into_constrained_and_remaining_variables(
    learner, bits
):
    """
    Below every partition, the region over the constrained variables and the region over
    the rest together cover the variables of the split region, without overlap; there is
    no region over the rest once every variable is constrained.
    """
    region_graph = first_region_graph(learner=learner, bits=bits)

    for region in split_regions(region_graph=region_graph):
        for partition in region_graph.successors(node=region):
            constrained = region_graph.constrained_region(partition=partition)
            remaining = region_graph.remaining_region(partition=partition)
            remaining_variables = (
                SortedSet() if remaining is None else remaining.variables
            )
            assert len(constrained.variables) == learner.conjunction_length
            assert not set(constrained.variables) & set(remaining_variables)
            assert constrained.variables | remaining_variables == region.variables


def test_region_graph_stops_growing_once_leaf_regions_exceed_the_maximum(bits):
    """
    With at most one leaf region, the root is split once and nothing below it.
    """
    learner = LearnExtremelyRandomizedCircuit(minimum_rows=16, maximum_leaf_regions=1)

    region_graph = first_region_graph(learner=learner, bits=bits)

    assert split_regions(region_graph=region_graph) == [region_graph.root]


def test_too_few_rows_leave_the_root_a_leaf(bits):
    """
    When no constraint keeps the minimum number of rows on both sides, the root is not
    split.
    """
    learner = LearnExtremelyRandomizedCircuit(minimum_rows=bits.number_of_rows)

    region_graph = first_region_graph(learner=learner, bits=bits)

    assert region_graph.successors(node=region_graph.root) == []


def test_structured_decomposable_regions_over_one_scope_are_split_alike(bits):
    """
    With the flag set, every region of every component of an ensemble that is split over
    the same variables is split on the same constrained variables, so the region graphs
    respect one vtree.
    """
    learner = LearnExtremelyRandomizedCircuit(
        minimum_rows=16, structured_decomposable=True, number_of_components=3
    )

    region_graphs = learner.random_region_graphs(
        variables=bits.variables, states=states_of_rows(learner=learner, bits=bits)
    )

    constrained_of_scopes = {}
    for region_graph in region_graphs:
        for region in split_regions(region_graph=region_graph):
            constrained = region_graph.constrained_region(
                partition=region_graph.successors(node=region)[0]
            )
            constrained_of_scopes.setdefault(tuple(region.variables), set()).add(
                tuple(constrained.variables)
            )
    assert constrained_of_scopes
    assert all(len(constrained) == 1 for constrained in constrained_of_scopes.values())


# %% compilation


@pytest.mark.parametrize("structured_decomposable", [False, True])
@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("number_of_components", [1, 3])
def test_learned_circuit_sums_to_one_over_every_assignment(
    bits, deterministic, structured_decomposable, number_of_components
):
    """
    Every variant of the learned circuit is a distribution over the bits.
    """
    learner = LearnExtremelyRandomizedCircuit(
        minimum_rows=16,
        deterministic=deterministic,
        structured_decomposable=structured_decomposable,
        number_of_components=number_of_components,
    )

    circuit = learner.learn(variables=bits.variables, data=bits.rows())

    assert total_probability(circuit=circuit, bits=bits) == pytest.approx(1.0)


@pytest.mark.parametrize("deterministic", [False, True])
def test_learned_circuit_is_smooth_and_decomposable(bits, deterministic):
    """
    Every sum unit's children share one scope and every product unit's children have
    disjoint scopes.
    """
    learner = LearnExtremelyRandomizedCircuit(
        minimum_rows=16, deterministic=deterministic
    )

    circuit = node_circuit(
        circuit=learner.learn(variables=bits.variables, data=bits.rows())
    )

    for unit in circuit.nodes():
        if isinstance(unit, SumUnit):
            scopes = {tuple(child.variables) for child in unit.subcircuits}
            assert len(scopes) == 1
        if isinstance(unit, ProductUnit):
            assert unit.is_decomposable()


def test_deterministic_circuit_has_only_deterministic_sums(bits):
    """
    With the flag set, at most one child of every sum unit is positive for any row.
    """
    learner = LearnExtremelyRandomizedCircuit(minimum_rows=16, deterministic=True)

    circuit = learner.learn(variables=bits.variables, data=bits.rows())

    assert circuit.is_deterministic()


def test_root_weights_are_the_shares_of_the_partitions_rows(learner, bits):
    """
    The weight of every partition of the root is the share of the root's rows it holds.
    """
    region_graph = first_region_graph(learner=learner, bits=bits)

    circuit = node_circuit(
        circuit=learner.learn(variables=bits.variables, data=bits.rows())
    )

    root = region_graph.root
    shares = [
        len(partition.rows) / len(root.rows)
        for partition in region_graph.successors(node=root)
    ]
    assert sorted(np.exp(circuit.root.log_weights).tolist()) == pytest.approx(
        sorted(shares)
    )


def test_ensemble_mixes_its_components_with_equal_weights(bits):
    """
    The root of an ensemble weighs each of its components alike.
    """
    learner = LearnExtremelyRandomizedCircuit(minimum_rows=16, number_of_components=3)

    circuit = node_circuit(
        circuit=learner.learn(variables=bits.variables, data=bits.rows())
    )

    assert np.exp(circuit.root.log_weights).tolist() == pytest.approx(
        [1 / learner.number_of_components] * learner.number_of_components
    )


def test_learning_twice_with_one_seed_gives_the_same_circuit(learner, bits):
    """
    All randomness comes from the learner's seed sequence.
    """
    first = learner.learn(variables=bits.variables, data=bits.rows())
    second = learner.learn(variables=bits.variables, data=bits.rows())

    events = bits.every_assignment()
    assert first.log_likelihood(events=events).tolist() == (
        second.log_likelihood(events=events).tolist()
    )


def compilation_of_bits(
    *,
    learner: LearnExtremelyRandomizedCircuit,
    bits: DependentBits,
    deterministic: bool,
) -> RegionGraphCompilation:
    """
    :return: The compilation of region graphs over the bits with the learner's
        smoothing.
    """
    return RegionGraphCompilation(
        variable_states=learner.variable_states_of_training_rows(
            variables=bits.variables, data=bits.rows()
        ),
        states=states_of_rows(learner=learner, bits=bits),
        smoothing=learner.smoothing,
        deterministic=deterministic,
        shared_tree=None,
        mutual_information=BinnedMutualInformation(),
    )


def test_univariate_distribution_is_the_smoothed_counts(learner, bits):
    """
    A univariate distribution gives every state its count in the rows plus the
    smoothing, normalized.
    """
    compilation = compilation_of_bits(learner=learner, bits=bits, deterministic=False)
    rows = np.arange(100)

    layer = compilation.univariate_layer(column=0, rows=rows)

    circuit = LayeredProbabilisticCircuit(
        variables=SortedSet(bits.variables[:1]), root=layer
    )
    counts = np.bincount(compilation.states[rows, 0], minlength=2) + learner.smoothing
    events = DependentBits.rows_of_bits(bits=np.array([[0], [1]]))
    assert np.exp(circuit.log_likelihood(events=events)).tolist() == pytest.approx(
        (counts / counts.sum()).tolist()
    )


def test_rest_of_a_deterministic_split_is_zero_on_every_constraint(learner, bits):
    """
    The distribution of the rows that satisfy no constraint gives every constraint's
    assignment probability zero and sums to one over the others.
    """
    compilation = compilation_of_bits(learner=learner, bits=bits, deterministic=True)
    states = compilation.states
    constraints = [(0, 0), (1, 1)]

    layer = compilation.unconstrained_assignments_layer(
        columns=(0, 1),
        rows=np.flatnonzero(states[:, 0] != states[:, 1]),
        constraints=constraints,
    )

    circuit = LayeredProbabilisticCircuit(
        variables=SortedSet(bits.variables[:2]), root=layer
    )
    assignments = list(itertools.product([0, 1], repeat=2))
    probabilities = np.exp(
        circuit.log_likelihood(
            events=DependentBits.rows_of_bits(bits=np.array(assignments))
        )
    )
    probability_of_assignments = dict(zip(assignments, probabilities.tolist()))
    assert [probability_of_assignments[constraint] for constraint in constraints] == [
        0.0,
        0.0,
    ]
    assert sum(probability_of_assignments.values()) == pytest.approx(1.0)


@pytest.mark.parametrize("deterministic", [False, True])
def test_every_leaf_of_a_state_is_in_the_circuit_once(bits, deterministic):
    """
    However many trees, univariate distributions and point masses use a variable, the
    circuit holds the leaf of each of its states once.
    """
    learner = LearnExtremelyRandomizedCircuit(
        minimum_rows=16, deterministic=deterministic, number_of_components=3
    )

    circuit = learner.learn(variables=bits.variables, data=bits.rows())

    [leaf_layer] = [
        layer
        for layer in circuit.root.all_layers()
        if isinstance(layer, UnivariateInputLayer)
    ]
    variable_states = learner.variable_states_of_training_rows(
        variables=bits.variables, data=bits.rows()
    )
    assert leaf_layer.number_of_nodes == sum(
        states.number_of_states for states in variable_states
    )


def test_a_tree_has_one_product_and_one_sum_layer_per_depth(learner, bits):
    """
    The variables of one depth of a Chow-Liu tree share their layers: a star over the
    six bits, of depth one, is two product and two sum layers over the leaves.
    """
    compilation = compilation_of_bits(learner=learner, bits=bits, deterministic=False)
    columns = tuple(range(bits.number_of_variables))
    star = ChowLiuTree(
        parents=np.array([-1] + [0] * (len(columns) - 1)),
        order=np.arange(len(columns)),
    )

    root = star.build_layers(
        parameters=compilation.smoothed_transitions(
            columns=columns, rows=np.arange(bits.number_of_rows)
        )
    )

    layer_types = [type(layer) for layer in root.all_layers()]
    assert layer_types.count(ProductLayer) == 2
    assert layer_types.count(SumLayer) == 2


# %% greedy ordering


def test_greedy_ordering_puts_copied_pairs_into_one_block(bits):
    """
    With constraints over two columns, every block of the ordering is a variable and the
    variable that copies it.
    """
    learner = LearnExtremelyRandomizedCircuit(conjunction_length=2)

    ordering = learner.greedy_ordering(
        states=states_of_rows(learner=learner, bits=bits)
    )

    blocks = {
        frozenset(ordering[start : start + 2]) for start in range(0, len(ordering), 2)
    }
    assert blocks == bits.copied_pairs


# %% continuous variables


def test_learned_circuit_over_mixed_variables_is_a_density(mixed_rows, mixed_variables):
    """
    Over a continuous variable and a bit, the learned circuit integrates to one, being
    constant within every interval of the continuous variable.
    """
    learner = LearnExtremelyRandomizedCircuit(
        minimum_rows=50, conjunction_length=1, number_of_intervals=8
    )

    circuit = learner.learn(variables=mixed_variables, data=mixed_rows)

    [intervals, _] = learner.variable_states_of_training_rows(
        variables=mixed_variables, data=mixed_rows
    )
    midpoints = (intervals.bounds[1:] + intervals.bounds[:-1]) / 2
    widths = np.diff(intervals.bounds)
    total = 0.0
    for value in [0, 1]:
        rows = np.stack([midpoints, np.full(len(midpoints), value)], axis=1)
        total += float((np.exp(circuit.log_likelihood(events=rows)) * widths).sum())
    assert total == pytest.approx(1.0)


# %% errors


def test_learning_from_no_rows_raises(learner, bits):
    """
    Learning needs at least one row.
    """
    with pytest.raises(NoRowsToFitError):
        learner.learn(variables=bits.variables, data=bits.rows()[:0])
