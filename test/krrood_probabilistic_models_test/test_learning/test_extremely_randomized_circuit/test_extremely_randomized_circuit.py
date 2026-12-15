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

from krrood.probabilistic_models.adapters.circuit_representations import (
    CircuitRepresentations,
)
from krrood.probabilistic_models.learning.structure.exceptions import NoRowsToFitError
from krrood.probabilistic_models.learning.structure.extremely_randomized_circuit.extremely_randomized_circuit import (
    LearnExtremelyRandomizedCircuit,
    RegionGraphCompilation,
    SliceRegion,
)
from krrood.probabilistic_models.learning.structure.mutual_information import (
    BinnedMutualInformation,
)
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    ProbabilisticCircuit,
    ProductUnit,
    SumUnit,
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


def region_graph_of_first_component(
    *, learner: LearnExtremelyRandomizedCircuit, bits: DependentBits
) -> SliceRegion:
    """
    :return: The region graph of the first component the learner draws, unordered.
    """
    return learner.random_region_graph(
        states=states_of_rows(learner=learner, bits=bits),
        ordering=list(range(bits.number_of_variables)),
        generator=learner.seed_sequence.children(number=1)[0].random_number_generator(),
    )


def split_regions(*, region: SliceRegion) -> list[SliceRegion]:
    """
    :return: The region and every region below it that is split into partitions.
    """
    if not region.partitions:
        return []
    return [region] + [
        split
        for partition in region.partitions
        if partition.remaining is not None
        for split in split_regions(region=partition.remaining)
    ]


def layered(*, circuit: ProbabilisticCircuit) -> LayeredProbabilisticCircuit:
    """
    :return: The circuit converted into a layered circuit.
    """
    return CircuitRepresentations().convert(
        circuit=circuit, representation=LayeredProbabilisticCircuit
    )


def total_probability(*, circuit: ProbabilisticCircuit, bits: DependentBits) -> float:
    """
    :return: The probability the circuit gives every assignment of the bits, summed.
    """
    return float(
        np.exp(
            logsumexp(
                layered(circuit=circuit).log_likelihood(events=bits.every_assignment())
            )
        )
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
    root = region_graph_of_first_component(learner=learner, bits=bits)

    regions = split_regions(region=root)
    assert regions
    for region in regions:
        region_states = states[np.ix_(region.rows, region.constrained_columns)]
        constraints = [
            partition.constraint
            for partition in region.partitions
            if partition.constraint is not None
        ]
        satisfied = {
            constraint: region.rows[np.all(region_states == constraint, axis=1)]
            for constraint in constraints
        }
        rest = region.rows[
            ~np.isin(region.rows, np.concatenate(list(satisfied.values())))
        ]
        for partition in region.partitions:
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
    root = region_graph_of_first_component(learner=learner, bits=bits)

    for region in split_regions(region=root):
        assert 2 <= len(region.partitions) <= learner.number_of_constraints + 1
        assert [partition.constraint for partition in region.partitions].count(
            None
        ) == 1


def test_remaining_regions_drop_the_constrained_columns(learner, bits):
    """
    The region below a partition is over the columns of its parent that no constraint of
    the parent assigns, and there is none once every column is assigned.
    """
    root = region_graph_of_first_component(learner=learner, bits=bits)

    for region in split_regions(region=root):
        remaining_columns = tuple(
            column
            for column in region.columns
            if column not in region.constrained_columns
        )
        for partition in region.partitions:
            assert (
                partition.remaining is None
                if not remaining_columns
                else partition.remaining.columns == remaining_columns
            )


def test_region_graph_stops_growing_once_leaf_regions_exceed_the_maximum(bits):
    """
    With at most one leaf region, the root is split once and nothing below it.
    """
    learner = LearnExtremelyRandomizedCircuit(minimum_rows=16, maximum_leaf_regions=1)

    root = region_graph_of_first_component(learner=learner, bits=bits)

    assert split_regions(region=root) == [root]


def test_too_few_rows_leave_the_root_a_leaf(bits):
    """
    When no constraint keeps the minimum number of rows on both sides, the root is not
    split.
    """
    learner = LearnExtremelyRandomizedCircuit(minimum_rows=bits.number_of_rows)

    root = region_graph_of_first_component(learner=learner, bits=bits)

    assert root.partitions == []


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

    circuit = learner.learn(variables=bits.variables, data=bits.rows())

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

    assert layered(circuit=circuit).is_deterministic()


def test_structured_decomposable_regions_over_one_scope_are_split_alike(bits):
    """
    With the flag set, every region of every component of an ensemble that is split over
    the same columns is split on the same constrained columns, so the region graphs
    respect one vtree.
    """
    learner = LearnExtremelyRandomizedCircuit(
        minimum_rows=16, structured_decomposable=True, number_of_components=3
    )
    states = states_of_rows(learner=learner, bits=bits)
    ordering = learner.greedy_ordering(states=states)

    roots = [
        learner.random_region_graph(
            states=states,
            ordering=ordering,
            generator=seed_sequence.random_number_generator(),
        )
        for seed_sequence in learner.seed_sequence.children(
            number=learner.number_of_components
        )
    ]

    constrained_columns_of_scopes = {}
    for root in roots:
        for region in split_regions(region=root):
            constrained_columns_of_scopes.setdefault(region.columns, set()).add(
                region.constrained_columns
            )
    assert constrained_columns_of_scopes
    assert all(
        len(constrained) == 1 for constrained in constrained_columns_of_scopes.values()
    )


def test_root_weights_are_the_shares_of_the_partitions_rows(learner, bits):
    """
    The weight of every partition of the root is the share of the root's rows it holds.
    """
    root = region_graph_of_first_component(learner=learner, bits=bits)

    circuit = learner.learn(variables=bits.variables, data=bits.rows())

    shares = [len(partition.rows) / len(root.rows) for partition in root.partitions]
    assert sorted(np.exp(circuit.root.log_weights).tolist()) == pytest.approx(
        sorted(shares)
    )


def test_ensemble_mixes_its_components_with_equal_weights(bits):
    """
    The root of an ensemble weighs each of its components alike.
    """
    learner = LearnExtremelyRandomizedCircuit(minimum_rows=16, number_of_components=3)

    circuit = learner.learn(variables=bits.variables, data=bits.rows())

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
    assert layered(circuit=first).log_likelihood(events=events).tolist() == (
        layered(circuit=second).log_likelihood(events=events).tolist()
    )


def test_univariate_weights_are_the_smoothed_counts(learner, bits):
    """
    A univariate distribution weighs every state by its count in the rows plus the
    smoothing.
    """
    states = states_of_rows(learner=learner, bits=bits)
    compilation = RegionGraphCompilation(
        variable_states=learner.variable_states_of_training_rows(
            variables=bits.variables, data=bits.rows()
        ),
        states=states,
        smoothing=learner.smoothing,
        deterministic=False,
        shared_tree=None,
        mutual_information=BinnedMutualInformation(),
    )
    rows = np.arange(100)

    unit = compilation.univariate_unit(column=0, rows=rows)

    counts = np.bincount(states[rows, 0], minlength=2) + learner.smoothing
    weight_of_children = {
        child: float(np.exp(log_weight))
        for log_weight, child in unit.log_weighted_subcircuits
    }
    assert [
        weight_of_children[compilation.state_leaf(column=0, state=state)]
        for state in range(2)
    ] == pytest.approx((counts / counts.sum()).tolist())


def test_rest_of_a_deterministic_split_is_zero_on_every_constraint(learner, bits):
    """
    The distribution of the rows that satisfy no constraint gives every constraint's
    assignment probability zero and sums to one over the others.
    """
    states = states_of_rows(learner=learner, bits=bits)
    compilation = RegionGraphCompilation(
        variable_states=learner.variable_states_of_training_rows(
            variables=bits.variables, data=bits.rows()
        ),
        states=states,
        smoothing=learner.smoothing,
        deterministic=True,
        shared_tree=None,
        mutual_information=BinnedMutualInformation(),
    )
    constraints = [(0, 0), (1, 1)]

    compilation.unconstrained_assignments_unit(
        columns=(0, 1),
        rows=np.flatnonzero(states[:, 0] != states[:, 1]),
        constraints=constraints,
    )

    assignments = list(itertools.product([0, 1], repeat=2))
    events = DependentBits.hashes_of_bits(bits=np.array(assignments))
    probabilities = np.exp(
        layered(circuit=compilation.circuit).log_likelihood(events=events)
    )
    probability_of_assignments = dict(zip(assignments, probabilities.tolist()))
    assert [probability_of_assignments[constraint] for constraint in constraints] == [
        0.0,
        0.0,
    ]
    assert sum(probability_of_assignments.values()) == pytest.approx(1.0)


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

    circuit = layered(circuit=learner.learn(variables=mixed_variables, data=mixed_rows))

    [intervals, _] = learner.variable_states_of_training_rows(
        variables=mixed_variables, data=mixed_rows
    )
    midpoints = (intervals.bounds[1:] + intervals.bounds[:-1]) / 2
    widths = np.diff(intervals.bounds)
    total = 0.0
    for value in ["0", "1"]:
        rows = np.stack([midpoints, np.full(len(midpoints), hash(value))], axis=1)
        total += float((np.exp(circuit.log_likelihood(events=rows)) * widths).sum())
    assert total == pytest.approx(1.0)


# %% errors


def test_learning_from_no_rows_raises(learner, bits):
    """
    Learning needs at least one row.
    """
    with pytest.raises(NoRowsToFitError):
        learner.learn(variables=bits.variables, data=bits.rows()[:0])
