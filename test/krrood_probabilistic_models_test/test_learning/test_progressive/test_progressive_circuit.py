"""
Tests of progressive circuits, which learn one column of weights per task.
"""

from __future__ import annotations

from enum import IntEnum

import numpy as np
import pytest
from krrood.random_events.interval import closed
from krrood.random_events.set import Set
from krrood.random_events.variable import Continuous, Symbolic

from krrood.probabilistic_models.distributions.distributions import SymbolicDistribution
from krrood.probabilistic_models.distributions.gaussian import (
    GaussianDistribution,
    TruncatedGaussianDistribution,
)
from krrood.probabilistic_models.distributions.uniform import UniformDistribution
from krrood.probabilistic_models.learning.parameters.expectation_maximization.exceptions import (
    UnsupportedLeafDistributionError,
)
from krrood.probabilistic_models.learning.parameters.expectation_maximization.expectation_maximization import (
    ExpectationMaximization,
    MaximizationRegularization,
)
from krrood.probabilistic_models.learning.structure.progressive.exceptions import (
    ColumnStructureMismatchError,
    EarlierColumnShareOutOfRangeError,
    UnregisteredColumnError,
)
from krrood.probabilistic_models.learning.structure.progressive.expectation_maximization import (
    ProgressiveExpectationMaximization,
)
from krrood.probabilistic_models.learning.structure.progressive.progressive_circuit import (
    AlignedUnits,
    CircuitColumn,
    ProgressiveProbabilisticCircuit,
)
from krrood.probabilistic_models.probabilistic_circuit.rx.helper import fully_factorized
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    LeafUnit,
    ProbabilisticCircuit,
    ProductUnit,
    SumUnit,
    leaf,
)
from krrood.probabilistic_models.utils import MissingDict


# %% helpers
class Color(IntEnum):
    """
    Symbols of a symbolic test variable.
    """

    RED = 0
    BLUE = 1


def _make_factorized_template(*variable_names: str) -> ProbabilisticCircuit:
    """
    A product of one standard Gaussian leaf per variable.
    """
    return fully_factorized([Continuous(name=name) for name in variable_names])


def _make_mixture_template(*variable_names: str) -> ProbabilisticCircuit:
    """
    A uniform mixture of two factorized Gaussian products.
    """
    circuit = ProbabilisticCircuit()
    sum_root = SumUnit(probabilistic_circuit=circuit)
    for _ in range(2):
        component = _make_factorized_template(*variable_names)
        mounted_units = circuit.mount(other=component.root)
        sum_root.add_subcircuit(
            subcircuit=mounted_units[component.root.index], log_weight=0.0
        )
    sum_root.normalize()
    return circuit


def _gaussian_leaves(
    progressive_circuit: ProgressiveProbabilisticCircuit, column: CircuitColumn
) -> list[LeafUnit]:
    """
    The Gaussian leaf units of a column.
    """
    return [
        unit
        for unit in progressive_circuit.units_of(column=column)
        if isinstance(unit, LeafUnit)
        and isinstance(unit.distribution, GaussianDistribution)
    ]


def _sum_unit_weights(
    progressive_circuit: ProgressiveProbabilisticCircuit, column: CircuitColumn
) -> dict[int, list[float]]:
    """
    The log weights of every sum unit of a column, keyed by unit index.
    """
    return {
        unit.index: [float(weight) for weight, _ in unit.log_weighted_subcircuits]
        for unit in progressive_circuit.units_of(column=column)
        if isinstance(unit, SumUnit)
    }


def _column_log_likelihood(
    progressive_circuit: ProgressiveProbabilisticCircuit,
    column: CircuitColumn,
    data: np.ndarray,
) -> np.ndarray:
    """
    The per-sample log-likelihood computed at the root of a column.
    """
    progressive_circuit.circuit.log_likelihood(events=data)
    return np.array(column.root.result_of_current_query)


# %% circuit column
def test_column_owns_every_unit_of_its_root():
    template = _make_mixture_template("x", "y")

    column = CircuitColumn(task_name="task-a", root=template.root)

    assert column.unit_indices == frozenset(unit.index for unit in template.nodes())


# %% progressive circuit initialization
def test_progressive_circuit_starts_without_columns():
    template = _make_factorized_template("x", "y")

    progressive_circuit = ProgressiveProbabilisticCircuit(template=template)

    assert progressive_circuit.template is template
    assert progressive_circuit.columns == []


def test_progressive_circuit_leaves_template_unchanged():
    template = ProbabilisticCircuit()
    outer_sum = SumUnit(probabilistic_circuit=template)
    inner_mixture = _make_mixture_template("x", "y")
    mounted_units = template.mount(other=inner_mixture.root)
    outer_sum.add_subcircuit(
        subcircuit=mounted_units[inner_mixture.root.index], log_weight=0.0
    )
    unit_count = len(template.nodes())

    progressive_circuit = ProgressiveProbabilisticCircuit(template=template)
    progressive_circuit.add_column(task_name="task-a")

    assert len(template.nodes()) == unit_count


# %% adding columns
def test_add_column_registers_column_below_normalized_root():
    progressive_circuit = ProgressiveProbabilisticCircuit(
        template=_make_factorized_template("x", "y")
    )

    column = progressive_circuit.add_column(task_name="task-a")

    assert progressive_circuit.columns == [column]
    assert progressive_circuit.circuit.root is progressive_circuit.root
    assert progressive_circuit.circuit.has_edge(
        parent=progressive_circuit.root, child=column.root
    )
    assert progressive_circuit.root.is_normalized()


def test_restrict_root_to_gives_whole_root_weight_to_column():
    progressive_circuit = ProgressiveProbabilisticCircuit(
        template=_make_factorized_template("x", "y")
    )
    column = progressive_circuit.add_column(task_name="task-a")
    other_column = progressive_circuit.add_column(task_name="task-b")

    progressive_circuit.restrict_root_to(column=column)

    graph = progressive_circuit.circuit.graph
    assert graph.get_edge_data(progressive_circuit.root.index, column.root.index) == 0.0
    assert (
        graph.get_edge_data(progressive_circuit.root.index, other_column.root.index)
        == -np.inf
    )


def test_restrict_root_to_rejects_unregistered_column():
    progressive_circuit = ProgressiveProbabilisticCircuit(
        template=_make_factorized_template("x")
    )
    foreign_column = ProgressiveProbabilisticCircuit(
        template=_make_factorized_template("x")
    ).add_column(task_name="task-a")

    with pytest.raises(UnregisteredColumnError):
        progressive_circuit.restrict_root_to(column=foreign_column)


def test_new_column_reads_from_earlier_column():
    progressive_circuit = ProgressiveProbabilisticCircuit(
        template=_make_mixture_template("x", "y")
    )
    earlier_column = progressive_circuit.add_column(task_name="task-a")

    column = progressive_circuit.add_column(task_name="task-b")

    assert progressive_circuit.circuit.has_edge(
        parent=column.root, child=earlier_column.root
    )
    assert not progressive_circuit.circuit.has_edge(
        parent=earlier_column.root, child=column.root
    )
    assert column.root.is_normalized()


def test_new_column_reads_from_every_earlier_column():
    progressive_circuit = ProgressiveProbabilisticCircuit(
        template=_make_mixture_template("x", "y")
    )
    earlier_columns = [
        progressive_circuit.add_column(task_name="task-a"),
        progressive_circuit.add_column(task_name="task-b"),
    ]

    column = progressive_circuit.add_column(task_name="task-c")

    template_child_count = len(progressive_circuit.template.root.subcircuits)
    assert len(column.root.subcircuits) == template_child_count + len(earlier_columns)
    for earlier_column in earlier_columns:
        assert progressive_circuit.circuit.has_edge(
            parent=column.root, child=earlier_column.root
        )


def test_new_column_splits_start_weights_between_own_children_and_earlier_columns():
    progressive_circuit = ProgressiveProbabilisticCircuit(
        template=_make_mixture_template("x", "y")
    )
    earlier_columns = [
        progressive_circuit.add_column(task_name="task-a"),
        progressive_circuit.add_column(task_name="task-b"),
    ]

    column = progressive_circuit.add_column(task_name="task-c")

    share = progressive_circuit.earlier_column_share
    template_weights = [
        float(np.exp(log_weight))
        for log_weight, _ in progressive_circuit.template.root.log_weighted_subcircuits
    ]
    earlier_roots = {earlier_column.root for earlier_column in earlier_columns}
    own_weights = [
        float(np.exp(log_weight))
        for log_weight, child in column.root.log_weighted_subcircuits
        if child not in earlier_roots
    ]
    assert own_weights == pytest.approx(
        [weight * (1 - share) for weight in template_weights]
    )
    for earlier_column in earlier_columns:
        log_weight = progressive_circuit.circuit.graph.get_edge_data(
            column.root.index, earlier_column.root.index
        )
        assert np.exp(log_weight) == pytest.approx(share / len(earlier_columns))


def test_first_column_keeps_template_start_weights():
    progressive_circuit = ProgressiveProbabilisticCircuit(
        template=_make_mixture_template("x", "y")
    )

    column = progressive_circuit.add_column(task_name="task-a")

    assert [
        float(log_weight) for log_weight, _ in column.root.log_weighted_subcircuits
    ] == pytest.approx(
        [
            float(log_weight)
            for log_weight, _ in progressive_circuit.template.root.log_weighted_subcircuits
        ]
    )


def test_new_column_without_earlier_column_share_is_independent_of_earlier_columns():
    progressive_circuit = ProgressiveProbabilisticCircuit(
        template=_make_mixture_template("x", "y"), earlier_column_share=0.0
    )
    earlier_column = progressive_circuit.add_column(task_name="task-a")

    column = progressive_circuit.add_column(task_name="task-b")

    assert not progressive_circuit.circuit.has_edge(
        parent=column.root, child=earlier_column.root
    )
    assert [
        float(log_weight) for log_weight, _ in column.root.log_weighted_subcircuits
    ] == pytest.approx(
        [
            float(log_weight)
            for log_weight, _ in progressive_circuit.template.root.log_weighted_subcircuits
        ]
    )


@pytest.mark.parametrize("earlier_column_share", [-0.1, 1.0, 1.5])
def test_progressive_circuit_rejects_earlier_column_share_outside_zero_to_one(
    earlier_column_share: float,
):
    with pytest.raises(EarlierColumnShareOutOfRangeError) as error:
        ProgressiveProbabilisticCircuit(
            template=_make_mixture_template("x", "y"),
            earlier_column_share=earlier_column_share,
        )

    assert error.value.earlier_column_share == earlier_column_share


def test_adding_column_leaves_earlier_column_unchanged():
    progressive_circuit = ProgressiveProbabilisticCircuit(
        template=_make_mixture_template("x", "y")
    )
    earlier_column = progressive_circuit.add_column(task_name="task-a")
    weights_before = _sum_unit_weights(progressive_circuit, earlier_column)

    progressive_circuit.add_column(task_name="task-b")

    assert _sum_unit_weights(progressive_circuit, earlier_column) == weights_before


def test_add_column_rejects_changed_template_before_changing_circuit():
    progressive_circuit = ProgressiveProbabilisticCircuit(
        template=_make_mixture_template("x", "y")
    )
    progressive_circuit.add_column(task_name="task-a")
    template = progressive_circuit.template
    template_root = template.root
    extra_component = _make_factorized_template("x", "y")
    mounted_units = template.mount(other=extra_component.root)
    template_root.add_subcircuit(
        subcircuit=mounted_units[extra_component.root.index], log_weight=0.0
    )
    graph = progressive_circuit.circuit.graph
    unit_count_before = graph.num_nodes()
    edge_count_before = graph.num_edges()

    with pytest.raises(ColumnStructureMismatchError):
        progressive_circuit.add_column(task_name="task-b")

    assert graph.num_nodes() == unit_count_before
    assert graph.num_edges() == edge_count_before


# %% aligned units
def test_aligned_units_pair_every_unit_of_both_columns():
    progressive_circuit = ProgressiveProbabilisticCircuit(
        template=_make_mixture_template("x", "y")
    )
    earlier_column = progressive_circuit.add_column(task_name="task-a")
    column = progressive_circuit.add_column(task_name="task-b")

    aligned_units = list(
        progressive_circuit.aligned_units(left=column, right=earlier_column)
    )

    assert aligned_units[0] == AlignedUnits(left=column.root, right=earlier_column.root)
    assert {aligned.left for aligned in aligned_units} == progressive_circuit.units_of(
        column=column
    )
    assert {aligned.right for aligned in aligned_units} == progressive_circuit.units_of(
        column=earlier_column
    )


def test_aligned_units_rejects_different_unit_types():
    product_template = _make_factorized_template("x")
    sum_template = _make_mixture_template("x")
    progressive_circuit = ProgressiveProbabilisticCircuit(template=product_template)

    with pytest.raises(ColumnStructureMismatchError):
        list(
            progressive_circuit.aligned_units(
                left=CircuitColumn(task_name="task-a", root=product_template.root),
                right=CircuitColumn(task_name="task-b", root=sum_template.root),
            )
        )


def test_aligned_units_rejects_different_scopes():
    left_template = _make_factorized_template("x", "y")
    right_template = _make_factorized_template("x", "z")
    progressive_circuit = ProgressiveProbabilisticCircuit(template=left_template)

    with pytest.raises(ColumnStructureMismatchError):
        list(
            progressive_circuit.aligned_units(
                left=CircuitColumn(task_name="task-a", root=left_template.root),
                right=CircuitColumn(task_name="task-b", root=right_template.root),
            )
        )


def test_aligned_units_rejects_different_child_counts():
    two_component_template = _make_mixture_template("x")
    three_component_template = _make_mixture_template("x")
    three_component_root = three_component_template.root
    extra_component = _make_factorized_template("x")
    mounted_units = three_component_template.mount(other=extra_component.root)
    three_component_root.add_subcircuit(
        subcircuit=mounted_units[extra_component.root.index], log_weight=0.0
    )
    progressive_circuit = ProgressiveProbabilisticCircuit(
        template=two_component_template
    )

    with pytest.raises(ColumnStructureMismatchError):
        list(
            progressive_circuit.aligned_units(
                left=CircuitColumn(
                    task_name="task-a", root=two_component_template.root
                ),
                right=CircuitColumn(task_name="task-b", root=three_component_root),
            )
        )


# %% column units
def test_units_of_columns_are_disjoint():
    progressive_circuit = ProgressiveProbabilisticCircuit(
        template=_make_mixture_template("x", "y")
    )
    earlier_column = progressive_circuit.add_column(task_name="task-a")
    column = progressive_circuit.add_column(task_name="task-b")

    assert progressive_circuit.units_of(column=column).isdisjoint(
        progressive_circuit.units_of(column=earlier_column)
    )


# %% learning
def test_learnable_units_are_column_units():
    progressive_circuit = ProgressiveProbabilisticCircuit(
        template=_make_mixture_template("x", "y")
    )
    progressive_circuit.add_column(task_name="task-a")
    column = progressive_circuit.add_column(task_name="task-b")
    column_units = progressive_circuit.units_of(column=column)

    learnable_units = ProgressiveExpectationMaximization(
        progressive_circuit=progressive_circuit
    ).learnable_units(column=column)

    assert learnable_units.sum_units == {
        unit for unit in column_units if isinstance(unit, SumUnit)
    }
    assert learnable_units.leaf_units == {
        unit for unit in column_units if isinstance(unit, LeafUnit)
    }


def test_learn_fits_gaussian_leaf_to_data_of_single_column():
    progressive_circuit = ProgressiveProbabilisticCircuit(
        template=_make_factorized_template("x")
    )
    column = progressive_circuit.add_column(task_name="task-a")
    data = np.random.default_rng(42).normal(loc=5.0, scale=0.5, size=(100, 1))

    ProgressiveExpectationMaximization(progressive_circuit=progressive_circuit).learn(
        data=data, column=column
    )

    [gaussian_leaf] = _gaussian_leaves(progressive_circuit, column)
    assert gaussian_leaf.distribution.location == pytest.approx(np.mean(data))
    assert gaussian_leaf.distribution.scale == pytest.approx(np.std(data))


def test_learn_floors_gaussian_variance_at_minimum_gaussian_variance():
    """
    A column learned on constant data keeps the Gaussian variance of its leaf at the
    minimum the regularization of the expectation maximization sets.
    """
    progressive_circuit = ProgressiveProbabilisticCircuit(
        template=_make_factorized_template("x")
    )
    column = progressive_circuit.add_column(task_name="task-a")
    expectation_maximization = ExpectationMaximization(
        regularization=MaximizationRegularization(minimum_gaussian_variance=0.25)
    )
    learner = ProgressiveExpectationMaximization(
        progressive_circuit=progressive_circuit,
        expectation_maximization=expectation_maximization,
    )

    learner.learn(data=np.full((10, 1), 3.0), column=column)

    [gaussian_leaf] = _gaussian_leaves(progressive_circuit, column)
    assert gaussian_leaf.distribution.scale == pytest.approx(
        np.sqrt(expectation_maximization.regularization.minimum_gaussian_variance)
    )


def test_learn_fits_symbolic_leaf_to_data_of_single_column():
    color = Symbolic(name="color", domain=Set.from_iterable(iterable=Color))
    template = ProbabilisticCircuit()
    leaf(
        SymbolicDistribution.from_probabilities_of_elements(
            variable=color, probabilities={Color.RED: 0.5, Color.BLUE: 0.5}
        ),
        template,
    )
    progressive_circuit = ProgressiveProbabilisticCircuit(template=template)
    column = progressive_circuit.add_column(task_name="task-a")
    red, blue = (
        color.domain.element_indices[value] for value in (Color.RED, Color.BLUE)
    )
    data = np.array([[red], [red], [blue], [red]])

    ProgressiveExpectationMaximization(progressive_circuit=progressive_circuit).learn(
        data=data, column=column
    )

    [symbolic_leaf] = progressive_circuit.units_of(column=column)
    assert symbolic_leaf.distribution.probabilities[red] == pytest.approx(
        np.mean(data[:, 0] == red)
    )


def test_learn_increases_likelihood():
    progressive_circuit = ProgressiveProbabilisticCircuit(
        template=_make_mixture_template("x", "y")
    )
    column = progressive_circuit.add_column(task_name="task-a")
    data = np.random.default_rng(42).normal(loc=5.0, scale=0.5, size=(100, 2))

    history = ProgressiveExpectationMaximization(
        progressive_circuit=progressive_circuit
    ).learn(data=data, column=column, iterations=5)

    assert len(history) == 5
    assert history[-1] > history[0]


def test_learning_new_column_leaves_earlier_column_unchanged():
    progressive_circuit = ProgressiveProbabilisticCircuit(
        template=_make_mixture_template("x", "y")
    )
    learner = ProgressiveExpectationMaximization(
        progressive_circuit=progressive_circuit
    )
    random = np.random.default_rng(0)
    earlier_data = random.normal(loc=0.0, scale=1.0, size=(50, 2))
    earlier_column = progressive_circuit.add_column(task_name="task-a")
    learner.learn(data=earlier_data, column=earlier_column, iterations=3)
    likelihood_before = _column_log_likelihood(
        progressive_circuit, earlier_column, earlier_data
    )
    weights_before = _sum_unit_weights(progressive_circuit, earlier_column)

    column = progressive_circuit.add_column(task_name="task-b")
    learner.learn(
        data=random.normal(loc=10.0, scale=0.2, size=(50, 2)),
        column=column,
        iterations=3,
    )

    np.testing.assert_array_equal(
        _column_log_likelihood(progressive_circuit, earlier_column, earlier_data),
        likelihood_before,
    )
    assert _sum_unit_weights(progressive_circuit, earlier_column) == weights_before


def test_learning_new_column_reuses_earlier_column_that_explains_data():
    progressive_circuit = ProgressiveProbabilisticCircuit(
        template=_make_mixture_template("x", "y")
    )
    learner = ProgressiveExpectationMaximization(
        progressive_circuit=progressive_circuit
    )
    data = np.random.default_rng(0).normal(loc=5.0, scale=0.5, size=(100, 2))
    earlier_column = progressive_circuit.add_column(task_name="task-a")
    learner.learn(data=data, column=earlier_column, iterations=5)
    column = progressive_circuit.add_column(task_name="task-b")
    weight_before = progressive_circuit.circuit.graph.get_edge_data(
        column.root.index, earlier_column.root.index
    )

    learner.learn(data=data, column=column, iterations=1)

    assert (
        progressive_circuit.circuit.graph.get_edge_data(
            column.root.index, earlier_column.root.index
        )
        > weight_before
    )


def test_learning_new_column_trains_it_as_only_model_of_its_task():
    progressive_circuit = ProgressiveProbabilisticCircuit(
        template=_make_mixture_template("x", "y")
    )
    learner = ProgressiveExpectationMaximization(
        progressive_circuit=progressive_circuit
    )
    random = np.random.default_rng(0)
    earlier_column = progressive_circuit.add_column(task_name="task-a")
    learner.learn(data=random.normal(size=(50, 2)), column=earlier_column, iterations=3)
    column = progressive_circuit.add_column(task_name="task-b")
    data = random.normal(loc=10.0, size=(50, 2))
    column_likelihood_before = np.mean(
        _column_log_likelihood(progressive_circuit, column, data)
    )

    history = learner.learn(data=data, column=column, iterations=1)

    assert history[0] == pytest.approx(column_likelihood_before)


def test_learn_sets_sample_count_to_rows_of_last_call():
    progressive_circuit = ProgressiveProbabilisticCircuit(
        template=_make_factorized_template("x")
    )
    column = progressive_circuit.add_column(task_name="task-a")
    learner = ProgressiveExpectationMaximization(
        progressive_circuit=progressive_circuit
    )
    random = np.random.default_rng(0)
    first_data = random.normal(size=(30, 1))
    second_data = random.normal(size=(20, 1))

    learner.learn(data=first_data, column=column, iterations=2)
    learner.learn(data=second_data, column=column, iterations=2)

    assert column.sample_count == len(second_data)


def test_learn_weights_root_edges_by_share_of_samples():
    progressive_circuit = ProgressiveProbabilisticCircuit(
        template=_make_mixture_template("x", "y")
    )
    learner = ProgressiveExpectationMaximization(
        progressive_circuit=progressive_circuit
    )
    random = np.random.default_rng(0)
    earlier_column = progressive_circuit.add_column(task_name="task-a")
    learner.learn(data=random.normal(size=(30, 2)), column=earlier_column, iterations=3)
    column = progressive_circuit.add_column(task_name="task-b")
    learner.learn(
        data=random.normal(loc=10.0, size=(90, 2)), column=column, iterations=3
    )

    total_sample_count = earlier_column.sample_count + column.sample_count
    for learned_column in progressive_circuit.columns:
        log_weight = progressive_circuit.circuit.graph.get_edge_data(
            progressive_circuit.root.index, learned_column.root.index
        )
        assert np.exp(log_weight) == pytest.approx(
            learned_column.sample_count / total_sample_count
        )


def test_add_column_gives_unlearned_column_no_root_weight():
    progressive_circuit = ProgressiveProbabilisticCircuit(
        template=_make_mixture_template("x", "y")
    )
    earlier_column = progressive_circuit.add_column(task_name="task-a")
    ProgressiveExpectationMaximization(progressive_circuit=progressive_circuit).learn(
        data=np.random.default_rng(0).normal(size=(30, 2)), column=earlier_column
    )

    column = progressive_circuit.add_column(task_name="task-b")

    graph = progressive_circuit.circuit.graph
    root_index = progressive_circuit.root.index
    assert graph.get_edge_data(root_index, column.root.index) == -np.inf
    assert graph.get_edge_data(root_index, earlier_column.root.index) == 0.0


def test_add_column_shares_root_equally_before_any_column_is_learned():
    progressive_circuit = ProgressiveProbabilisticCircuit(
        template=_make_mixture_template("x", "y")
    )

    columns = [
        progressive_circuit.add_column(task_name="task-a"),
        progressive_circuit.add_column(task_name="task-b"),
    ]

    graph = progressive_circuit.circuit.graph
    for column in columns:
        log_weight = graph.get_edge_data(
            progressive_circuit.root.index, column.root.index
        )
        assert np.exp(log_weight) == pytest.approx(1 / len(columns))


def test_adding_unlearned_column_leaves_likelihood_of_circuit_unchanged():
    """
    Adding a column that has not been learned yet leaves the likelihood of the circuit
    as it was.
    """
    progressive_circuit = ProgressiveProbabilisticCircuit(
        template=_make_mixture_template("x", "y")
    )
    data = np.random.default_rng(0).normal(size=(30, 2))
    earlier_column = progressive_circuit.add_column(task_name="task-a")
    ProgressiveExpectationMaximization(progressive_circuit=progressive_circuit).learn(
        data=data, column=earlier_column
    )
    likelihood_before = progressive_circuit.circuit.log_likelihood(events=data)

    progressive_circuit.add_column(task_name="task-b")

    np.testing.assert_array_equal(
        progressive_circuit.circuit.log_likelihood(events=data), likelihood_before
    )


def test_learn_rejects_unregistered_column():
    template = _make_factorized_template("x")
    progressive_circuit = ProgressiveProbabilisticCircuit(template=template)
    unregistered_column = CircuitColumn(task_name="ghost", root=template.root)

    with pytest.raises(UnregisteredColumnError):
        ProgressiveExpectationMaximization(
            progressive_circuit=progressive_circuit
        ).learn(data=np.array([[1.0]]), column=unregistered_column)


def test_learn_rejects_unsupported_leaf_distribution():
    template = ProbabilisticCircuit()
    leaf(
        UniformDistribution(
            variable=Continuous(name="x"), interval=closed(0.0, 1.0).simple_sets[0]
        ),
        template,
    )
    progressive_circuit = ProgressiveProbabilisticCircuit(template=template)
    column = progressive_circuit.add_column(task_name="task-a")

    with pytest.raises(UnsupportedLeafDistributionError):
        ProgressiveExpectationMaximization(
            progressive_circuit=progressive_circuit
        ).learn(data=np.array([[0.5]]), column=column)


def test_learn_rejects_truncated_gaussian_leaf():
    truncated_gaussian = TruncatedGaussianDistribution(
        variable=Continuous(name="x"),
        interval=closed(0.0, np.inf).simple_sets[0],
        location=0.0,
        scale=1.0,
    )
    template = ProbabilisticCircuit()
    leaf(truncated_gaussian, template)
    progressive_circuit = ProgressiveProbabilisticCircuit(template=template)
    column = progressive_circuit.add_column(task_name="task-a")

    with pytest.raises(UnsupportedLeafDistributionError) as error:
        ProgressiveExpectationMaximization(
            progressive_circuit=progressive_circuit
        ).learn(data=np.array([[0.5]]), column=column)

    assert error.value.distribution == truncated_gaussian


def test_learn_returns_empty_history_for_empty_data():
    progressive_circuit = ProgressiveProbabilisticCircuit(
        template=_make_factorized_template("x")
    )
    column = progressive_circuit.add_column(task_name="task-a")

    history = ProgressiveExpectationMaximization(
        progressive_circuit=progressive_circuit
    ).learn(data=np.empty((0, 1)), column=column)

    assert history == []


# %% structural properties of layouts
def _make_indicator_variable(name: str, branch_count: int) -> Symbolic:
    """
    A symbolic variable with one unique domain element per mixture branch.
    """
    return Symbolic(
        name=name,
        domain=Set.from_iterable(
            iterable=[f"{name}-{branch_index}" for branch_index in range(branch_count)]
        ),
    )


def _make_indicator_mixture(
    branch_variable: Symbolic, continuous_variables: list[Continuous]
) -> ProbabilisticCircuit:
    """
    A mixture where every branch also carries a unique value of ``branch_variable``, so
    sibling branches never overlap in support and the mixture is deterministic.
    """
    circuit = ProbabilisticCircuit()
    sum_root = SumUnit(probabilistic_circuit=circuit)
    for element in branch_variable.domain.simple_sets:
        product = ProductUnit(probabilistic_circuit=circuit)
        for variable in continuous_variables:
            product.add_subcircuit(
                subcircuit=leaf(
                    GaussianDistribution(variable=variable, location=0.0, scale=1.0),
                    circuit,
                )
            )
        indicator = SymbolicDistribution.from_probabilities_of_elements(
            variable=branch_variable, probabilities={element.element: 1.0}
        )
        product.add_subcircuit(subcircuit=leaf(indicator, circuit))
        sum_root.add_subcircuit(subcircuit=product, log_weight=0.0)
    sum_root.normalize()
    return circuit


def _make_wide_layout() -> ProbabilisticCircuit:
    """
    A single 5-branch mixture spread over 6 continuous variables.
    """
    branch = _make_indicator_variable("wide_branch", branch_count=5)
    variables = [
        Continuous(name=f"wide_x{variable_index}") for variable_index in range(6)
    ]
    return _make_indicator_mixture(branch, variables)


def _make_nested_layout() -> ProbabilisticCircuit:
    """
    A mixture-of-mixtures: one outer branch nests another indicator mixture.
    """
    circuit = ProbabilisticCircuit()
    top_branch = Symbolic(
        name="nested_top", domain=Set.from_iterable(iterable=["outer-0", "outer-1"])
    )
    outer_variables = [
        Continuous(name=f"nested_x{variable_index}") for variable_index in range(3)
    ]
    inner_branch = _make_indicator_variable("nested_inner", branch_count=3)
    inner_variables = [
        Continuous(name=f"nested_y{variable_index}") for variable_index in range(3)
    ]

    sum_root = SumUnit(probabilistic_circuit=circuit)
    products = []
    for top_value in ["outer-0", "outer-1"]:
        product = ProductUnit(probabilistic_circuit=circuit)
        for variable in outer_variables:
            product.add_subcircuit(
                subcircuit=leaf(
                    GaussianDistribution(variable=variable, location=0.0, scale=1.0),
                    circuit,
                )
            )
        product.add_subcircuit(
            subcircuit=leaf(
                SymbolicDistribution.from_probabilities_of_elements(
                    variable=top_branch, probabilities={top_value: 1.0}
                ),
                circuit,
            )
        )
        sum_root.add_subcircuit(subcircuit=product, log_weight=0.0)
        products.append(product)

    inner_mixture = _make_indicator_mixture(inner_branch, inner_variables)
    mounted_units = circuit.mount(other=inner_mixture.root)
    products[1].add_subcircuit(subcircuit=mounted_units[inner_mixture.root.index])
    sum_root.normalize()
    return circuit


def _make_split_layout() -> ProbabilisticCircuit:
    """
    A product of two independent indicator mixtures over disjoint variables.
    """
    circuit = ProbabilisticCircuit()
    root = ProductUnit(probabilistic_circuit=circuit)
    for name, branch_count in [("split_left", 2), ("split_right", 3)]:
        mixture = _make_indicator_mixture(
            _make_indicator_variable(name, branch_count=branch_count),
            [
                Continuous(name=f"{name}_x{variable_index}")
                for variable_index in range(3)
            ],
        )
        mounted_units = circuit.mount(other=mixture.root)
        root.add_subcircuit(subcircuit=mounted_units[mixture.root.index])
    return circuit


def _any_sum_unit(
    progressive_circuit: ProgressiveProbabilisticCircuit, column: CircuitColumn
) -> SumUnit:
    """
    Any one sum unit belonging to the given column.
    """
    return next(
        unit
        for unit in progressive_circuit.units_of(column=column)
        if isinstance(unit, SumUnit)
    )


@pytest.mark.parametrize(
    "make_layout",
    [_make_wide_layout, _make_nested_layout, _make_split_layout],
    ids=["wide", "nested", "split"],
)
def test_edges_between_columns_preserve_decomposability_but_break_determinism(
    make_layout,
):
    template = make_layout()
    assert template.is_decomposable()
    assert template.is_deterministic()

    progressive_circuit = ProgressiveProbabilisticCircuit(template=template)
    progressive_circuit.add_column(task_name="task-a")
    assert progressive_circuit.circuit.is_decomposable()
    assert progressive_circuit.circuit.is_deterministic()

    progressive_circuit.add_column(task_name="task-b")
    progressive_circuit.add_column(task_name="task-c")

    # Edges between columns connect sum units of equal scope and never touch the
    # children of a product unit.
    assert progressive_circuit.circuit.is_decomposable()
    # A sum unit reading from an earlier column gains a child with the same support as
    # its own branches.
    assert not progressive_circuit.circuit.is_deterministic()
    oldest_sum_unit = _any_sum_unit(progressive_circuit, progressive_circuit.columns[0])
    newest_sum_unit = _any_sum_unit(
        progressive_circuit, progressive_circuit.columns[-1]
    )
    assert oldest_sum_unit.is_deterministic()
    assert not newest_sum_unit.is_deterministic()
