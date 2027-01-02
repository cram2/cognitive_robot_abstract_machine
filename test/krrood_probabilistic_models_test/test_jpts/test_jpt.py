"""
Tests of learning joint probability trees.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime
from enum import Enum

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
import sklearn.datasets
from typing_extensions import Any, Self
from krrood.random_events.interval import closed
from krrood.random_events.product_algebra import Event, SimpleEvent
from krrood.random_events.set import Set
from krrood.random_events.sigma_algebra import AbstractCompositeSet
from krrood.random_events.variable import Continuous, Integer, Symbolic, Variable

from krrood.adapters.json_serializer import from_json, to_json
from krrood.probabilistic_models.distributions.distributions import (
    IntegerDistribution,
    SymbolicDistribution,
)
from krrood.probabilistic_models.distributions.gaussian import GaussianDistribution
from krrood.probabilistic_models.learning.exceptions import UnknownValuesError
from krrood.probabilistic_models.learning.structure.exceptions import (
    UnsupportedStructureVariableError,
)
from krrood.probabilistic_models.learning.structure.jpt.jpt import JointProbabilityTree
from krrood.probabilistic_models.learning.structure.jpt.variables import (
    AnnotatedVariable,
    infer_variables_from_dataframe,
)
from krrood.probabilistic_models.learning.structure.nyga_induction import NygaInduction
from krrood.probabilistic_models.probabilistic_circuit.relational.part_learning_methods import (
    PartLearningMethods,
)
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    ProbabilisticCircuit,
    ProductUnit,
    SumUnit,
    leaf,
)


class Letter(Enum):
    """
    The categories of a symbolic column.
    """

    A = 0
    B = 1
    C = 2

    def __hash__(self) -> int:
        return hash(self.value)


# %% annotated variables


@pytest.mark.parametrize(
    "annotated_variable",
    [
        AnnotatedVariable(variable=Integer(name="x"), mean=2, standard_deviation=1),
        AnnotatedVariable(
            variable=Continuous(name="x"),
            mean=2,
            standard_deviation=3,
            minimal_distance=1.0,
            split_penalty_factor=0.1,
            minimum_samples_per_quantile=10,
        ),
        AnnotatedVariable(
            variable=Symbolic(name="x", domain=Set.from_iterable(iterable=Letter))
        ),
    ],
    ids=["integer", "continuous", "symbolic"],
)
def test_annotated_variable_serialization_round_trip(annotated_variable):
    assert from_json(to_json(annotated_variable)) == annotated_variable


# %% inference of variables from a data frame


@pytest.fixture
def mixed_data() -> pd.DataFrame:
    """
    A real, an integer and a symbolic column of 100 rows.
    """
    letters = list(Letter)
    return pd.DataFrame(
        {
            "integer": np.concatenate(
                (
                    np.random.randint(low=0, high=4, size=50),
                    np.random.randint(7, 10, 50),
                )
            ).astype(int),
            "real": np.random.normal(2, 4, 100).astype(np.float32),
            "symbol": [letters[index] for index in np.random.randint(0, 3, 100)],
        }
    )


def test_inferred_variables_are_named_after_their_columns(mixed_data):
    integer, real, symbol = infer_variables_from_dataframe(mixed_data)
    assert integer.variable.name == "integer"
    assert real.variable.name == "real"
    assert symbol.variable.name == "symbol"
    assert real.minimal_distance <= 1.0


def test_a_column_of_unknown_type_is_refused():
    with pytest.raises(ValueError):
        infer_variables_from_dataframe(pd.DataFrame({"time": [datetime.now()]}))


def test_string_dtype_column_is_treated_as_symbolic():
    """
    A column of pandas' string dtype, the default for strings from pandas 3.0 onward,
    whose dtype no longer equals ``object``.
    """
    (annotated_variable,) = infer_variables_from_dataframe(
        pd.DataFrame({"symbol": pd.array(["a", "b", "c"], dtype=pd.StringDtype())})
    )
    assert annotated_variable.variable.name == "symbol"
    assert isinstance(annotated_variable.variable, Symbolic)


# %% joint probability trees


@pytest.fixture
def tree(mixed_data) -> JointProbabilityTree:
    """
    An unfitted tree over the columns of :func:`mixed_data`.
    """
    return JointProbabilityTree(
        annotated_variables=infer_variables_from_dataframe(mixed_data)
    )


def test_unknown_values_are_refused(tree, mixed_data):
    mixed_data.loc[:49, "real"] = np.nan
    with pytest.raises(UnknownValuesError) as refusal:
        tree.fit(data=mixed_data)
    assert [variable.name for variable in refusal.value.variables] == ["real"]


def test_none_is_learned_as_a_state_of_a_symbolic_variable():
    data = pd.DataFrame({"symbol": ["a", None] * 50}, dtype=object)
    circuit = JointProbabilityTree().fit(data=data)
    [symbol] = circuit.variables
    assert set(symbol.domain.all_elements) == {"a", None}
    np.testing.assert_allclose(
        circuit.likelihood(events=np.array([[0.0], [1.0]])), [0.5, 0.5]
    )


def test_leaf_node_has_a_distribution_per_variable(tree, mixed_data):
    leaf_node = tree.create_leaf_node(data=tree.preprocess_data(data=mixed_data))
    assert len(leaf_node.subcircuits) == 3
    assert isinstance(leaf_node.subcircuits[2].distribution, IntegerDistribution)
    assert isinstance(leaf_node.subcircuits[1], SumUnit)
    assert isinstance(leaf_node.subcircuits[0].distribution, SymbolicDistribution)
    likelihood = leaf_node.probabilistic_circuit.likelihood(
        events=tree.preprocess_data(data=mixed_data)
    )
    assert np.all(likelihood > 0)


@dataclass(eq=False, repr=False, kw_only=True)
class VariableWithoutLeafDistribution(Variable):
    """
    A variable of a kind that no leaf distribution is fitted for.
    """

    @property
    def is_numeric(self) -> bool:
        return True

    @classmethod
    def _from_cpp(cls, *, cpp_object: Any) -> Self:
        raise NotImplementedError

    def make_value(self, *, value: Any) -> AbstractCompositeSet:
        raise NotImplementedError


def test_leaf_node_of_a_variable_without_leaf_distribution_is_refused():
    """
    A leaf is fitted only for continuous, symbolic and integer variables.
    """
    tree = JointProbabilityTree(
        annotated_variables=[
            AnnotatedVariable(variable=VariableWithoutLeafDistribution(name="x"))
        ]
    )

    with pytest.raises(UnsupportedStructureVariableError):
        tree.create_leaf_node(data=np.zeros((3, 1)))


def test_leaf_node_splits_continuous_variables_with_their_split_penalty(mixed_data):
    real = mixed_data[["real"]]
    (annotated_variable,) = infer_variables_from_dataframe(
        real, split_penalty_factor=0.0, minimum_samples_per_quantile=1
    )
    tree = JointProbabilityTree(annotated_variables=[annotated_variable])
    data = tree.preprocess_data(data=real)
    leaf_node = tree.create_leaf_node(data=data)
    expected = NygaInduction(
        variable=annotated_variable.variable,
        split_penalty_factor=annotated_variable.split_penalty_factor,
        minimum_samples_per_quantile=annotated_variable.minimum_samples_per_quantile,
    ).fit(data=data[:, 0])
    assert len(leaf_node.subcircuits[0].subcircuits) == len(expected.root.subcircuits)


def test_fit_without_an_improving_split_is_one_leaf(tree, mixed_data):
    tree.minimum_impurity_improvement = 1
    tree.fit(data=mixed_data)
    assert len(tree.root.subcircuits) == 1
    assert tree.root.log_weighted_subcircuits[0][0] == 0.0
    assert len(tree.root.subcircuits[0].subcircuits) == 3


def test_fit_has_at_most_one_leaf_per_minimal_number_of_samples(tree, mixed_data):
    tree.minimum_samples_per_leaf = 10
    circuit = tree.fit(data=mixed_data)
    assert len(circuit.root.subcircuits) <= math.floor(
        len(mixed_data) / tree.minimum_samples_leaf
    )
    assert all(weight > -np.inf for weight, _ in circuit.root.log_weighted_subcircuits)
    assert np.all(circuit.likelihood(events=tree.preprocess_data(data=mixed_data)) > 0)


def seeded_mixed_data(*, seed: int) -> pd.DataFrame:
    """
    The columns of :func:`mixed_data`, drawn from a generator seeded with ``seed``.
    """
    generator = np.random.default_rng(seed)
    letters = list(Letter)
    return pd.DataFrame(
        {
            "integer": np.concatenate(
                (generator.integers(0, 4, 50), generator.integers(7, 10, 50))
            ).astype(int),
            "real": generator.normal(2, 4, 100).astype(np.float32),
            "symbol": [letters[index] for index in generator.integers(0, 3, 100)],
        }
    )


@pytest.mark.parametrize("seed", range(5))
def test_the_leaves_of_a_tree_partition_its_training_rows(seed):
    data = seeded_mixed_data(seed=seed)
    tree = JointProbabilityTree(
        annotated_variables=infer_variables_from_dataframe(data),
        minimum_samples_per_leaf=10,
        keep_sample_indices=True,
    )
    tree.fit(data=data)

    rows = np.concatenate([leaf.sample_indices for leaf in tree.root.subcircuits])
    assert np.array_equal(np.sort(rows), np.arange(len(data)))


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize(
    "columns",
    [
        ["integer"],
        ["real"],
        ["symbol"],
        ["integer", "real"],
        ["integer", "symbol"],
        ["real", "symbol"],
        ["integer", "real", "symbol"],
    ],
)
def test_every_training_row_is_likely_under_the_fitted_tree(seed, columns):
    data = seeded_mixed_data(seed=seed)[columns]
    tree = JointProbabilityTree(
        annotated_variables=infer_variables_from_dataframe(data),
        minimum_samples_per_leaf=10,
    )
    circuit = tree.fit(data=data)

    assert np.all(circuit.likelihood(events=tree.preprocess_data(data=data)) > 0)


@pytest.mark.parametrize("column", ["real", "integer", "symbol"])
def test_a_tree_over_one_variable_is_one_leaf(mixed_data, column):
    data = mixed_data[[column]]
    circuit = JointProbabilityTree(
        annotated_variables=infer_variables_from_dataframe(data)
    ).fit(data=data)
    assert len(circuit.root.subcircuits) == 1


def test_variable_dependencies_to_json(tree):
    names = [variable.name for variable in tree.variables]
    assert tree._variable_dependencies_to_json() == {name: names for name in names}


def test_serialization_round_trip(tree, mixed_data):
    tree.minimum_samples_per_leaf = 10
    tree.fit(data=mixed_data)
    assert from_json(to_json(tree)) == tree


def test_leaves_stay_deterministic_when_data_is_denser_than_tolerance():
    """
    Leaves whose data sits closer to a decision boundary than the tolerance of a Nyga
    distribution reserve the data of the neighbouring leaf instead of overlapping it.
    """
    # smaller than twice the default tolerance at the extremes, so widening both sides
    # by the full tolerance would make them overlap
    gap = 2e-7
    data = pd.DataFrame(
        {
            "x": np.concatenate(
                [
                    np.linspace(0.0, 5.0 - gap / 2, 50),
                    np.linspace(5.0 + gap / 2, 10.0, 50),
                ]
            )
        }
    )
    (variable,) = infer_variables_from_dataframe(data)
    model = JointProbabilityTree(annotated_variables=[variable])
    preprocessed = model.preprocess_data(data=data)
    left_rows, right_rows = preprocessed[:50], preprocessed[50:]

    model.root = SumUnit(probabilistic_circuit=model.probabilistic_circuit)
    model.root.add_subcircuit(
        subcircuit=model.create_leaf_node(data=left_rows, other_data=right_rows),
        log_weight=0.0,
    )
    model.root.add_subcircuit(
        subcircuit=model.create_leaf_node(data=right_rows, other_data=left_rows),
        log_weight=0.0,
    )
    assert model.probabilistic_circuit.is_deterministic()


def test_dependent_continuous_variables_are_split_apart():
    """
    Small *x* always comes with large *y* and vice versa, so a single leaf, which models
    them as independent, is not a fit of this data.
    """
    data = pd.DataFrame(
        {
            "x": np.concatenate([np.linspace(0, 1, 50), np.linspace(10, 11, 50)]),
            "y": np.concatenate([np.linspace(5, 6, 50), np.linspace(-5, -4, 50)]),
        }
    )
    circuit = JointProbabilityTree(minimum_samples_per_leaf=10).fit(data=data)
    assert len(circuit.root.subcircuits) > 1


def test_splitting_stops_once_every_leaf_is_precise_enough():
    """
    A maximum standard deviation is a precision to reach: once every numeric target in a
    node is at least that precise, the node is not split any further.
    """
    generator = np.random.default_rng(0)
    x = generator.uniform(0, 100, 500)
    data = pd.DataFrame({"x": x, "y": x + generator.normal(0, 1, 500)})
    variables = infer_variables_from_dataframe(data)
    for variable in variables:
        variable.maximum_standard_deviation = 5

    circuit = JointProbabilityTree(
        minimum_samples_per_leaf=20, keep_sample_indices=True
    ).fit(data=data, variables=variables)
    unlimited = JointProbabilityTree(minimum_samples_per_leaf=20).fit(data=data)

    for leaf_node in circuit.root.subcircuits:
        assert data.iloc[leaf_node.sample_indices].std().max() <= 5
    assert len(circuit.root.subcircuits) < len(unlimited.root.subcircuits)


# %% a tree of a real dataset


@pytest.fixture(scope="module")
def breast_cancer_data() -> pd.DataFrame:
    """
    The breast cancer dataset of :mod:`sklearn` with its target as a symbolic column.
    """
    dataset = sklearn.datasets.load_breast_cancer(as_frame=True)
    data = dataset.data
    target = dataset.target.astype(str)
    target[target == "1"] = "malignant"
    target[target == "0"] = "friendly"
    data["malignant"] = target
    return data


@pytest.fixture(scope="module")
def breast_cancer_tree(breast_cancer_data) -> JointProbabilityTree:
    """
    A tree fitted to :func:`breast_cancer_data`.
    """
    tree = JointProbabilityTree(
        annotated_variables=infer_variables_from_dataframe(
            breast_cancer_data, minimum_samples_per_quantile=600
        ),
        minimum_samples_per_leaf=0.4,
    )
    tree.fit(data=breast_cancer_data)
    return tree


@pytest.fixture
def whole_domain(breast_cancer_tree) -> Event:
    """
    The event that holds every value of every variable of the tree.
    """
    return SimpleEvent.from_data(
        {variable: variable.domain for variable in breast_cancer_tree.variables}
    ).as_composite_set()


def test_tree_survives_a_round_trip_through_a_json_file(breast_cancer_tree, tmp_path):
    file = tmp_path / "tree.json"
    file.write_text(json.dumps(to_json(breast_cancer_tree)))
    assert from_json(json.loads(file.read_text())) == breast_cancer_tree


def test_circuit_of_a_tree_survives_serialization(breast_cancer_tree, whole_domain):
    circuit = from_json(to_json(breast_cancer_tree.probabilistic_circuit))
    assert circuit.probability(event=whole_domain) == pytest.approx(1.0)


def test_truncation_to_the_whole_domain_keeps_all_mass(
    breast_cancer_tree, whole_domain
):
    truncation = breast_cancer_tree.probabilistic_circuit.truncated(event=whole_domain)
    assert truncation.probability == pytest.approx(1.0, abs=1e-5)
    assert truncation.distribution.probability(event=whole_domain) == pytest.approx(
        1.0, abs=1e-5
    )


def test_truncation_to_an_interval_holds_all_mass_inside_it(breast_cancer_tree):
    first = breast_cancer_tree.variables[0]
    event = SimpleEvent.from_data({first: closed(0, 10)}).as_composite_set()
    truncated = breast_cancer_tree.probabilistic_circuit.truncated(
        event=event
    ).distribution
    event.fill_missing_variables(variables=truncated.variables)
    assert truncated.probability(event=event) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "variable_of",
    [
        lambda variables: variables[0],
        lambda variables: next(
            variable for variable in variables if variable.name == "malignant"
        ),
    ],
    ids=["continuous", "symbolic"],
)
def test_univariate_marginal(breast_cancer_tree, variable_of):
    variable = variable_of(breast_cancer_tree.variables)
    marginal = breast_cancer_tree.probabilistic_circuit.marginal(variables=[variable])
    assert list(marginal.variables) == [variable]
    assert isinstance(marginal.root, SumUnit)


def test_mode_of_a_tree(breast_cancer_tree):
    mode = breast_cancer_tree.probabilistic_circuit.log_mode(
        check_determinism=False
    ).event
    assert len(mode.simple_sets) > 0


# %% plots of two dimensional circuits


@pytest.fixture
def product_of_gaussians(x, y) -> ProbabilisticCircuit:
    """
    The product of two Gaussians with location two and scale four.
    """
    circuit = ProbabilisticCircuit()
    product = ProductUnit(probabilistic_circuit=circuit)
    for variable in (x, y):
        product.add_subcircuit(
            subcircuit=leaf(
                GaussianDistribution(variable=variable, location=2, scale=4), circuit
            )
        )
    return circuit


@pytest.fixture
def tree_of_gaussian_samples(product_of_gaussians) -> ProbabilisticCircuit:
    """
    A tree fitted to samples of :func:`product_of_gaussians`.
    """
    data = pd.DataFrame(
        product_of_gaussians.sample(number_of_samples=1000),
        columns=[variable.name for variable in product_of_gaussians.variables],
    )
    variables = infer_variables_from_dataframe(data, minimum_samples_per_quantile=20)
    return JointProbabilityTree(
        annotated_variables=variables, minimum_samples_per_leaf=0.9
    ).fit(data=data)


@pytest.mark.parametrize(
    "circuit_fixture", ["product_of_gaussians", "tree_of_gaussian_samples"]
)
def test_surface_plot_of_a_two_dimensional_circuit_has_traces(circuit_fixture, request):
    circuit = request.getfixturevalue(circuit_fixture)
    figure = go.Figure(
        circuit.plot(number_of_samples=500, surface=True), circuit.plotly_layout()
    )
    assert len(figure.data) > 0


# %% joint probability trees as the default learning method


def test_the_default_part_learning_method_is_a_joint_probability_tree():
    assert isinstance(PartLearningMethods().default, JointProbabilityTree)
