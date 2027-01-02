"""
Cross validation of the layered numpy circuits against the rustworkx implementation.

Every query of a layered circuit has to return what the circuit of the ``rx`` package it
was converted from returns, so most tests here build a circuit with the ``rx`` classes,
convert it and compare the two answers.

Two queries are checked against a closed form instead of against ``rx``, because ``rx``
answers them incorrectly for circuits in which a subcircuit has more than one parent:

- ``marginal`` (and therefore the marginalization step inside ``conditional``) routes
  through ``simplify``, which merges a sum unit into its parent sum unit by adding an
  edge per grandchild. The graph is not a multigraph, so when both sum units point at the
  same grandchild the second ``add_subcircuit`` overwrites the weight of the first
  instead of adding to it, and that branch loses its mass.
- ``log_conditional_in_place`` reports the log-probability of whichever node is the root
  *after* that simplification rather than of the node the forward pass computed it for,
  so it returns the leftover value of an unrelated node when simplification replaces the
  root.

The values asserted below are derived by hand in the test that uses them and confirmed by
numerically integrating the joint density.

The structural queries and the sampling of circuits whose parameters are jax or torch
arrays are compared with the same queries of the numpy circuit instead.
"""

from __future__ import annotations

import math
from enum import Enum, IntEnum
from types import ModuleType

import numpy as np
import pytest
from typing_extensions import NoReturn
from array_api_compat import array_namespace
from krrood.random_events.interval import closed
from krrood.random_events.product_algebra import Event, SimpleEvent, VariableMap
from krrood.random_events.set import Set
from krrood.random_events.variable import Continuous, Symbolic

from krrood.adapters.json_serializer import from_json, to_json
from krrood.probabilistic_models.adapters.exceptions import CannotConvertError
from krrood.probabilistic_models.adapters.rustworkx_tensorized.exceptions import (
    NotExactlyOneRootError,
    UnitNotConvertedError,
)
from krrood.probabilistic_models.adapters.rustworkx_tensorized.rustworkx_to_tensorized import (
    RustworkxCircuitToLayeredCircuitConverter,
)
from krrood.probabilistic_models.adapters.rustworkx_tensorized.tensorized_to_rustworkx import (
    LayeredCircuitToRustworkxCircuitConverter,
)
from krrood.probabilistic_models.distributions.distributions import (
    DiracDeltaDistribution,
    IntegerDistribution,
    SymbolicDistribution,
)
from krrood.probabilistic_models.distributions.gaussian import GaussianDistribution
from krrood.probabilistic_models.distributions.uniform import UniformDistribution
from krrood.probabilistic_models.exceptions import (
    IntractableError,
    ShapeMismatchError,
    VariableNotInDistributionError,
)
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    ProbabilisticCircuit as RxCircuit,
    ProductUnit,
    SumUnit,
    leaf,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.exceptions import (
    UndefinedCumulativeDistributionError,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.product_layer import (
    ProductLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.sum_layer import (
    SumLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.dirac_delta_layer import (
    DiracDeltaLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.discrete_layer import (
    DiscreteLayer,
    IntegerLayer,
    SymbolicLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.gaussian_layer import (
    GaussianLayer,
    TruncatedGaussianLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.probability_table import (
    SparseProbabilityTable,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.uniform_layer import (
    UniformLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.layered_probabilistic_circuit import (
    LayeredProbabilisticCircuit,
)
from krrood.probabilistic_models.query_results import Truncation
from krrood.probabilistic_models.probabilistic_model import EventsOverVariables
from krrood.probabilistic_models.utils import MissingDict

from ..circuit_building import uniform_layer_of, uniform_leaf
from .array_backend_comparison import assert_result_of_backend_equals


class Letter(IntEnum):
    """
    The categories of a symbolic variable.
    """

    A = 0
    B = 1
    C = 2


class SparseLetter(IntEnum):
    """
    Domain elements whose hashes are not their positions in the domain.
    """

    LOW = 3
    MIDDLE = 7
    HIGH = 11


class SymbolWithLargeHash(Enum):
    """
    Domain elements whose hashes are larger than the hashes Python reduces integers to,
    so that hashing such a hash again does not give it back.
    """

    FIRST = 2**62 + 2**20
    SECOND = 2**62 + 2**21

    def __hash__(self) -> int:
        return self.value


class SymbolWithHashBeyondFloatPrecision(Enum):
    """
    Domain elements whose hashes need more significant bits than the mantissa of a float
    holds, so that storing such a hash as a float does not give it back.

    Their hashes still differ as floats, so the positions of the elements stay
    unambiguous.
    """

    FIRST = 2**62 + 1
    SECOND = 2**62 + 1025

    def __hash__(self) -> int:
        return self.value


class UnconvertibleUniformDistribution(UniformDistribution):
    """
    A distribution type that no converter handles: converters dispatch on the exact type
    of a distribution.
    """


def grid_of(lower: float, upper: float, number_of_points: int) -> np.ndarray:
    """
    :return: The points of a square grid over two variables.
    """
    axis = np.linspace(lower, upper, number_of_points)
    return np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)


# %% variables


@pytest.fixture
def letter() -> Symbolic:
    """
    A symbolic variable over :class:`Letter`.
    """
    return Symbolic(name="s", domain=Set.from_iterable(iterable=Letter))


@pytest.fixture
def sparse_letter() -> Symbolic:
    """
    A symbolic variable over :class:`SparseLetter`.
    """
    return Symbolic(name="sparse", domain=Set.from_iterable(iterable=SparseLetter))


# %% circuits


@pytest.fixture
def overlapping_mixture(x, y) -> RxCircuit:
    """
    A mixture of two products of uniforms whose supports overlap, so the circuit is not
    deterministic.
    """
    circuit = RxCircuit()
    root = SumUnit(probabilistic_circuit=circuit)
    for weight, (x_lower, x_upper), (y_lower, y_upper) in [
        (0.4, (0, 1), (0, 2)),
        (0.6, (1, 3), (1, 2)),
    ]:
        product = ProductUnit(probabilistic_circuit=circuit)
        root.add_subcircuit(subcircuit=product, log_weight=np.log(weight))
        product.add_subcircuit(subcircuit=uniform_leaf(x, x_lower, x_upper, circuit))
        product.add_subcircuit(subcircuit=uniform_leaf(y, y_lower, y_upper, circuit))
    return circuit


@pytest.fixture
def deterministic_mixture(x, y) -> RxCircuit:
    """
    A mixture of two products of uniforms with disjoint supports.
    """
    circuit = RxCircuit()
    root = SumUnit(probabilistic_circuit=circuit)
    for weight, (x_lower, x_upper), (y_lower, y_upper) in [
        (0.3, (0, 1), (0, 1)),
        (0.7, (2, 3), (2, 4)),
    ]:
        product = ProductUnit(probabilistic_circuit=circuit)
        root.add_subcircuit(subcircuit=product, log_weight=np.log(weight))
        product.add_subcircuit(subcircuit=uniform_leaf(x, x_lower, x_upper, circuit))
        product.add_subcircuit(subcircuit=uniform_leaf(y, y_lower, y_upper, circuit))
    return circuit


@pytest.fixture
def mixed_circuit(x, count, letter) -> RxCircuit:
    """
    A circuit over a continuous, an integer and a symbolic variable.
    """
    circuit = RxCircuit()
    root = SumUnit(probabilistic_circuit=circuit)
    for weight, (lower, upper), integer_probabilities, letter_probabilities in (
        (0.4, (0, 2), {0: 0.2, 1: 0.8}, (0.5, 0.25, 0.25)),
        (0.6, (1, 4), {0: 0.7, 2: 0.3}, (0.1, 0.6, 0.3)),
    ):
        product = ProductUnit(probabilistic_circuit=circuit)
        root.add_subcircuit(subcircuit=product, log_weight=np.log(weight))
        product.add_subcircuit(subcircuit=uniform_leaf(x, lower, upper, circuit))
        product.add_subcircuit(
            subcircuit=leaf(
                IntegerDistribution(
                    variable=count,
                    probabilities=MissingDict(float, integer_probabilities),
                ),
                circuit,
            )
        )
        product.add_subcircuit(
            subcircuit=leaf(
                SymbolicDistribution.from_probabilities_of_elements(
                    variable=letter,
                    probabilities=dict(zip(Letter, letter_probabilities)),
                ),
                circuit,
            )
        )
    return circuit


@pytest.fixture
def gaussian_circuit(x, y) -> RxCircuit:
    """
    A mixture of products of Gaussians.
    """
    circuit = RxCircuit()
    root = SumUnit(probabilistic_circuit=circuit)
    for weight, location, scale in ((0.35, -1.0, 0.5), (0.65, 2.0, 1.5)):
        product = ProductUnit(probabilistic_circuit=circuit)
        root.add_subcircuit(subcircuit=product, log_weight=np.log(weight))
        product.add_subcircuit(
            subcircuit=leaf(
                GaussianDistribution(variable=x, location=location, scale=scale),
                circuit,
            )
        )
        product.add_subcircuit(
            subcircuit=leaf(
                GaussianDistribution(variable=y, location=-location, scale=scale),
                circuit,
            )
        )
    return circuit


@pytest.fixture
def sparse_symbolic_circuit(x, sparse_letter) -> RxCircuit:
    """
    A mixture over a continuous variable and a symbolic variable whose domain elements
    hash to numbers that are not their positions in the domain.
    """
    circuit = RxCircuit()
    root = SumUnit(probabilistic_circuit=circuit)
    for weight, (lower, upper), letter_probabilities in (
        (0.3, (0, 2), {SparseLetter.LOW: 0.6, SparseLetter.HIGH: 0.4}),
        (0.7, (1, 3), {SparseLetter.MIDDLE: 0.5, SparseLetter.HIGH: 0.5}),
    ):
        product = ProductUnit(probabilistic_circuit=circuit)
        root.add_subcircuit(subcircuit=product, log_weight=np.log(weight))
        product.add_subcircuit(subcircuit=uniform_leaf(x, lower, upper, circuit))
        product.add_subcircuit(
            subcircuit=leaf(
                SymbolicDistribution.from_probabilities_of_elements(
                    variable=sparse_letter, probabilities=letter_probabilities
                ),
                circuit,
            )
        )
    return circuit


@pytest.fixture(
    params=[
        "overlapping_mixture",
        "deterministic_mixture",
        "shared_children_circuit",
        "mixed_circuit",
        "gaussian_circuit",
    ]
)
def any_circuit(request) -> RxCircuit:
    """
    Every circuit of this module.
    """
    return request.getfixturevalue(request.param)


@pytest.fixture(
    params=[
        "overlapping_mixture",
        "deterministic_mixture",
        "shared_children_circuit",
        "gaussian_circuit",
    ]
)
def continuous_circuit(request) -> RxCircuit:
    """
    Every circuit of this module over continuous variables only.
    """
    return request.getfixturevalue(request.param)


@pytest.fixture(
    params=[
        "overlapping_mixture",
        "deterministic_mixture",
        "shared_children_circuit",
    ]
)
def uniform_circuit(request) -> RxCircuit:
    """
    Every circuit of this module over uniform distributions only.
    """
    return request.getfixturevalue(request.param)


# %% conversion


def test_every_circuit_converts_and_keeps_its_variables(any_circuit):
    layered = RustworkxCircuitToLayeredCircuitConverter.convert(data=any_circuit)
    assert list(layered.variables) == list(any_circuit.variables)
    layered.validate()


def test_the_conversion_builds_the_scope_of_inner_units_from_their_subcircuits(
    any_circuit, monkeypatch
):
    """
    Converting reads the variables of the leaves only, so that the scope of a sum or
    product unit is not recomputed from the leaves for every unit above it.
    """
    variables = list(any_circuit.variables)

    def unread_scope(unit: SumUnit | ProductUnit) -> NoReturn:
        """
        :param unit: An inner unit whose scope is asked.
        """
        pytest.fail(reason=f"the scope of {unit} was read")

    monkeypatch.setattr(SumUnit, "variables", property(unread_scope))
    monkeypatch.setattr(ProductUnit, "variables", property(unread_scope))

    layered = RustworkxCircuitToLayeredCircuitConverter.convert(data=any_circuit)

    assert list(layered.variables) == variables


def test_the_product_units_of_a_level_become_the_nodes_of_one_layer(
    shared_children_circuit,
):
    converted = RustworkxCircuitToLayeredCircuitConverter.convert_with_layers(
        data=shared_children_circuit
    )
    nodes = [
        converted.node_of(unit=unit)
        for unit in shared_children_circuit.nodes()
        if isinstance(unit, ProductUnit)
    ]
    assert nodes[0].layer is nodes[1].layer
    assert isinstance(nodes[0].layer, ProductLayer)
    assert {node.node for node in nodes} == {0, 1}


def test_a_unit_of_another_circuit_was_not_converted(
    shared_children_circuit, overlapping_mixture
):
    converted = RustworkxCircuitToLayeredCircuitConverter.convert_with_layers(
        data=shared_children_circuit
    )
    with pytest.raises(UnitNotConvertedError):
        converted.node_of(unit=overlapping_mixture.root)


def test_a_leaf_without_a_converter_is_reported(x):
    circuit = RxCircuit()
    leaf(
        UnconvertibleUniformDistribution(
            variable=x, interval=closed(0, 1).simple_sets[0]
        ),
        circuit,
    )
    with pytest.raises(CannotConvertError):
        RustworkxCircuitToLayeredCircuitConverter.convert(data=circuit)


def test_a_conversion_without_a_root_layer_is_reported(
    overlapping_mixture, monkeypatch
):
    monkeypatch.setattr(
        RustworkxCircuitToLayeredCircuitConverter,
        "groups_of_level",
        staticmethod(lambda *, units, scopes: []),
    )
    with pytest.raises(NotExactlyOneRootError):
        RustworkxCircuitToLayeredCircuitConverter.convert(data=overlapping_mixture)


def test_layer_types_of_a_uniform_mixture(overlapping_mixture):
    layered = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=overlapping_mixture
    )
    assert isinstance(layered.root, SumLayer)
    assert layered.root.number_of_nodes == 1

    [product_layer] = layered.root.child_layers
    assert isinstance(product_layer, ProductLayer)
    assert product_layer.number_of_nodes == 2
    assert len(product_layer.child_layers) == 2
    for child_layer in product_layer.child_layers:
        assert isinstance(child_layer, UniformLayer)
        assert child_layer.number_of_nodes == 2


def test_shared_leaves_become_one_layer_with_two_nodes(shared_children_circuit):
    uniform_layers = [
        layer
        for layer in RustworkxCircuitToLayeredCircuitConverter.convert(
            data=shared_children_circuit
        ).layers
        if isinstance(layer, UniformLayer)
    ]
    # one layer per variable, each holding the two shared leaves
    assert len(uniform_layers) == 2
    assert {layer.number_of_nodes for layer in uniform_layers} == {2}


def test_gaussian_leaves_become_a_gaussian_layer(gaussian_circuit):
    assert any(
        isinstance(layer, GaussianLayer)
        for layer in RustworkxCircuitToLayeredCircuitConverter.convert(
            data=gaussian_circuit
        ).layers
    )


def test_discrete_leaves_become_discrete_layers(mixed_circuit):
    layers = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=mixed_circuit
    ).layers
    assert any(isinstance(layer, SymbolicLayer) for layer in layers)
    assert any(isinstance(layer, IntegerLayer) for layer in layers)


def test_round_trip_through_rustworkx_keeps_the_likelihood(continuous_circuit):
    """
    A circuit converted into a layered circuit and back has its likelihood.
    """
    samples = continuous_circuit.sample(number_of_samples=200)
    np.testing.assert_allclose(
        LayeredCircuitToRustworkxCircuitConverter.convert(
            data=RustworkxCircuitToLayeredCircuitConverter.convert(
                data=continuous_circuit
            )
        ).log_likelihood(events=samples),
        continuous_circuit.log_likelihood(events=samples),
    )


# %% queries that agree with rustworkx


def test_log_likelihood(any_circuit):
    """
    A layered circuit has the likelihood of the rustworkx circuit it was converted from.
    """
    samples = any_circuit.sample(number_of_samples=500)
    np.testing.assert_allclose(
        RustworkxCircuitToLayeredCircuitConverter.convert(
            data=any_circuit
        ).log_likelihood(events=samples),
        any_circuit.log_likelihood(events=samples),
    )


def test_log_likelihood_outside_the_support_is_minus_infinity(deterministic_mixture):
    """
    A layered circuit gives every point outside of its support no likelihood.
    """
    outside = np.array([[10.0, 10.0], [1.5, 1.5]])
    assert np.all(
        np.isneginf(
            RustworkxCircuitToLayeredCircuitConverter.convert(
                data=deterministic_mixture
            ).log_likelihood(events=outside)
        )
    )


def test_cumulative_distribution_function(continuous_circuit):
    samples = continuous_circuit.sample(number_of_samples=200)
    np.testing.assert_allclose(
        RustworkxCircuitToLayeredCircuitConverter.convert(
            data=continuous_circuit
        ).cumulative_distribution_function(events=samples),
        continuous_circuit.cumulative_distribution_function(events=samples),
    )


def test_moment(continuous_circuit, x, y):
    order = VariableMap({x: 1, y: 1})
    center = VariableMap({x: 0.0, y: 0.0})
    expected = continuous_circuit.moment(order=order, center=center)
    moment = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=continuous_circuit
    ).moment(order=order, center=center)
    assert set(moment.keys()) == set(expected.keys())
    for variable, value in expected.items():
        np.testing.assert_allclose(moment[variable], value)


def test_moment_of_a_subset_of_the_variables(overlapping_mixture, x, y):
    order = VariableMap({x: 1})
    center = VariableMap({x: 0.0})
    moment = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=overlapping_mixture
    ).moment(order=order, center=center)
    expected = overlapping_mixture.moment(order=order, center=center)
    np.testing.assert_allclose(moment[x], expected[x])
    # the unrequested variable still reports, as it does in the rx circuit
    np.testing.assert_allclose(moment[y], expected[y])


def test_central_moment(overlapping_mixture, x):
    layered = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=overlapping_mixture
    )
    mean = layered.moment(order=VariableMap({x: 1}), center=VariableMap({x: 0.0}))
    order = VariableMap({x: 2})
    center = VariableMap({x: mean[x]})

    variance = layered.moment(order=order, center=center)[x]
    np.testing.assert_allclose(
        variance, overlapping_mixture.moment(order=order, center=center)[x]
    )
    # the variance of the mixture, against the samples it generates
    samples = overlapping_mixture.sample(number_of_samples=200000)[:, 0]
    assert variance == pytest.approx(float(samples.var()), abs=5e-3)


def test_probability_of_a_simple_event(overlapping_mixture, x, y):
    event = SimpleEvent.from_data({x: closed(0.5, 2.0), y: closed(0.0, 1.5)})
    assert RustworkxCircuitToLayeredCircuitConverter.convert(
        data=overlapping_mixture
    ).probability_of_simple_event(event=event) == pytest.approx(
        overlapping_mixture.probability_of_simple_event(event=event)
    )


def test_probability_of_a_composite_event(overlapping_mixture, x):
    event = SimpleEvent.from_data(
        {x: closed(0.0, 0.5) | closed(2.0, 2.5)}
    ).as_composite_set()
    assert RustworkxCircuitToLayeredCircuitConverter.convert(
        data=overlapping_mixture
    ).probability(event=event.__deepcopy__()) == pytest.approx(
        overlapping_mixture.probability(event=event.__deepcopy__())
    )


def test_probability_of_a_mixed_event(mixed_circuit, x, count, letter):
    event = SimpleEvent.from_data(
        {
            x: closed(0.5, 2.5),
            count: closed(0, 0),
            letter: Set.from_iterable(iterable=[Letter.A, Letter.C]),
        }
    )
    assert RustworkxCircuitToLayeredCircuitConverter.convert(
        data=mixed_circuit
    ).probability_of_simple_event(event=event) == pytest.approx(
        mixed_circuit.probability_of_simple_event(event=event)
    )


def test_support(any_circuit):
    assert (
        RustworkxCircuitToLayeredCircuitConverter.convert(data=any_circuit).support
        == any_circuit.support
    )


def test_expectation_and_variance(continuous_circuit):
    layered = RustworkxCircuitToLayeredCircuitConverter.convert(data=continuous_circuit)
    for variable in continuous_circuit.variables:
        assert layered.expectation()[variable] == pytest.approx(
            continuous_circuit.expectation()[variable]
        )
        assert layered.variance()[variable] == pytest.approx(
            continuous_circuit.variance()[variable]
        )


@pytest.mark.parametrize(
    "circuit_fixture, variable_fixture",
    [("mixed_circuit", "count"), ("overlapping_mixture", "x")],
    ids=["integer variable", "subset of the variables"],
)
def test_expectation_of_one_variable(circuit_fixture, variable_fixture, request):
    circuit = request.getfixturevalue(circuit_fixture)
    variable = request.getfixturevalue(variable_fixture)
    assert RustworkxCircuitToLayeredCircuitConverter.convert(data=circuit).expectation(
        variables=[variable]
    )[variable] == pytest.approx(circuit.expectation(variables=[variable])[variable])


def test_mode_of_a_deterministic_circuit(deterministic_mixture):
    rx_mode = deterministic_mixture.log_mode()
    mode = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=deterministic_mixture
    ).log_mode()
    assert mode.event == rx_mode.event
    assert mode.log_likelihood == pytest.approx(rx_mode.log_likelihood)


def test_mode_of_a_non_deterministic_circuit_is_intractable(overlapping_mixture):
    with pytest.raises(IntractableError):
        RustworkxCircuitToLayeredCircuitConverter.convert(
            data=overlapping_mixture
        ).log_mode()


def test_determinism_matches_the_rustworkx_answer(any_circuit):
    assert (
        RustworkxCircuitToLayeredCircuitConverter.convert(
            data=any_circuit
        ).is_deterministic()
        == any_circuit.is_deterministic()
    )


def test_decomposability(any_circuit):
    assert RustworkxCircuitToLayeredCircuitConverter.convert(
        data=any_circuit
    ).is_decomposable()


# %% sampling


def test_samples_lie_in_the_support(any_circuit):
    """
    Every sample of a layered circuit lies in its support.
    """
    layered = RustworkxCircuitToLayeredCircuitConverter.convert(data=any_circuit)
    samples = layered.sample(number_of_samples=500)
    assert samples.shape == (500, len(layered.variables))
    assert not np.any(np.isnan(samples))
    assert np.all(layered.log_likelihood(events=samples) > -np.inf)


@pytest.mark.parametrize(
    "circuit_fixture", ["overlapping_mixture", "shared_children_circuit"]
)
def test_sample_mean_approximates_the_expectation(circuit_fixture, request):
    layered = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=request.getfixturevalue(circuit_fixture)
    )
    samples = layered.sample(number_of_samples=20000)
    expectation = layered.expectation()
    for index, variable in enumerate(layered.variables):
        assert float(samples[:, index].mean()) == pytest.approx(
            float(expectation[variable]), abs=0.05
        )


# %% truncation


def assert_same_truncation(
    rx_circuit: RxCircuit, event: Event, grid: np.ndarray
) -> LayeredProbabilisticCircuit | None:
    """
    Assert that a circuit and its conversion to layers truncate to the same
    distribution.

    :param rx_circuit: A circuit of units.
    :param event: The event to truncate both circuits to.
    :param grid: The points the truncated circuits are compared on.
    :return: The truncated layered circuit.
    """
    layered = RustworkxCircuitToLayeredCircuitConverter.convert(data=rx_circuit)
    rx_truncation = rx_circuit.truncated(event=event.__deepcopy__())
    truncation = layered.truncated(event=event.__deepcopy__())

    assert truncation.probability == pytest.approx(rx_truncation.probability)
    if rx_truncation.distribution is None:
        assert truncation.distribution is None
        return None

    truncation.distribution.validate()
    np.testing.assert_allclose(
        truncation.distribution.log_likelihood(events=grid),
        rx_truncation.distribution.log_likelihood(events=grid),
        atol=1e-10,
    )
    return truncation.distribution


def staircase_of_boxes(
    x: Continuous, y: Continuous, number_of_boxes: int, lower: float, upper: float
) -> Event:
    """
    A staircase of disjoint boxes with gaps between them.

    Each box takes its own window of both variables, which stops the product algebra
    from merging them back into one simple set, and the gaps stop it from splitting them
    at shared corners.
    """
    width = (upper - lower) / (2 * number_of_boxes)
    result = None
    for index in range(number_of_boxes):
        start = lower + 2 * index * width
        box = SimpleEvent.from_data(
            {x: closed(start, start + width), y: closed(start, start + width)}
        ).as_composite_set()
        result = box if result is None else result | box
    return result


def truncate_one_simple_set_at_a_time(
    layered: LayeredProbabilisticCircuit,
    event: Event,
    monkeypatch: pytest.MonkeyPatch,
) -> Truncation[LayeredProbabilisticCircuit]:
    """
    Truncate through the path that handles one simple set at a time.

    The patch is applied to the class: the public truncation works on a copy of the
    circuit, so an attribute set on the instance would not reach it.
    """
    with monkeypatch.context() as patch:
        patch.setattr(
            LayeredProbabilisticCircuit,
            "can_truncate_in_one_batch",
            lambda self, events, singleton_allowed=False: False,
        )
        return layered.truncated(event=event)


def test_truncation_to_a_simple_event(uniform_circuit, x, y):
    event = SimpleEvent.from_data(
        {x: closed(0.5, 2.5), y: closed(0.5, 1.75)}
    ).as_composite_set()
    assert_same_truncation(uniform_circuit, event, grid_of(-1, 4, 25))


def test_truncation_to_a_composite_event(uniform_circuit, x):
    event = SimpleEvent.from_data(
        {x: closed(0.0, 0.5) | closed(2.0, 2.6)}
    ).as_composite_set()
    assert_same_truncation(uniform_circuit, event, grid_of(-1, 4, 25))


def test_truncation_to_an_event_with_many_simple_sets(uniform_circuit, x, y):
    event = staircase_of_boxes(x, y, 8, 0.0, 3.0)
    assert len(event.simple_sets) == 8
    assert_same_truncation(uniform_circuit, event, grid_of(-1, 4, 30))


def test_truncation_of_a_gaussian_circuit_produces_truncated_gaussian_layers(
    gaussian_circuit, x, y
):
    event = SimpleEvent.from_data(
        {x: closed(-2.0, 1.0), y: closed(-1.0, 3.0)}
    ).as_composite_set()
    truncated = assert_same_truncation(gaussian_circuit, event, grid_of(-4, 6, 25))
    assert any(isinstance(layer, TruncatedGaussianLayer) for layer in truncated.layers)


def test_truncation_of_a_mixed_circuit(mixed_circuit, x, count, letter):
    """
    Truncated, a circuit over continuous, integer and symbolic variables agrees with the
    truncated rustworkx circuit.
    """
    event = SimpleEvent.from_data(
        {
            x: closed(0.5, 3.0),
            count: closed(0, 0),
            letter: Set.from_iterable(iterable=[Letter.A, Letter.B]),
        }
    ).as_composite_set()
    rx_truncation = mixed_circuit.truncated(event=event.__deepcopy__())
    truncation = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=mixed_circuit
    ).truncated(event=event.__deepcopy__())
    assert truncation.probability == pytest.approx(rx_truncation.probability)
    samples = truncation.distribution.sample(number_of_samples=200)
    np.testing.assert_allclose(
        truncation.distribution.log_likelihood(events=samples),
        rx_truncation.distribution.log_likelihood(events=samples),
    )


def test_the_batched_pass_agrees_with_truncating_once_per_simple_set(
    uniform_circuit, x, y, monkeypatch
):
    """
    Truncating to all simple sets in one pass and truncating to them one at a time and
    mixing the results describe the same distribution.
    """
    grid = grid_of(-1, 4, 30)
    event = staircase_of_boxes(x, y, 6, 0.0, 3.0)
    layered = RustworkxCircuitToLayeredCircuitConverter.convert(data=uniform_circuit)

    batched_truncation = layered.truncated(event=event.__deepcopy__())
    separate_truncation = truncate_one_simple_set_at_a_time(
        layered, event.__deepcopy__(), monkeypatch
    )

    assert batched_truncation.probability == pytest.approx(
        separate_truncation.probability
    )
    np.testing.assert_allclose(
        batched_truncation.distribution.log_likelihood(events=grid),
        separate_truncation.distribution.log_likelihood(events=grid),
        atol=1e-10,
    )


def test_the_batched_pass_keeps_the_number_of_layers(
    shared_children_circuit, x, y, monkeypatch
):
    """
    The point of truncating to every simple set in one pass: the circuit keeps its
    layers and their blocks grow, instead of getting one set of layers per simple set.
    """
    layered = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=shared_children_circuit
    )
    event = staircase_of_boxes(x, y, 10, 0.0, 2.0)

    truncated = layered.truncated(event=event.__deepcopy__()).distribution
    separate = truncate_one_simple_set_at_a_time(
        layered, event.__deepcopy__(), monkeypatch
    ).distribution

    # one mixing layer on top of the circuit's own layers, against one whole set of
    # layers per simple set
    assert len(truncated.layers) <= len(layered.layers) + 1
    assert len(separate.layers) > 4 * len(truncated.layers)
    # the same distribution, held in taller blocks rather than in more layers
    assert truncated.number_of_nodes >= separate.number_of_nodes - len(separate.layers)


def test_a_gaussian_circuit_batches_truncation_to_several_simple_sets(
    gaussian_circuit, x, y
):
    event = staircase_of_boxes(x, y, 4, -1.0, 3.0)
    assert RustworkxCircuitToLayeredCircuitConverter.convert(
        data=gaussian_circuit
    ).can_truncate_in_one_batch(events=list(event.__deepcopy__().simple_sets))
    assert_same_truncation(gaussian_circuit, event, grid_of(-4, 6, 25))


def test_a_batch_whose_simple_sets_disagree_on_the_layer_type_reports_it(
    gaussian_circuit, x, y
):
    """
    A batch a layer cannot be truncated in is reported, so that the circuit falls back
    to truncating once per simple set.

    Here one simple set bounds *x* and turns the Gaussian leaves over it into truncated
    Gaussians, while the other leaves *x* unbounded and keeps them Gaussian.
    """
    event = (
        SimpleEvent.from_data(
            {x: closed(0.0, 1.0), y: closed(0.0, 1.0)}
        ).as_composite_set()
        | SimpleEvent.from_data({y: closed(2.0, 3.0)}).as_composite_set()
    )
    layered = RustworkxCircuitToLayeredCircuitConverter.convert(data=gaussian_circuit)
    event.fill_missing_variables(variables=set(layered.variables))
    assert not layered.can_truncate_in_one_batch(events=list(event.simple_sets))
    assert_same_truncation(gaussian_circuit, event, grid_of(-4, 6, 25))


def test_truncation_puts_all_mass_inside_the_event(overlapping_mixture, x, y):
    event = SimpleEvent.from_data(
        {x: closed(0.5, 2.5), y: closed(0.5, 1.75)}
    ).as_composite_set()
    truncated = (
        RustworkxCircuitToLayeredCircuitConverter.convert(data=overlapping_mixture)
        .truncated(event=event.__deepcopy__())
        .distribution
    )
    assert truncated.probability(event=event.__deepcopy__()) == pytest.approx(1.0)


def test_truncation_to_an_impossible_event(deterministic_mixture, x):
    event = SimpleEvent.from_data({x: closed(10.0, 11.0)}).as_composite_set()
    truncation = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=deterministic_mixture
    ).truncated(event=event)
    assert truncation.distribution is None
    assert truncation.probability == 0.0


def test_truncation_removes_the_impossible_nodes(deterministic_mixture, x):
    event = SimpleEvent.from_data({x: closed(0.0, 1.0)}).as_composite_set()
    truncation = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=deterministic_mixture
    ).truncated(event=event)
    assert truncation.probability == pytest.approx(0.3)
    # the branch over [2, 3] x [2, 4] is gone
    for layer in truncation.distribution.layers:
        if isinstance(layer, UniformLayer):
            assert layer.number_of_nodes == 1


def test_truncation_does_not_change_the_original(deterministic_mixture, x):
    layered = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=deterministic_mixture
    )
    before = layered.number_of_nodes
    layered.truncated(
        event=SimpleEvent.from_data({x: closed(0.0, 1.0)}).as_composite_set()
    )
    assert layered.number_of_nodes == before


# %% conditioning


@pytest.mark.parametrize(
    "circuit_fixture, expected_probability",
    [("overlapping_mixture", 0.4), ("deterministic_mixture", 0.3)],
)
def test_conditioning_on_a_continuous_variable(
    circuit_fixture, expected_probability, request, x
):
    """
    Conditioned on a continuous variable, a layered circuit agrees with the conditioned
    rustworkx circuit.
    """
    # p(x = 0.75) is the weight of the only branch whose support contains 0.75
    rx_circuit = request.getfixturevalue(circuit_fixture)
    layered = RustworkxCircuitToLayeredCircuitConverter.convert(data=rx_circuit)
    point = {x: 0.75}
    rx_conditional = rx_circuit.conditional(point=point).distribution
    conditioning = layered.conditional(point=point)

    assert conditioning.likelihood == pytest.approx(expected_probability)
    assert list(conditioning.distribution.variables) == list(layered.variables)
    grid = np.stack([np.full(40, 0.75), np.linspace(-1, 4, 40)], axis=-1)
    np.testing.assert_allclose(
        conditioning.distribution.log_likelihood(events=grid),
        rx_conditional.log_likelihood(events=grid),
        atol=1e-10,
    )


def test_conditioning_on_no_value_leaves_the_circuit_as_it_is(overlapping_mixture):
    layered = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=overlapping_mixture
    )
    root = layered.root
    conditioning = layered.log_conditional_in_place(point={})
    assert conditioning.log_likelihood == 0.0
    assert conditioning.distribution is layered
    assert layered.root is root


@pytest.mark.parametrize("point_value", [0.5, 1.5, 3.5])
def test_marginal_log_likelihood_is_the_likelihood_conditioning_reports(
    overlapping_mixture, x, point_value
):
    layered = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=overlapping_mixture
    )
    point = {x: point_value}
    assert layered.marginal_log_likelihood(point=point) == pytest.approx(
        layered.log_conditional(point=point).log_likelihood
    )


def test_marginal_log_likelihood_of_no_value_is_zero(overlapping_mixture):
    layered = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=overlapping_mixture
    )
    assert layered.marginal_log_likelihood(point={}) == pytest.approx(0.0)


def test_the_conditional_density_integrates_to_one(uniform_circuit, x):
    grid = np.linspace(-1, 5, 60001)
    conditional = (
        RustworkxCircuitToLayeredCircuitConverter.convert(data=uniform_circuit)
        .conditional(point={x: 0.75})
        .distribution
    )
    density = conditional.likelihood(
        events=np.stack([np.full_like(grid, 0.75), grid], axis=-1)
    )
    assert float(np.trapezoid(density, grid)) == pytest.approx(1.0, abs=1e-3)


def test_conditioning_a_circuit_with_shared_leaves(shared_children_circuit, x):
    """
    ``p(x=0.75, y) = 0.4 * sum_y_1(y) + 0.15 * sum_y_2(y)``, which is ``0.255`` on
    ``(0, 1)`` and ``0.295`` on ``(1, 2)``. Dividing by ``p(x=0.75) = 0.55`` gives the
    conditional density.
    """
    conditioning = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=shared_children_circuit
    ).conditional(point={x: 0.75})
    assert conditioning.likelihood == pytest.approx(0.55)
    np.testing.assert_allclose(
        conditioning.distribution.likelihood(
            events=np.array([[0.75, 0.5], [0.75, 1.5]])
        ),
        np.array([0.255 / 0.55, 0.295 / 0.55]),
    )


def test_conditioning_on_an_impossible_point(deterministic_mixture, x):
    conditioning = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=deterministic_mixture
    ).conditional(point={x: 1.5})
    assert conditioning.distribution is None
    assert conditioning.likelihood == 0.0


def test_conditioning_on_a_symbolic_variable(mixed_circuit, letter):
    """
    Conditioned on a symbolic variable, a layered circuit agrees with the conditioned
    rustworkx circuit.
    """
    point = {letter: Letter.B}
    rx_conditioning = mixed_circuit.log_conditional(point=point)
    conditioning = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=mixed_circuit
    ).log_conditional(point=point)
    assert conditioning.log_likelihood == pytest.approx(rx_conditioning.log_likelihood)
    samples = conditioning.distribution.sample(number_of_samples=200)
    np.testing.assert_allclose(
        conditioning.distribution.log_likelihood(events=samples),
        rx_conditioning.distribution.log_likelihood(events=samples),
    )


def test_conditioning_on_an_integer_variable(mixed_circuit, x, count, letter):
    point = {count: 2}
    rx_conditioning = mixed_circuit.log_conditional(point=point)
    conditioning = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=mixed_circuit
    ).log_conditional(point=point)

    # only the second component has n = 2
    assert conditioning.log_likelihood == pytest.approx(np.log(0.6 * 0.3))
    assert conditioning.log_likelihood == pytest.approx(rx_conditioning.log_likelihood)
    # the point mass is an integer layer, so it answers interval events of n
    assert any(
        isinstance(layer, IntegerLayer) for layer in conditioning.distribution.layers
    )
    event = SimpleEvent.from_data(
        {
            x: closed(1.5, 3.0),
            count: closed(1, 3),
            letter: Set.from_iterable(iterable=[Letter.A]),
        }
    )
    assert conditioning.distribution.probability_of_simple_event(
        event=event
    ) == pytest.approx(
        rx_conditioning.distribution.probability_of_simple_event(event=event)
    )


def test_conditioning_on_every_variable(deterministic_mixture, x, y):
    """
    Conditioned on every variable, the probability of the condition is the likelihood of
    the point, which the conditioned circuit is certain of.
    """
    conditioning = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=deterministic_mixture
    ).conditional(point={x: 0.5, y: 0.5})
    assert conditioning.likelihood == pytest.approx(0.3)
    np.testing.assert_allclose(
        conditioning.distribution.log_likelihood(events=np.array([[0.5, 0.5]])),
        np.array([0.0]),
    )


# %% marginals


@pytest.mark.parametrize(
    "circuit_fixture", ["overlapping_mixture", "deterministic_mixture"]
)
def test_marginal_of_one_variable(circuit_fixture, request, x):
    """
    The marginal of a layered circuit over one variable has the likelihood of the
    rustworkx marginal.
    """
    rx_circuit = request.getfixturevalue(circuit_fixture)
    marginal = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=rx_circuit
    ).marginal(variables=[x])
    assert list(marginal.variables) == [x]
    grid = np.linspace(-1, 4, 60).reshape(-1, 1)
    np.testing.assert_allclose(
        marginal.log_likelihood(events=grid),
        rx_circuit.marginal(variables=[x]).log_likelihood(events=grid),
        atol=1e-10,
    )


def test_an_unknown_value_is_integrated_out_of_the_likelihood(any_circuit):
    layered = RustworkxCircuitToLayeredCircuitConverter.convert(data=any_circuit)
    variables = list(layered.variables)
    np.random.seed(0)
    samples = np.asarray(layered.sample(number_of_samples=50), dtype=float)
    rows = samples.copy()
    rows[:, 1:] = np.nan
    np.testing.assert_allclose(
        layered.log_likelihood(events=rows),
        layered.marginal(variables=variables[:1]).log_likelihood(events=samples[:, :1]),
    )


def test_rows_missing_different_values_are_each_integrated_out(any_circuit):
    layered = RustworkxCircuitToLayeredCircuitConverter.convert(data=any_circuit)
    variables = list(layered.variables)
    np.random.seed(0)
    samples = np.asarray(layered.sample(number_of_samples=60), dtype=float)
    rows = samples.copy()
    missing_column_of_row = np.arange(len(rows)) % (len(variables) + 1)
    for column in range(len(variables)):
        rows[missing_column_of_row == column, column] = np.nan
    expected = layered.log_likelihood(events=samples)
    for column in range(len(variables)):
        missing = missing_column_of_row == column
        known = [index for index in range(len(variables)) if index != column]
        expected[missing] = layered.marginal(
            variables=[variables[index] for index in known]
        ).log_likelihood(events=samples[np.ix_(missing, known)])
    np.testing.assert_allclose(layered.log_likelihood(events=rows), expected)


def test_marginal_log_likelihoods_are_the_likelihoods_of_the_marginal(any_circuit):
    layered = RustworkxCircuitToLayeredCircuitConverter.convert(data=any_circuit)
    variables = list(layered.variables)
    np.random.seed(0)
    samples = np.asarray(layered.sample(number_of_samples=50), dtype=float)
    first, last = layered.marginal_log_likelihoods(
        event_groups=[
            EventsOverVariables(variables=variables[:1], events=samples[:, :1]),
            EventsOverVariables(variables=variables[-1:], events=samples[:, -1:]),
        ]
    )
    np.testing.assert_allclose(
        first,
        layered.marginal(variables=variables[:1]).log_likelihood(events=samples[:, :1]),
    )
    np.testing.assert_allclose(
        last,
        layered.marginal(variables=variables[-1:]).log_likelihood(
            events=samples[:, -1:]
        ),
    )


def test_marginal_log_likelihoods_of_a_circuit_whose_parameters_track_gradients(
    gaussian_circuit,
):
    torch = pytest.importorskip("torch")
    layered = RustworkxCircuitToLayeredCircuitConverter.convert(data=gaussian_circuit)
    on_torch = layered.to_namespace(namespace=torch)
    tracking = on_torch.copy_with_parameters(
        parameters=[
            parameter.detach().clone().requires_grad_(True)
            for parameter in on_torch.parameters
        ]
    )
    variables = list(layered.variables)
    np.random.seed(0)
    samples = np.asarray(layered.sample(number_of_samples=20), dtype=float)
    groups = [EventsOverVariables(variables=variables[:1], events=samples[:, :1])]
    np.testing.assert_allclose(
        tracking.marginal_log_likelihoods(event_groups=groups)[0],
        layered.marginal_log_likelihoods(event_groups=groups)[0],
    )


@pytest.mark.parametrize("representation", ["rustworkx", "layered"])
def test_marginal_log_likelihoods_of_a_variable_the_model_lacks_raise(
    gaussian_circuit, representation
):
    model = (
        gaussian_circuit
        if representation == "rustworkx"
        else RustworkxCircuitToLayeredCircuitConverter.convert(data=gaussian_circuit)
    )
    unknown = Continuous(name="not_in_the_model")
    with pytest.raises(VariableNotInDistributionError):
        model.marginal_log_likelihoods(
            event_groups=[
                EventsOverVariables(
                    variables=[model.variables[0], unknown],
                    events=np.zeros((3, 2)),
                )
            ]
        )


def test_a_marginal_leaves_the_circuit_it_is_taken_of_unchanged(any_circuit):
    layered = RustworkxCircuitToLayeredCircuitConverter.convert(data=any_circuit)
    variables = list(layered.variables)
    np.random.seed(0)
    samples = layered.sample(number_of_samples=50)
    likelihoods = layered.log_likelihood(events=samples)
    layered.marginal(variables=variables[:1])
    assert list(layered.variables) == variables
    np.testing.assert_allclose(layered.log_likelihood(events=samples), likelihoods)


def test_marginal_of_a_circuit_with_shared_leaves(shared_children_circuit, x):
    """
    ``p(x) = 0.5 * sum_x_1(x) + 0.5 * sum_x_2(x)``, which is ``0.5 * 0.8 + 0.5 * 0.3``
    on ``(0, 1)`` and ``0.5 * 0.2 + 0.5 * 0.7`` on ``(1, 2)``.
    """
    layered = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=shared_children_circuit
    )
    marginal = layered.marginal(variables=[x])
    np.testing.assert_allclose(
        marginal.likelihood(events=np.array([[0.5], [1.5]])), np.array([0.55, 0.45])
    )

    # the same density, obtained by integrating y out of the joint
    grid = np.linspace(0, 2, 20001)
    for value, expected in ((0.5, 0.55), (1.5, 0.45)):
        joint = layered.likelihood(
            events=np.stack([np.full_like(grid, value), grid], axis=-1)
        )
        assert float(np.trapezoid(joint, grid)) == pytest.approx(expected, abs=1e-3)


def test_marginal_of_a_discrete_variable(mixed_circuit, count):
    """
    The marginal over a discrete variable has the likelihood of the rustworkx marginal.
    """
    marginal = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=mixed_circuit
    ).marginal(variables=[count])
    assert list(marginal.variables) == [count]
    grid = np.array([[0], [1], [2], [3]])
    np.testing.assert_allclose(
        marginal.log_likelihood(events=grid),
        mixed_circuit.marginal(variables=[count]).log_likelihood(events=grid),
    )


def test_marginal_of_a_variable_that_is_not_modeled(deterministic_mixture, z):
    assert (
        RustworkxCircuitToLayeredCircuitConverter.convert(
            data=deterministic_mixture
        ).marginal(variables=[z])
        is None
    )


def test_marginal_does_not_change_the_original(deterministic_mixture, x, y):
    layered = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=deterministic_mixture
    )
    layered.marginal(variables=[x])
    assert list(layered.variables) == [x, y]


# %% serialization


def test_json_round_trip(any_circuit):
    """
    A layered circuit restored from JSON has its variables and its likelihood.
    """
    layered = RustworkxCircuitToLayeredCircuitConverter.convert(data=any_circuit)
    restored = from_json(to_json(layered))
    assert isinstance(restored, LayeredProbabilisticCircuit)
    assert list(restored.variables) == list(layered.variables)
    samples = any_circuit.sample(number_of_samples=200)
    np.testing.assert_allclose(
        restored.log_likelihood(events=samples), layered.log_likelihood(events=samples)
    )


def test_json_round_trip_of_a_truncated_gaussian_layer(gaussian_circuit, x, y):
    """
    A truncated layered circuit restored from JSON has its likelihood.
    """
    event = SimpleEvent.from_data(
        {x: closed(-2.0, 1.0), y: closed(-1.0, 3.0)}
    ).as_composite_set()
    truncated = (
        RustworkxCircuitToLayeredCircuitConverter.convert(data=gaussian_circuit)
        .truncated(event=event)
        .distribution
    )
    restored = from_json(to_json(truncated))
    samples = truncated.sample(number_of_samples=200)
    np.testing.assert_allclose(
        restored.log_likelihood(events=samples),
        truncated.log_likelihood(events=samples),
    )


def test_json_round_trip_of_a_conditioned_circuit(overlapping_mixture, x):
    """
    A conditioned layered circuit restored from JSON has its likelihood.
    """
    # conditioning attaches a Dirac delta layer per conditioned variable under a new
    # product root
    conditioned = (
        RustworkxCircuitToLayeredCircuitConverter.convert(data=overlapping_mixture)
        .conditional(point={x: 0.5})
        .distribution
    )
    assert isinstance(conditioned.root, ProductLayer)
    assert any(isinstance(layer, DiracDeltaLayer) for layer in conditioned.layers)

    restored = from_json(to_json(conditioned))
    samples = conditioned.sample(number_of_samples=200)
    np.testing.assert_allclose(
        restored.log_likelihood(events=samples),
        conditioned.log_likelihood(events=samples),
    )


# %% transformations


@pytest.mark.parametrize(
    "transform, upper_end_of_grid",
    [
        (
            lambda circuit, x, y: circuit.apply_translation(
                translation={x: 1.5, y: -0.5}
            ),
            6,
        ),
        (lambda circuit, x, y: circuit.apply_scaling(scaling={x: 2.0, y: 3.0}), 14),
    ],
    ids=["translation", "scaling"],
)
def test_transformation_matches_rustworkx(
    deterministic_mixture, x, y, transform, upper_end_of_grid
):
    """
    Translated or scaled, a layered circuit agrees with the transformed rustworkx
    circuit.
    """
    layered = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=deterministic_mixture
    )
    transform(deterministic_mixture, x, y)
    transform(layered, x, y)
    grid = grid_of(-2, upper_end_of_grid, 20)
    np.testing.assert_allclose(
        layered.log_likelihood(events=grid),
        deterministic_mixture.log_likelihood(events=grid),
    )


def test_renaming_variables_with_a_prefix(deterministic_mixture):
    """
    Prefixing the names of the variables keeps the likelihood of every point.
    """
    layered = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=deterministic_mixture
    )
    samples = np.array([[0.5, 0.5], [2.5, 3.0]])
    before = layered.log_likelihood(events=samples)

    layered.rename_variables_with_prefix(prefix="world")
    assert [variable.name for variable in layered.variables] == ["world.x", "world.y"]
    np.testing.assert_allclose(layered.log_likelihood(events=samples), before)


def test_renaming_keeps_the_column_order(deterministic_mixture, x, y):
    """
    Renaming the variables so that they sort differently moves the columns the layers
    read with them.
    """
    # renaming may reorder the variables, and the layers have to follow
    layered = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=deterministic_mixture
    )
    samples = np.array([[0.5, 0.7], [2.5, 3.0]])
    before = layered.log_likelihood(events=samples)

    layered.update_variables(
        new_variables={x: Continuous(name="z"), y: Continuous(name="a")}
    )
    assert [variable.name for variable in layered.variables] == ["a", "z"]
    np.testing.assert_allclose(layered.log_likelihood(events=samples[:, ::-1]), before)


# %% simplification


def test_normalize_makes_the_weights_sum_to_one(overlapping_mixture):
    """
    Normalizing a circuit whose weights do not sum to one makes them sum to one.
    """
    layered = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=overlapping_mixture
    )
    root = layered.root
    root.log_weights = root.log_weights + 3.0
    samples = np.array([[0.5, 0.5], [2.0, 1.5]])
    before = layered.log_likelihood(events=samples)

    layered.normalize()
    np.testing.assert_allclose(
        root.log_normalization_constants, np.zeros(root.number_of_nodes), atol=1e-12
    )
    np.testing.assert_allclose(layered.log_likelihood(events=samples), before)


def test_simplify_keeps_the_likelihood(deterministic_mixture):
    """
    Simplifying a layered circuit never adds layers and keeps its likelihood.
    """
    layered = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=deterministic_mixture
    )
    samples = np.array([[0.5, 0.5], [2.5, 3.0]])
    before = layered.log_likelihood(events=samples)
    number_of_layers = len(layered.layers)

    layered.simplify()
    assert len(layered.layers) <= number_of_layers
    np.testing.assert_allclose(layered.log_likelihood(events=samples), before)


# %% symbolic values


@pytest.mark.parametrize(
    "domain", [SymbolWithLargeHash, SymbolWithHashBeyondFloatPrecision]
)
def test_a_distribution_over_elements_with_large_hashes_keeps_its_probabilities(
    domain,
):
    """
    A symbolic distribution over elements with large hashes keeps its probabilities in a
    layered circuit.
    """
    variable = Symbolic(name="large_hash", domain=Set.from_iterable(iterable=domain))
    distribution = SymbolicDistribution.from_probabilities_of_elements(
        variable=variable, probabilities={domain.FIRST: 0.25, domain.SECOND: 0.75}
    )
    layer = SymbolicLayer.from_distributions(
        variable_index=0, distributions=[distribution]
    )
    assert dict(
        layer.node_distribution(index=0, variable=variable).probabilities
    ) == dict(distribution.probabilities)


def test_the_support_of_a_symbolic_circuit_agrees_with_rustworkx():
    variable = Symbolic(
        name="beyond_float_precision",
        domain=Set.from_iterable(iterable=SymbolWithHashBeyondFloatPrecision),
    )
    circuit = RxCircuit()
    leaf(
        SymbolicDistribution.from_probabilities_of_elements(
            variable=variable,
            probabilities={
                SymbolWithHashBeyondFloatPrecision.FIRST: 0.25,
                SymbolWithHashBeyondFloatPrecision.SECOND: 0.75,
            },
        ),
        circuit,
    )
    assert (
        RustworkxCircuitToLayeredCircuitConverter.convert(data=circuit).support
        == circuit.support
    )


def test_symbolic_layer_stores_positions_in_the_domain(sparse_symbolic_circuit):
    [symbolic_layer] = [
        layer
        for layer in RustworkxCircuitToLayeredCircuitConverter.convert(
            data=sparse_symbolic_circuit
        ).layers
        if isinstance(layer, SymbolicLayer)
    ]
    assert set(symbolic_layer.states.tolist()) <= set(range(len(SparseLetter)))


def test_log_likelihood_of_a_sparse_symbolic_circuit_agrees_with_rustworkx(
    sparse_symbolic_circuit,
):
    """
    A layered circuit over a symbolic variable with a sparse domain has the likelihood
    of the rustworkx circuit.
    """
    events = np.array(
        [
            [0, 1.5],
            [1, 1.5],
            [2, 2.5],
            [5, 1.5],
        ]
    )
    np.testing.assert_allclose(
        RustworkxCircuitToLayeredCircuitConverter.convert(
            data=sparse_symbolic_circuit
        ).log_likelihood(events=events),
        sparse_symbolic_circuit.log_likelihood(events=events),
    )


def test_samples_are_positions_of_domain_elements(
    sparse_symbolic_circuit, sparse_letter
):
    """
    The samples of a symbolic variable are the positions of its domain elements.
    """
    layered = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=sparse_symbolic_circuit
    )
    samples = layered.sample(number_of_samples=500)
    column = layered.variables.index(sparse_letter)
    assert set(samples[:, column].tolist()) <= set(
        sparse_letter.domain.element_indices.values()
    )
    assert np.isfinite(sparse_symbolic_circuit.log_likelihood(events=samples)).all()


def test_probability_of_an_event_of_a_sparse_symbolic_circuit_agrees_with_rustworkx(
    sparse_symbolic_circuit, x, sparse_letter
):
    event = SimpleEvent.from_data(
        {
            x: closed(0.5, 2.5),
            sparse_letter: Set.from_iterable(
                iterable=[SparseLetter.LOW, SparseLetter.MIDDLE]
            ),
        }
    )
    assert RustworkxCircuitToLayeredCircuitConverter.convert(
        data=sparse_symbolic_circuit
    ).probability_of_simple_event(event=event) == pytest.approx(
        sparse_symbolic_circuit.probability_of_simple_event(event=event)
    )


def test_conditioning_a_sparse_symbolic_circuit_agrees_with_rustworkx(
    sparse_symbolic_circuit, sparse_letter
):
    """
    Conditioning a circuit over a symbolic variable with a sparse domain agrees with the
    rustworkx circuit.
    """
    point = {sparse_letter: SparseLetter.HIGH}
    rx_conditioning = sparse_symbolic_circuit.log_conditional(point=point)
    conditioning = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=sparse_symbolic_circuit
    ).log_conditional(point=point)
    assert conditioning.log_likelihood == pytest.approx(rx_conditioning.log_likelihood)
    samples = conditioning.distribution.sample(number_of_samples=200)
    np.testing.assert_allclose(
        conditioning.distribution.log_likelihood(events=samples),
        rx_conditioning.distribution.log_likelihood(events=samples),
    )


# %% choice of probability table


@pytest.fixture(params=["mixed_circuit", "sparse_symbolic_circuit"])
def discrete_circuit(request) -> RxCircuit:
    """
    Every circuit of this module with discrete leaves.
    """
    return request.getfixturevalue(request.param)


def test_every_discrete_layer_is_stored_sparsely(discrete_circuit):
    sparse = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=discrete_circuit
    ).store_discrete_probabilities_as(table_type=SparseProbabilityTable)
    discrete_layers = [
        layer for layer in sparse.layers if isinstance(layer, DiscreteLayer)
    ]
    assert len(discrete_layers) > 0
    for layer in discrete_layers:
        assert isinstance(layer.table, SparseProbabilityTable)


def test_sparse_and_dense_tables_answer_queries_alike(discrete_circuit, x):
    """
    A circuit storing its discrete probabilities in sparse tables answers queries like
    one storing them in dense tables.
    """
    dense = RustworkxCircuitToLayeredCircuitConverter.convert(data=discrete_circuit)
    sparse = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=discrete_circuit
    ).store_discrete_probabilities_as(table_type=SparseProbabilityTable)
    samples = dense.sample(number_of_samples=300)
    np.testing.assert_allclose(
        sparse.log_likelihood(events=samples), dense.log_likelihood(events=samples)
    )
    event = SimpleEvent.from_data({x: closed(0.5, 2.5)})
    event.fill_missing_variables(variables=dense.variables)
    assert sparse.probability_of_simple_event(event=event) == pytest.approx(
        dense.probability_of_simple_event(event=event)
    )
    dense_truncation = dense.truncated(event=event.as_composite_set())
    sparse_truncation = sparse.truncated(event=event.as_composite_set())
    assert sparse_truncation.probability == pytest.approx(dense_truncation.probability)
    np.testing.assert_allclose(
        sparse_truncation.distribution.log_likelihood(events=samples),
        dense_truncation.distribution.log_likelihood(events=samples),
    )


def test_samples_of_a_sparse_circuit_are_likely_under_the_dense_one(discrete_circuit):
    """
    The samples of a circuit with sparse tables are likely under the same circuit with
    dense tables.
    """
    dense = RustworkxCircuitToLayeredCircuitConverter.convert(data=discrete_circuit)
    sparse = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=discrete_circuit
    ).store_discrete_probabilities_as(table_type=SparseProbabilityTable)
    assert np.isfinite(
        dense.log_likelihood(events=sparse.sample(number_of_samples=300))
    ).all()


# %% layers outside of a circuit


def test_uniform_layer_likelihood():
    """
    Every node of a uniform layer has the density of its interval inside of it and none
    outside.
    """
    layer = uniform_layer_of(0, [(0, 1), (1, 3)])
    assert layer.number_of_nodes == 2
    np.testing.assert_allclose(
        layer.log_likelihood_of_nodes(events=np.array([[0.5], [2.0], [5.0]])),
        np.array([[0.0, -np.inf], [-np.inf, -np.log(2)], [-np.inf, -np.inf]]),
    )


def test_dirac_delta_layer_likelihood():
    """
    A Dirac delta layer gives each node its density at its location and zero elsewhere.
    """
    layer = DiracDeltaLayer(
        node_variables=np.zeros(2, dtype=np.int64),
        location=np.array([0.0, 1.0]),
        density_cap=np.array([1.0, 2.0]),
    )
    np.testing.assert_allclose(
        layer.log_likelihood_of_nodes(events=np.array([[0.0], [1.0], [2.0]])),
        np.array([[0.0, -np.inf], [-np.inf, np.log(2)], [-np.inf, -np.inf]]),
    )


def test_number_of_parameters(overlapping_mixture):
    # two weights on the root plus two bounds for each of the four uniform nodes
    assert (
        RustworkxCircuitToLayeredCircuitConverter.convert(
            data=overlapping_mixture
        ).number_of_parameters
        == 2 + 4 * 2
    )


def test_layers_visits_parents_first(shared_children_circuit):
    order = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=shared_children_circuit
    ).layers
    positions = {id(layer): index for index, layer in enumerate(order)}
    for layer in order:
        for child_layer in layer.child_layers:
            assert positions[id(layer)] < positions[id(child_layer)]


def test_validate_detects_a_shape_mismatch():
    """
    A Dirac delta layer whose locations and densities differ in length is refused.
    """
    with pytest.raises(ShapeMismatchError):
        DiracDeltaLayer(
            node_variables=np.zeros(2, dtype=np.int64),
            location=np.array([0.0, 1.0]),
            density_cap=np.array([1.0]),
        ).validate()


def test_gaussian_layer_likelihood(x):
    """
    A Gaussian layer gives each node the density of its Gaussian.
    """
    layer = GaussianLayer(
        node_variables=np.zeros(2, dtype=np.int64),
        location=np.array([0.0, 2.0]),
        log_scale=np.log([1.0, 0.5]),
    )
    points = np.array([[0.0], [2.0]])
    result = layer.log_likelihood_of_nodes(events=points)
    for node in range(2):
        np.testing.assert_allclose(
            result[:, node],
            layer.node_distribution(index=node, variable=x).log_likelihood(
                events=points
            ),
        )


def test_symbolic_layer_likelihood(letter):
    """
    Every node of a symbolic layer has the log-likelihood of its distribution at the
    positions of the domain elements.
    """
    distributions = [
        SymbolicDistribution.from_probabilities_of_elements(
            variable=letter, probabilities=dict(zip(Letter, probabilities))
        )
        for probabilities in ((0.5, 0.25, 0.25), (0.1, 0.6, 0.3))
    ]
    layer = SymbolicLayer.from_distributions(
        variable_index=0, distributions=distributions
    )
    positions = np.arange(len(letter.domain.all_elements)).reshape(-1, 1)
    result = layer.log_likelihood_of_nodes(events=positions)
    for node, distribution in enumerate(distributions):
        np.testing.assert_allclose(
            result[:, node], distribution.log_likelihood(events=positions)
        )


def test_a_symbolic_layer_has_no_cumulative_distribution(mixed_circuit):
    """
    A symbolic layer has no cumulative distribution function.
    """
    [symbolic_layer] = [
        layer
        for layer in RustworkxCircuitToLayeredCircuitConverter.convert(
            data=mixed_circuit
        ).layers
        if isinstance(layer, SymbolicLayer)
    ]
    with pytest.raises(UndefinedCumulativeDistributionError):
        symbolic_layer.cumulative_distribution_of_nodes(events=np.zeros((1, 3)))


def test_integer_layer_cumulative_distribution(count):
    """
    An integer layer has the cumulative distribution function of its distribution.
    """
    distribution = IntegerDistribution(
        variable=count, probabilities=MissingDict(float, {0: 0.2, 1: 0.3, 2: 0.5})
    )
    layer = IntegerLayer.from_distributions(
        variable_index=0, distributions=[distribution]
    )
    points = np.array([[-1], [0], [1], [2], [3]])
    np.testing.assert_allclose(
        layer.cumulative_distribution_of_nodes(events=points)[:, 0],
        distribution.cumulative_distribution_function(events=points),
    )


# %% support of point masses


@pytest.fixture
def mixture_of_point_masses(x, y) -> RxCircuit:
    """
    A mixture of products of Dirac deltas at locations an interval cannot hold exactly.
    """
    generator = np.random.default_rng(0)
    circuit = RxCircuit()
    root = SumUnit(probabilistic_circuit=circuit)
    for _ in range(20):
        product = ProductUnit(probabilistic_circuit=circuit)
        for variable in (x, y):
            product.add_subcircuit(
                subcircuit=leaf(
                    DiracDeltaDistribution(
                        variable=variable, location=float(generator.uniform(0, 5))
                    ),
                    circuit,
                )
            )
        root.add_subcircuit(subcircuit=product, log_weight=math.log(1 / 20))
    return circuit


def test_the_support_of_point_masses_has_probability_one(mixture_of_point_masses):
    layered = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=mixture_of_point_masses
    )
    assert layered.probability(event=layered.support) == pytest.approx(1.0, abs=1e-9)


def test_every_region_of_the_support_of_point_masses_agrees_with_rustworkx(
    mixture_of_point_masses,
):
    layered = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=mixture_of_point_masses
    )
    for simple_set in mixture_of_point_masses.support.simple_sets:
        assert layered.probability(
            event=simple_set.as_composite_set()
        ) == pytest.approx(
            mixture_of_point_masses.probability(event=simple_set.as_composite_set()),
            abs=1e-9,
        )


# %% structural queries on every array backend


def layered_on_backend(
    rx_circuit: RxCircuit, namespace: ModuleType
) -> LayeredProbabilisticCircuit:
    """
    :param rx_circuit: A circuit of units.
    :param namespace: An array namespace.
    :return: The layered circuit converted from it, with parameters of that namespace.
    """
    return RustworkxCircuitToLayeredCircuitConverter.convert(
        data=rx_circuit
    ).to_namespace(namespace=namespace)


def assert_parameters_belong_to(
    circuit: LayeredProbabilisticCircuit, namespace: ModuleType
) -> None:
    """
    :param circuit: The result of a structural query.
    :param namespace: The array namespace of the circuit the query was asked of.
    """
    expected = array_namespace(namespace.asarray(0.0))
    for parameter in circuit.parameters:
        assert array_namespace(parameter) is expected


def assert_same_distribution_on_backend(
    result: LayeredProbabilisticCircuit,
    expected: LayeredProbabilisticCircuit,
    namespace: ModuleType,
) -> None:
    """
    Assert that the circuit a query returned on a backend keeps the backend of its
    parameters and has the likelihoods of the circuit the query returned on numpy, at
    samples of the latter.

    :param result: The circuit returned on the backend.
    :param expected: The circuit returned on numpy.
    :param namespace: The array namespace of the backend.
    """
    assert_parameters_belong_to(result, namespace)
    samples = expected.sample(number_of_samples=100)
    assert_result_of_backend_equals(
        result.log_likelihood(events=namespace.asarray(samples)),
        expected.log_likelihood(events=samples),
        namespace,
    )


def test_truncation_to_a_simple_event_on_every_backend(any_circuit, array_backend, x):
    """
    Truncating a circuit with parameters of a backend gives the probability and the
    circuit that numpy gives, and the circuit keeps the backend.
    """
    event = SimpleEvent.from_data({x: closed(0.5, 2.5)}).as_composite_set()
    expected = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=any_circuit
    ).log_truncated(event=event.__deepcopy__())
    truncation = layered_on_backend(any_circuit, array_backend).log_truncated(
        event=event.__deepcopy__()
    )
    assert truncation.log_probability == pytest.approx(expected.log_probability)
    assert_same_distribution_on_backend(
        truncation.distribution, expected.distribution, array_backend
    )


def test_truncation_to_disjoint_simple_events_on_every_backend(
    any_circuit, array_backend, x
):
    """
    Truncating a circuit with parameters of a backend to an event of several simple sets
    gives the probability and the circuit that numpy gives.
    """
    event = (
        SimpleEvent.from_data({x: closed(0.2, 0.8)}).as_composite_set()
        | SimpleEvent.from_data({x: closed(1.5, 2.5)}).as_composite_set()
    )
    expected = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=any_circuit
    ).log_truncated(event=event.__deepcopy__())
    truncation = layered_on_backend(any_circuit, array_backend).log_truncated(
        event=event.__deepcopy__()
    )
    assert truncation.log_probability == pytest.approx(expected.log_probability)
    assert_same_distribution_on_backend(
        truncation.distribution, expected.distribution, array_backend
    )


def test_conditioning_on_every_backend(any_circuit, array_backend, x):
    """
    Conditioning a circuit with parameters of a backend gives the density and the
    circuit that numpy gives, and the circuit keeps the backend.
    """
    point = {x: 0.5}
    expected = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=any_circuit
    ).log_conditional(point=point)
    conditioning = layered_on_backend(any_circuit, array_backend).log_conditional(
        point=point
    )
    assert conditioning.log_likelihood == pytest.approx(expected.log_likelihood)
    assert_same_distribution_on_backend(
        conditioning.distribution, expected.distribution, array_backend
    )


def test_marginal_on_every_backend(any_circuit, array_backend, x):
    """
    The marginal of a circuit with parameters of a backend is the numpy marginal, and
    keeps the backend.
    """
    assert_same_distribution_on_backend(
        layered_on_backend(any_circuit, array_backend).marginal(variables=[x]),
        RustworkxCircuitToLayeredCircuitConverter.convert(data=any_circuit).marginal(
            variables=[x]
        ),
        array_backend,
    )


def test_simplification_on_every_backend(any_circuit, array_backend):
    """
    Simplifying a circuit with parameters of a backend keeps its distribution and its
    backend.
    """
    assert_same_distribution_on_backend(
        layered_on_backend(any_circuit, array_backend).simplify(),
        RustworkxCircuitToLayeredCircuitConverter.convert(data=any_circuit),
        array_backend,
    )


def test_folding_on_every_backend(any_circuit, array_backend):
    """
    Folding a circuit with parameters of a backend keeps its distribution and its
    backend.
    """
    assert_same_distribution_on_backend(
        layered_on_backend(any_circuit, array_backend).folded(),
        RustworkxCircuitToLayeredCircuitConverter.convert(data=any_circuit),
        array_backend,
    )


def test_support_and_determinism_on_every_backend(any_circuit, array_backend):
    """
    A circuit with parameters of a backend has the support and the determinism of the
    numpy circuit.
    """
    expected = RustworkxCircuitToLayeredCircuitConverter.convert(data=any_circuit)
    circuit = layered_on_backend(any_circuit, array_backend)
    assert circuit.support == expected.support
    assert circuit.is_deterministic() == expected.is_deterministic()


def test_mode_on_every_backend(deterministic_mixture, array_backend):
    """
    A deterministic circuit with parameters of a backend has the mode of the numpy
    circuit.
    """
    expected = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=deterministic_mixture
    ).log_mode()
    mode = layered_on_backend(deterministic_mixture, array_backend).log_mode()
    assert mode.event == expected.event
    assert mode.log_likelihood == pytest.approx(expected.log_likelihood)


def test_samples_on_every_backend_are_arrays_of_the_backend(
    continuous_circuit, array_backend
):
    """
    The samples of a circuit over continuous variables with parameters of a backend are
    an array of that backend with the shape numpy gives, and lie in the support.
    """
    circuit = layered_on_backend(continuous_circuit, array_backend)
    samples = circuit.sample(number_of_samples=200)
    assert array_namespace(samples) is array_namespace(array_backend.asarray(0.0))
    assert tuple(samples.shape) == (200, len(circuit.variables))
    assert np.all(np.asarray(circuit.log_likelihood(events=samples)) > -np.inf)


def test_a_structural_query_keeps_the_floating_point_type(
    gaussian_circuit, array_backend, x
):
    """
    The circuit a structural query returns computes in the floating point type of the
    circuit it was asked of.
    """
    single = RustworkxCircuitToLayeredCircuitConverter.convert(
        data=gaussian_circuit
    ).to_namespace(namespace=array_backend, floating_point_type=array_backend.float32)
    truncated = single.log_truncated(
        event=SimpleEvent.from_data({x: closed(0.5, 2.5)}).as_composite_set()
    ).distribution
    for parameter in truncated.parameters:
        assert parameter.dtype == array_backend.float32


class InterruptedStructuralQuery(RuntimeError):
    """
    Raised inside a structural query to interrupt it.
    """


def test_an_interrupted_structural_query_keeps_the_backend(
    gaussian_circuit, array_backend
) -> None:
    """
    A circuit whose structural query raises keeps its parameters in its backend.
    """
    circuit = layered_on_backend(gaussian_circuit, array_backend)

    with pytest.raises(InterruptedStructuralQuery):
        with circuit.parameters_moved_to_host():
            raise InterruptedStructuralQuery()

    assert_parameters_belong_to(circuit, array_backend)


def test_the_storage_of_a_circuit_is_read_from_its_floating_point_parameters(
    gaussian_circuit, array_backend
) -> None:
    """
    An integer parameter in front of the floating point ones does not decide where a
    circuit's parameters are stored.
    """
    circuit = layered_on_backend(gaussian_circuit, array_backend)
    expected = circuit.array_storage
    with_integer_first = circuit.copy_with_parameters(
        parameters=[np.arange(len(circuit.parameters[0]))] + circuit.parameters[1:]
    )

    assert with_integer_first.array_storage == expected
