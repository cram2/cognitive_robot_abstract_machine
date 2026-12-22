"""
Tests that the numeric queries of the univariate input layers run on every supported
array backend and agree with numpy there.
"""

from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass
from types import ModuleType

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import norm
from krrood.random_events.interval import Bound, closed, open
from krrood.random_events.product_algebra import SimpleEvent
from krrood.random_events.set import Set
from krrood.random_events.sigma_algebra import AbstractCompositeSet
from krrood.random_events.variable import Continuous, Integer, Symbolic, Variable
from sortedcontainers import SortedSet
from typing_extensions import Any, Callable

from krrood.probabilistic_models.learning.parameters.expectation_maximization.tensorized_expectation_maximization import (
    NodeCountQueryCache,
)
from krrood.probabilistic_models.distributions.binomial import (
    BinomialDistribution,
    TruncatedBinomialDistribution,
)
from krrood.probabilistic_models.distributions.distributions import (
    IntegerDistribution,
    SymbolicDistribution,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.base import (
    UnivariateInputLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.binomial_layer import (
    BinomialLayer,
    TruncatedBinomialLayer,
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
    DenseProbabilityTable,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.linear_density_layer import (
    LinearDensityLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.uniform_layer import (
    UniformLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.moment_query import (
    MomentQuery,
)
from krrood.probabilistic_models.utils import MissingDict

from .array_backend_comparison import assert_result_of_backend_equals
from .test_layered_probabilistic_circuit import Letter

# %% layers of every type, built with the arrays of a backend


@dataclass(kw_only=True)
class InputLayerQueryCase:
    """
    An input layer of one type, which can be built with the parameters of any array
    backend, and the values and the event its numeric queries are asked for.
    """

    build: Callable[[ModuleType], UnivariateInputLayer]
    """
    Build the layer with the parameters created by an array namespace.
    """

    variable: Variable
    """
    The variable of the layer, the only variable of the circuit.
    """

    values: list[float]
    """
    The values of the variable to evaluate the layer at.
    """

    assignment: AbstractCompositeSet
    """
    The assignment of the variable of the simple event to compute the probability of.
    """

    @property
    def variables(self) -> SortedSet:
        """
        :return: The variables of the circuit.
        """
        return SortedSet([self.variable])

    def events(self, *, namespace: ModuleType) -> Any:
        """
        :param namespace: An array namespace.
        :return: The values as events of shape (#values, 1), an array of that namespace.
        """
        return namespace.asarray(np.array(self.values, dtype=float).reshape(-1, 1))

    @property
    def simple_event(self) -> SimpleEvent:
        """
        :return: The simple event to compute the probability of.
        """
        return SimpleEvent.from_data({self.variable: self.assignment})

    @property
    def moment_query(self) -> MomentQuery:
        """
        :return: The second moment of the variable, centered at a half.
        """
        return MomentQuery.from_maps(
            order={self.variable: 2},
            center={self.variable: 0.5},
            variables=self.variables,
        )


def convert_table_to_namespace(layer: DiscreteLayer, namespace: ModuleType) -> Any:
    """
    :param layer: A discrete layer with a dense table of numpy arrays.
    :param namespace: An array namespace.
    :return: The layer with its log-probabilities in an array of that namespace.
    """
    return dataclasses.replace(
        layer,
        table=DenseProbabilityTable(
            log_probabilities=namespace.asarray(layer.table.log_probabilities)
        ),
    )


@pytest.fixture
def gaussian_case() -> InputLayerQueryCase:
    """
    Gaussians at -1 and 2.
    """
    return InputLayerQueryCase(
        build=lambda namespace: GaussianLayer(
            node_variables=np.zeros(2, dtype=np.int64),
            location=namespace.asarray([-1.0, 2.0]),
            log_scale=namespace.asarray(np.log([0.5, 1.5])),
        ),
        variable=Continuous(name="x"),
        values=[-3.0, -1.0, 0.0, 0.5, 2.0, 7.0],
        assignment=closed(-1.0, 0.5) | closed(1.0, 3.0),
    )


@pytest.fixture
def truncated_gaussian_case() -> InputLayerQueryCase:
    """
    Three truncated Gaussians whose supports have different kinds of bounds.
    """
    return InputLayerQueryCase(
        build=lambda namespace: TruncatedGaussianLayer(
            node_variables=np.zeros(3, dtype=np.int64),
            interval=namespace.asarray([[-1.0, 0.5], [0.0, 3.0], [2.0, 10.0]]),
            bounds=np.array(
                [
                    [int(Bound.CLOSED), int(Bound.OPEN)],
                    [int(Bound.OPEN), int(Bound.CLOSED)],
                    [int(Bound.CLOSED), int(Bound.CLOSED)],
                ],
                dtype=np.int64,
            ),
            location=namespace.asarray([0.0, 2.5, 0.0]),
            log_scale=namespace.asarray(np.log([1.0, 0.5, 2.0])),
        ),
        variable=Continuous(name="x"),
        values=[-2.0, -1.0, 0.0, 0.5, 2.0, 3.0, 11.0],
        assignment=closed(-0.5, 2.5),
    )


@pytest.fixture
def uniform_case() -> InputLayerQueryCase:
    """
    Uniform distributions over [0, 2) and (1, 5].
    """
    return InputLayerQueryCase(
        build=lambda namespace: UniformLayer(
            node_variables=np.zeros(2, dtype=np.int64),
            interval=namespace.asarray([[0.0, 2.0], [1.0, 5.0]]),
            bounds=np.array(
                [
                    [int(Bound.CLOSED), int(Bound.OPEN)],
                    [int(Bound.OPEN), int(Bound.CLOSED)],
                ],
                dtype=np.int64,
            ),
        ),
        variable=Continuous(name="x"),
        values=[-1.0, 0.0, 1.0, 1.5, 2.0, 5.0, 6.0],
        assignment=open(0.5, 1.5) | closed(4.0, 8.0),
    )


@pytest.fixture
def linear_density_case() -> InputLayerQueryCase:
    """
    The density rising as x on [0, 2) and the density falling as 6 - x on (1, 5].
    """
    return InputLayerQueryCase(
        build=lambda namespace: LinearDensityLayer(
            node_variables=np.zeros(2, dtype=np.int64),
            interval=namespace.asarray([[0.0, 2.0], [1.0, 5.0]]),
            bounds=np.array(
                [
                    [int(Bound.CLOSED), int(Bound.OPEN)],
                    [int(Bound.OPEN), int(Bound.CLOSED)],
                ],
                dtype=np.int64,
            ),
            anchor=namespace.asarray([0.0, 0.0]),
            height=namespace.asarray([0.0, 6.0]),
            slope=namespace.asarray([1.0, -1.0]),
        ),
        variable=Continuous(name="x"),
        values=[-1.0, 0.0, 1.0, 1.5, 2.0, 5.0, 6.0],
        assignment=open(0.5, 1.5) | closed(4.0, 8.0),
    )


@pytest.fixture
def dirac_delta_case() -> InputLayerQueryCase:
    """
    Dirac deltas at 0.5 and 3.
    """
    return InputLayerQueryCase(
        build=lambda namespace: DiracDeltaLayer(
            node_variables=np.zeros(2, dtype=np.int64),
            location=namespace.asarray([0.5, 3.0]),
            density_cap=namespace.asarray([1.0, 2.0]),
        ),
        variable=Continuous(name="x"),
        values=[0.0, 0.5, 1.0, 3.0, 4.0],
        assignment=closed(0.0, 1.0),
    )


@pytest.fixture
def integer_case() -> InputLayerQueryCase:
    """
    Two distributions over the integers that share some of their states.
    """
    count = Integer(name="n")
    distributions = [
        IntegerDistribution(
            variable=count, probabilities=MissingDict(float, {1: 0.2, 2: 0.5, 4: 0.3})
        ),
        IntegerDistribution(
            variable=count, probabilities=MissingDict(float, {2: 0.6, 3: 0.4})
        ),
    ]
    layer = IntegerLayer.from_distributions(
        variable_index=0, distributions=distributions
    )
    return InputLayerQueryCase(
        build=lambda namespace: convert_table_to_namespace(layer, namespace),
        variable=count,
        values=[0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        assignment=closed(2, 3),
    )


@pytest.fixture
def binomial_distributions() -> list[BinomialDistribution]:
    """
    Binomial distributions of different trials and offsets, one certain to succeed.
    """
    count = Integer(name="n")
    return [
        BinomialDistribution(
            variable=count, number_of_trials=2, success_probability=0.3, offset=1
        ),
        BinomialDistribution(
            variable=count, number_of_trials=5, success_probability=0.5, offset=-1
        ),
        BinomialDistribution(
            variable=count, number_of_trials=3, success_probability=1.0
        ),
    ]


def binomial_layer_case(layer: BinomialLayer, variable: Integer) -> InputLayerQueryCase:
    """
    :param layer: A binomial layer with numpy parameters.
    :param variable: Its variable.
    :return: The case of the layer, its success probabilities in any backend.
    """
    return InputLayerQueryCase(
        build=lambda namespace: layer.copy_with_parameters(
            parameters=[namespace.asarray(layer.success_probability)]
        ),
        variable=variable,
        values=[-2.0, -1.0, 0.0, 1.0, 1.5, 2.0, 3.0, 4.0, 7.0],
        assignment=closed(0, 1) | closed(3, 6),
    )


@pytest.fixture
def binomial_case(binomial_distributions) -> InputLayerQueryCase:
    """
    The layer of the binomial distributions.
    """
    return binomial_layer_case(
        BinomialLayer.from_distributions(
            variable_index=0, distributions=binomial_distributions
        ),
        binomial_distributions[0].variable,
    )


@pytest.fixture
def truncated_binomial_case(binomial_distributions) -> InputLayerQueryCase:
    """
    The binomial distributions truncated to values that leave one of them none.
    """
    truncated = [
        TruncatedBinomialDistribution(
            variable=distribution.variable,
            number_of_trials=distribution.number_of_trials,
            success_probability=distribution.success_probability,
            offset=distribution.offset,
            truncation_interval=closed(-1, 0) | closed(2, 2),
        )
        for distribution in binomial_distributions
    ]
    return binomial_layer_case(
        TruncatedBinomialLayer.from_distributions(
            variable_index=0, distributions=truncated
        ),
        binomial_distributions[0].variable,
    )


@pytest.fixture
def symbolic_case() -> InputLayerQueryCase:
    """
    Two categorical distributions over :class:`Letter`.
    """
    letter = Symbolic(name="s", domain=Set.from_iterable(iterable=Letter))
    distributions = [
        SymbolicDistribution.from_probabilities_of_elements(
            variable=letter, probabilities={Letter.A: 0.3, Letter.B: 0.7}
        ),
        SymbolicDistribution.from_probabilities_of_elements(
            variable=letter, probabilities={Letter.B: 0.4, Letter.C: 0.6}
        ),
    ]
    layer = SymbolicLayer.from_distributions(
        variable_index=0, distributions=distributions
    )
    return InputLayerQueryCase(
        build=lambda namespace: convert_table_to_namespace(layer, namespace),
        variable=letter,
        values=[0.0, 1.0, 2.0],
        assignment=Set.from_iterable(iterable=[Letter.A, Letter.C]),
    )


@pytest.fixture(
    params=[
        "gaussian_case",
        "truncated_gaussian_case",
        "uniform_case",
        "linear_density_case",
        "dirac_delta_case",
        "integer_case",
        "binomial_case",
        "truncated_binomial_case",
        "symbolic_case",
    ]
)
def input_layer_case(request) -> InputLayerQueryCase:
    """
    An input layer of every univariate type.
    """
    return request.getfixturevalue(request.param)


@pytest.fixture(
    params=[
        "gaussian_case",
        "truncated_gaussian_case",
        "uniform_case",
        "linear_density_case",
        "dirac_delta_case",
        "integer_case",
        "binomial_case",
        "truncated_binomial_case",
    ]
)
def ordered_input_layer_case(request) -> InputLayerQueryCase:
    """
    An input layer of every univariate type over an ordered variable, which has a
    cumulative distribution function and a moment in closed form.
    """
    return request.getfixturevalue(request.param)


# %% numeric queries agree with numpy on every backend


def test_log_likelihood_of_nodes_on_every_backend(input_layer_case, array_backend):
    """
    The log-likelihood of a layer is an array of the backend of its parameters and
    agrees with that of the layer with numpy parameters.
    """
    case = input_layer_case
    assert_result_of_backend_equals(
        case.build(array_backend).log_likelihood_of_nodes(
            events=case.events(namespace=array_backend)
        ),
        case.build(np).log_likelihood_of_nodes(events=case.events(namespace=np)),
        array_backend,
    )


def test_cumulative_distribution_of_nodes_on_every_backend(
    ordered_input_layer_case, array_backend
):
    """
    The cumulative distribution of a layer is an array of the backend of its parameters
    and agrees with that of the layer with numpy parameters.
    """
    case = ordered_input_layer_case
    assert_result_of_backend_equals(
        case.build(array_backend).cumulative_distribution_of_nodes(
            events=case.events(namespace=array_backend)
        ),
        case.build(np).cumulative_distribution_of_nodes(
            events=case.events(namespace=np)
        ),
        array_backend,
    )


def test_probability_of_simple_event_of_nodes_on_every_backend(
    input_layer_case, array_backend
):
    """
    The probability of a simple event under a layer is an array of the backend of its
    parameters and agrees with that of the layer with numpy parameters.
    """
    case = input_layer_case
    assert_result_of_backend_equals(
        case.build(array_backend).probability_of_simple_event_of_nodes(
            event=case.simple_event, variables=case.variables
        ),
        case.build(np).probability_of_simple_event_of_nodes(
            event=case.simple_event, variables=case.variables
        ),
        array_backend,
    )


def test_moment_of_nodes_on_every_backend(ordered_input_layer_case, array_backend):
    """
    The moment of a layer is an array of the backend of its parameters and agrees with
    that of the layer with numpy parameters.
    """
    case = ordered_input_layer_case
    assert_result_of_backend_equals(
        case.build(array_backend).moment_of_nodes(
            query=case.moment_query, variables=case.variables
        ),
        case.build(np).moment_of_nodes(
            query=case.moment_query, variables=case.variables
        ),
        array_backend,
    )


# %% numeric queries compile with jax


def test_log_likelihood_of_nodes_compiles_with_jax(input_layer_case):
    """
    The log-likelihood of a layer with jax parameters runs under :func:`jax.jit` and
    agrees with that of the layer with numpy parameters.
    """
    case = input_layer_case
    with jax.enable_x64(True):
        layer = case.build(jnp)
        result = jax.jit(lambda events: layer.log_likelihood_of_nodes(events=events))(
            case.events(namespace=jnp)
        )
    np.testing.assert_allclose(
        np.asarray(result),
        case.build(np).log_likelihood_of_nodes(events=case.events(namespace=np)),
        rtol=1e-12,
    )


def test_cumulative_distribution_of_nodes_compiles_with_jax(ordered_input_layer_case):
    """
    The cumulative distribution of a layer with jax parameters runs under
    :func:`jax.jit` and agrees with that of the layer with numpy parameters.
    """
    case = ordered_input_layer_case
    with jax.enable_x64(True):
        layer = case.build(jnp)
        result = jax.jit(
            lambda events: layer.cumulative_distribution_of_nodes(events=events)
        )(case.events(namespace=jnp))
    np.testing.assert_allclose(
        np.asarray(result),
        case.build(np).cumulative_distribution_of_nodes(
            events=case.events(namespace=np)
        ),
        rtol=1e-12,
    )


# %% discrete layers over several variables


def separate_symbolic_layers() -> list[SymbolicLayer]:
    """
    :return: Two distributions over a variable of three states and two over a variable
        of two states.
    """
    return [
        SymbolicLayer(
            node_variables=np.zeros(2, dtype=np.int64),
            states=np.arange(3),
            table=DenseProbabilityTable(
                log_probabilities=np.log([[0.2, 0.3, 0.5], [0.6, 0.3, 0.1]])
            ),
        ),
        SymbolicLayer(
            node_variables=np.ones(2, dtype=np.int64),
            states=np.arange(2),
            table=DenseProbabilityTable(
                log_probabilities=np.log([[0.9, 0.1], [0.4, 0.6]])
            ),
        ),
    ]


@pytest.fixture
def rows_of_two_variables() -> np.ndarray:
    """
    Rows of both variables with a known state of each, an unknown value of each, and
    values that are no state of the variable.
    """
    return np.array(
        [
            [0.0, 1.0],
            [2.0, 0.0],
            [np.nan, 1.0],
            [1.0, np.nan],
            [5.0, 2.0],
        ]
    )


def test_a_layer_over_several_variables_agrees_with_its_separate_layers(
    rows_of_two_variables, array_backend
):
    """
    The log-likelihood of a discrete layer over several variables is that of its
    separate layers over one variable each, with unknown values integrated out.
    """
    separate = separate_symbolic_layers()
    layer = convert_table_to_namespace(
        SymbolicLayer.concatenate(layers=separate), array_backend
    )
    assert_result_of_backend_equals(
        layer.log_likelihood_of_nodes(
            events=array_backend.asarray(rows_of_two_variables)
        ),
        np.concatenate(
            [
                single.log_likelihood_of_nodes(events=rows_of_two_variables)
                for single in separate
            ],
            axis=1,
        ),
        array_backend,
    )


def test_a_layer_over_several_variables_records_the_known_values_of_its_nodes(
    rows_of_two_variables, array_backend
):
    """
    A discrete layer over several variables records, for every row and node, whether the
    value of the node's variable is known.
    """
    layer = convert_table_to_namespace(
        SymbolicLayer.concatenate(layers=separate_symbolic_layers()), array_backend
    )
    cache = NodeCountQueryCache(node_offsets={})
    layer.log_likelihood_of_nodes(
        events=array_backend.asarray(rows_of_two_variables), cache=cache
    )
    np.testing.assert_array_equal(
        np.asarray(cache.known_rows[id(layer)]),
        ~np.isnan(rows_of_two_variables[:, layer.node_variables]),
    )


@pytest.mark.parametrize(
    "node_variables", [[0, 0, 1, 1], [0, 1, 1, 1]], ids=["equal", "unequal"]
)
def test_gaussians_over_several_variables_agree_with_their_nodes(
    node_variables, rows_of_two_variables, array_backend
):
    """
    Every Gaussian of a layer over several variables has the log-likelihood it has
    alone, zero where its variable is unknown, however many nodes its variable has.
    """
    location = np.array([0.0, 1.0, -1.0, 2.0])
    log_scale = np.array([0.0, 0.5, -0.5, 1.0])
    layer = GaussianLayer(
        node_variables=np.array(node_variables),
        location=array_backend.asarray(location),
        log_scale=array_backend.asarray(log_scale),
    )
    values = rows_of_two_variables[:, node_variables]
    expected = np.where(
        np.isnan(values),
        0.0,
        norm.logpdf(values, loc=location, scale=np.exp(log_scale)),
    )

    result = layer.log_likelihood_of_nodes(
        events=array_backend.asarray(rows_of_two_variables)
    )

    np.testing.assert_allclose(np.asarray(result), expected, rtol=1e-5)


# %% copies of layers that answered a query


def test_a_layer_that_answered_a_query_can_be_deep_copied(
    input_layer_case, array_backend
):
    """
    A deep copy of a layer whose backend a query has looked up answers that query on the
    same backend, like the original.
    """
    case = input_layer_case
    layer = case.build(array_backend)
    expected = layer.log_likelihood_of_nodes(
        events=case.events(namespace=array_backend)
    )
    assert_result_of_backend_equals(
        copy.deepcopy(layer).log_likelihood_of_nodes(
            events=case.events(namespace=array_backend)
        ),
        np.asarray(expected),
        array_backend,
    )
