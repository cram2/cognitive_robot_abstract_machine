"""
Tests that the numeric queries of sum and product layers, and of the layered circuits
built from them, run on every supported array backend and agree with numpy there.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from types import ModuleType

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from krrood.random_events.interval import closed, open_closed
from krrood.random_events.product_algebra import SimpleEvent
from krrood.random_events.variable import Continuous
from scipy.special import logsumexp
from sortedcontainers import SortedSet
from typing_extensions import Any

from krrood.probabilistic_models.probabilistic_circuit.tensorized.matrix_shape import (
    MatrixShape2D,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.base import (
    InnerLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.product_layer import (
    ProductLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.sum_layer import (
    SumLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.gaussian_layer import (
    GaussianLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.layered_probabilistic_circuit import (
    LayeredProbabilisticCircuit,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.moment_query import (
    MomentQuery,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.edge_matrix import (
    EdgeMatrix,
    EdgeWeighting,
    RowReduction,
    SparseEdgeMatrix,
    SparseEntries,
)

from .array_backend_comparison import assert_result_of_backend_equals

# %% a circuit built with the arrays of a backend


@dataclass(kw_only=True)
class MixtureOfProductsCase:
    """
    A circuit over two variables whose root mixes two mixtures of products and one of
    the products directly, so the products are shared by two sum layers.

    The sum nodes have different numbers of children and unnormalized weights.
    """

    x: Continuous
    """
    The first variable of the circuit.
    """

    y: Continuous
    """
    The second variable of the circuit.
    """

    @property
    def variables(self) -> SortedSet:
        """
        :return: The variables of the circuit.
        """
        return SortedSet([self.x, self.y])

    def circuit(
        self,
        *,
        namespace: ModuleType,
        edge_matrix_type: type[EdgeMatrix] = SparseEdgeMatrix,
    ) -> LayeredProbabilisticCircuit:
        """
        :param namespace: The array namespace to create the parameters with.
        :param edge_matrix_type: The type of matrix every inner layer stores its edges
            in.
        :return: The circuit with every parameter an array of that namespace.
        """
        leaf_x = GaussianLayer(
            node_variables=np.zeros(2, dtype=np.int64),
            location=namespace.asarray([-1.0, 2.0]),
            log_scale=namespace.asarray(np.log([0.5, 1.5])),
        )
        leaf_y = GaussianLayer(
            node_variables=np.full(2, 1, dtype=np.int64),
            location=namespace.asarray([0.0, 1.0]),
            log_scale=namespace.asarray(np.log([1.0, 2.0])),
        )
        products = ProductLayer.node_wise_product_of(child_layers=[leaf_x, leaf_y])
        products.store_edges_as(edge_matrix_type=edge_matrix_type)
        # node 0 mixes both products, node 1 only the second one
        mixtures = SumLayer.from_entries(
            child_layers=[products],
            log_weights=SparseEntries(
                data=namespace.asarray(np.log([0.3, 0.7, 1.0])),
                rows=np.array([0, 0, 1]),
                columns=np.array([0, 1, 1]),
            ),
            number_of_nodes=2,
            edge_matrix_type=edge_matrix_type,
        )
        root = SumLayer.from_entries(
            child_layers=[mixtures, products],
            log_weights=SparseEntries(
                data=namespace.asarray(np.log([1.0, 0.4, 0.6])),
                rows=np.array([0, 0, 0]),
                columns=np.array([0, 1, 2]),
            ),
            number_of_nodes=1,
            edge_matrix_type=edge_matrix_type,
        )
        return LayeredProbabilisticCircuit(variables=self.variables, root=root)

    def events(self, *, namespace: ModuleType) -> Any:
        """
        :param namespace: An array namespace.
        :return: Values of both variables, an array of that namespace.
        """
        return namespace.asarray(
            np.array([[-1.0, 0.0], [0.5, 0.5], [2.0, 1.0], [3.0, -2.0]])
        )

    @property
    def simple_event(self) -> SimpleEvent:
        """
        :return: A box over both variables to compute the probability of.
        """
        return SimpleEvent.from_data(
            {self.x: closed(-0.5, 2.5), self.y: open_closed(-np.inf, 1.0)}
        )

    @property
    def moment_query(self) -> MomentQuery:
        """
        :return: The mean of the first variable and the second moment of the second one
            around a half.
        """
        return MomentQuery.from_maps(
            order={self.x: 1, self.y: 2},
            center={self.x: 0.0, self.y: 0.5},
            variables=self.variables,
        )


# %% numeric queries agree with numpy on every backend


def test_log_likelihood_on_every_backend(
    mixture_of_products_case, edge_matrix_type, array_backend
):
    """
    The log-likelihood of a circuit with parameters of a backend, of events of that
    backend, is an array of that backend and agrees with numpy.
    """
    case = mixture_of_products_case
    assert_result_of_backend_equals(
        case.circuit(
            namespace=array_backend, edge_matrix_type=edge_matrix_type
        ).log_likelihood(events=case.events(namespace=array_backend)),
        case.circuit(namespace=np).log_likelihood(events=case.events(namespace=np)),
        array_backend,
    )


def test_cumulative_distribution_function_on_every_backend(
    mixture_of_products_case, edge_matrix_type, array_backend
):
    """
    The cumulative distribution of a circuit with parameters of a backend is an array of
    that backend and agrees with numpy.
    """
    case = mixture_of_products_case
    assert_result_of_backend_equals(
        case.circuit(
            namespace=array_backend, edge_matrix_type=edge_matrix_type
        ).cumulative_distribution_function(events=case.events(namespace=array_backend)),
        case.circuit(namespace=np).cumulative_distribution_function(
            events=case.events(namespace=np)
        ),
        array_backend,
    )


def test_probability_of_simple_event_of_nodes_on_every_backend(
    mixture_of_products_case, edge_matrix_type, array_backend
):
    """
    The probability of a simple event under the root of a circuit with parameters of a
    backend is an array of that backend and agrees with numpy.
    """
    case = mixture_of_products_case
    assert_result_of_backend_equals(
        case.circuit(
            namespace=array_backend, edge_matrix_type=edge_matrix_type
        ).root.probability_of_simple_event_of_nodes(
            event=case.simple_event, variables=case.variables
        ),
        case.circuit(namespace=np).root.probability_of_simple_event_of_nodes(
            event=case.simple_event, variables=case.variables
        ),
        array_backend,
    )


def test_moment_of_nodes_on_every_backend(
    mixture_of_products_case, edge_matrix_type, array_backend
):
    """
    The moments of the root of a circuit with parameters of a backend are an array of
    that backend and agree with numpy.
    """
    case = mixture_of_products_case
    assert_result_of_backend_equals(
        case.circuit(
            namespace=array_backend, edge_matrix_type=edge_matrix_type
        ).root.moment_of_nodes(query=case.moment_query, variables=case.variables),
        case.circuit(namespace=np).root.moment_of_nodes(
            query=case.moment_query, variables=case.variables
        ),
        array_backend,
    )


# %% numeric queries compile with jax


def test_log_likelihood_compiles_with_jax(mixture_of_products_case, edge_matrix_type):
    """
    The log-likelihood of a circuit with jax parameters runs under :func:`jax.jit` and
    agrees with numpy.
    """
    case = mixture_of_products_case
    with jax.enable_x64(True):
        circuit = case.circuit(namespace=jnp, edge_matrix_type=edge_matrix_type)
        result = jax.jit(lambda events: circuit.log_likelihood(events=events))(
            case.events(namespace=jnp)
        )
        assert_result_of_backend_equals(
            result,
            case.circuit(namespace=np).log_likelihood(events=case.events(namespace=np)),
            jnp,
        )


def test_cumulative_distribution_function_compiles_with_jax(
    mixture_of_products_case, edge_matrix_type
):
    """
    The cumulative distribution of a circuit with jax parameters runs under
    :func:`jax.jit` and agrees with numpy.
    """
    case = mixture_of_products_case
    with jax.enable_x64(True):
        circuit = case.circuit(namespace=jnp, edge_matrix_type=edge_matrix_type)
        result = jax.jit(circuit.cumulative_distribution_function)(
            events=case.events(namespace=jnp)
        )
        assert_result_of_backend_equals(
            result,
            case.circuit(namespace=np).cumulative_distribution_function(
                events=case.events(namespace=np)
            ),
            jnp,
        )


def test_a_circuit_that_answered_a_query_can_be_deep_copied(
    mixture_of_products_case, edge_matrix_type, array_backend
):
    """
    A circuit whose layers have answered a query, and so know the namespace of their
    parameters, still deep copies into a circuit with the same answers.
    """
    case = mixture_of_products_case
    circuit = case.circuit(namespace=array_backend, edge_matrix_type=edge_matrix_type)
    expected = np.asarray(
        circuit.log_likelihood(events=case.events(namespace=array_backend))
    )
    assert_result_of_backend_equals(
        copy.deepcopy(circuit).log_likelihood(
            events=case.events(namespace=array_backend)
        ),
        expected,
        array_backend,
    )


# %% every edge matrix type answers alike


def test_storing_the_edges_in_another_matrix_keeps_the_log_likelihood(
    mixture_of_products_case, edge_matrix_type
):
    """
    Storing the edges of every inner layer in a matrix of another type changes neither
    the edges nor the log-likelihood.
    """
    case = mixture_of_products_case
    circuit = case.circuit(namespace=np).store_edges_as(
        edge_matrix_type=edge_matrix_type
    )
    assert all(
        type(layer.edges) is edge_matrix_type
        for layer in circuit.layers
        if isinstance(layer, InnerLayer)
    )
    np.testing.assert_allclose(
        circuit.log_likelihood(events=case.events(namespace=np)),
        case.circuit(namespace=np).log_likelihood(events=case.events(namespace=np)),
        rtol=1e-12,
    )


def test_a_truncated_circuit_keeps_the_type_of_its_edge_matrices(
    mixture_of_products_case, edge_matrix_type
):
    """
    Truncating a circuit rebuilds its inner layers with edge matrices of the type they
    had, and the truncation agrees with that of the sparse circuit.
    """
    case = mixture_of_products_case
    event = case.simple_event.as_composite_set()
    truncation = case.circuit(
        namespace=np, edge_matrix_type=edge_matrix_type
    ).truncated(event=event)
    expected = case.circuit(namespace=np).truncated(event=event)
    assert all(
        type(layer.edges) is edge_matrix_type
        for layer in truncation.distribution.layers
        if isinstance(layer, InnerLayer)
    )
    assert truncation.probability == pytest.approx(expected.probability, rel=1e-12)
    np.testing.assert_allclose(
        truncation.distribution.log_likelihood(events=case.events(namespace=np)),
        expected.distribution.log_likelihood(events=case.events(namespace=np)),
        rtol=1e-12,
    )


# %% row reductions on every backend


def reduced_by_definition(
    values: np.ndarray, edges: EdgeMatrix, reduction: RowReduction
) -> np.ndarray:
    """
    :param values: One value per column, the columns in the last axis.
    :param edges: The edges that connect the rows to the columns.
    :param reduction: How the values along the edges of a row are combined.
    :return: The values along the edges of every row combined one row at a time.
    """
    combine = {
        RowReduction.SUM: np.sum,
        RowReduction.PRODUCT: np.prod,
        RowReduction.LOG_SUM_EXP: logsumexp,
    }[reduction]
    return np.stack(
        [
            combine(values[..., edges.columns[edges.rows == row]], axis=-1)
            for row in range(edges.shape.number_of_rows)
        ],
        axis=-1,
    )


@pytest.mark.parametrize("reduction", list(RowReduction))
def test_reduce_by_row_on_every_backend(
    uneven_rows, edge_matrix_type, reduction, array_backend
):
    """
    Reducing the values of the columns along the edges of every row gives an array of
    the backend of the values, and the identity of the reduction for a row without
    edges.
    """
    edges = edge_matrix_type.from_edge_positions(
        rows=uneven_rows.rows, columns=uneven_rows.columns, shape=uneven_rows.shape
    )
    values = np.array(
        [[0.5, -1.0, 2.0, 0.25, -0.5, 1.5], [1.0, 2.0, -3.0, 0.5, 0.75, -0.25]]
    )
    assert_result_of_backend_equals(
        edges.reduce_by_row(
            values=edges.values_of_columns(values=array_backend.asarray(values)),
            reduction=reduction,
        ),
        reduced_by_definition(values, edges, reduction),
        array_backend,
    )


@pytest.mark.parametrize("reduction", list(RowReduction))
def test_reduce_by_column_on_every_backend(edge_matrix_type, reduction, array_backend):
    """
    Reducing the values along the edges into every column gives an array of the backend
    of the values, and the identity of the reduction for a column without edges.
    """
    rows, columns = np.array([0, 0, 1, 2, 2]), np.array([0, 1, 1, 1, 3])
    edges = edge_matrix_type.from_edge_positions(
        rows=rows,
        columns=columns,
        shape=MatrixShape2D(number_of_rows=3, number_of_columns=4),
    )
    values = np.array([[0.5, -1.0, 2.0, 0.25, -0.5], [1.0, 2.0, -3.0, 0.5, 0.75]])
    combine = {
        RowReduction.SUM: np.sum,
        RowReduction.PRODUCT: np.prod,
        RowReduction.LOG_SUM_EXP: logsumexp,
    }[reduction]
    expected = np.stack(
        [combine(values[:, edges.columns == column], axis=-1) for column in range(4)],
        axis=-1,
    )
    assert_result_of_backend_equals(
        edges.reduce_by_column(
            values=array_backend.asarray(values), reduction=reduction
        ),
        expected,
        array_backend,
    )


@pytest.mark.parametrize("reduction", list(RowReduction))
@pytest.mark.parametrize("combination", [RowReduction.SUM, RowReduction.PRODUCT])
def test_reduce_weighted_child_values_by_row_on_every_backend(
    uneven_rows, edge_matrix_type, reduction, combination, array_backend
):
    """
    Reducing the values of the children of every row, each joined with the value of its
    edge, gives an array of the backend of the values that matches joining and reducing
    one row at a time.
    """
    edges = edge_matrix_type.from_edge_positions(
        rows=uneven_rows.rows, columns=uneven_rows.columns, shape=uneven_rows.shape
    )
    values = np.array(
        [[0.5, -1.0, 2.0, 0.25, -0.5, 1.5], [1.0, 2.0, -3.0, 0.5, 0.75, -0.25]]
    )
    edge_values = np.array([0.3, -0.7, 1.1, 0.2, -0.4, 0.9])
    stored = edges.stored_values(
        entries=SparseEntries(
            data=array_backend.asarray(edge_values),
            rows=uneven_rows.rows,
            columns=uneven_rows.columns,
        ),
        padding=0.0,
    )
    weighted_by_edge = np.zeros((2, uneven_rows.shape.number_of_columns))
    weighted_by_edge[:, uneven_rows.columns] = combination.combine(
        namespace=np, first=values[:, uneven_rows.columns], second=edge_values
    )
    assert_result_of_backend_equals(
        edges.reduce_child_values_by_row(
            values=array_backend.asarray(values),
            reduction=reduction,
            weighting=EdgeWeighting(stored=stored, combination=combination),
        ),
        reduced_by_definition(weighted_by_edge, edges, reduction),
        array_backend,
    )
