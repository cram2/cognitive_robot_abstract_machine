"""
Tests for products whose factors are nodes of one discrete layer, computed as one matrix
product of indicators of the columns of its table that the values read.
"""

from __future__ import annotations

# %% imports
import dataclasses
from dataclasses import dataclass
from types import ModuleType

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from krrood.random_events.set import Set
from krrood.random_events.variable import Symbolic
from sortedcontainers import SortedSet
from typing_extensions import Any

from krrood.probabilistic_models.learning.structure.region_graph.region_graph import (
    RegionGraph,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.edge_matrix import (
    BlockEdgeMatrix,
    EdgeMatrix,
    SparseEdgeMatrix,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.inner_layer_edge import (
    InnerLayerEdges,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.product_layer import (
    ProductLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.discrete_layer import (
    SymbolicLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.probability_table import (
    DenseProbabilityTable,
    SparseProbabilityTable,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.query_cache import (
    QueryCache,
)

# %% mimics


@dataclass(kw_only=True)
class KnownRowsQueryCache(QueryCache):
    """
    A cache of a pass that reads which values were known.
    """

    @property
    def reads_known_rows(self) -> bool:
        """
        :attr:`QueryCache.reads_known_rows` of a pass that reads them.
        """
        return True


# %% fixtures


@pytest.fixture
def leaves() -> SymbolicLayer:
    """
    Two nodes over each of three variables of three states, one state impossible under
    the first node.
    """
    probabilities = np.array(
        [
            [0.2, 0.0, 0.8],
            [0.3, 0.3, 0.4],
            [0.5, 0.25, 0.25],
            [0.1, 0.6, 0.3],
            [0.7, 0.2, 0.1],
            [0.4, 0.4, 0.2],
        ]
    )
    with np.errstate(divide="ignore"):
        log_probabilities = np.log(probabilities)
    return SymbolicLayer(
        node_variables=np.repeat(np.arange(3), 2),
        states=np.arange(3),
        table=DenseProbabilityTable(log_probabilities=log_probabilities),
    )


@pytest.fixture
def factors() -> list[list[int]]:
    """
    The nodes of the leaves that every product multiplies: one over every variable, two
    over the first and the last, one over the second, and none.
    """
    return [[0, 2, 4], [1, 5], [3], []]


@pytest.fixture
def events() -> np.ndarray:
    """
    Values of the three variables: ordinary ones, an impossible state of the first node,
    an unknown value and a value that is no state.
    """
    return np.array(
        [[0.0, 1.0, 2.0], [1.0, 0.0, 0.0], [2.0, np.nan, 1.0], [0.0, 2.0, 7.0]]
    )


def product_layer_of_factors(
    *,
    leaves: SymbolicLayer,
    factors: list[list[int]],
    edge_matrix_type: type[EdgeMatrix],
) -> ProductLayer:
    """
    :return: The products of the factors over the leaves, the edges stored in the type.
    """
    return ProductLayer.from_edges(
        child_layers=[leaves],
        edges=InnerLayerEdges(
            nodes=np.repeat(
                np.arange(len(factors)), [len(factor) for factor in factors]
            ),
            child_layer_indices=np.zeros(sum(map(len, factors)), dtype=np.int64),
            child_nodes=np.asarray(sum(factors, []), dtype=np.int64),
        ),
        number_of_nodes=len(factors),
        edge_matrix_type=edge_matrix_type,
    )


def summed_log_likelihoods(
    *, leaves: SymbolicLayer, factors: list[list[int]], events: np.ndarray
) -> np.ndarray:
    """
    :return: The log-likelihoods of the leaves, added up per product.
    """
    log_likelihoods = np.asarray(leaves.log_likelihood_of_nodes(events=events))
    return np.stack(
        [log_likelihoods[:, nodes].sum(axis=1) for nodes in factors], axis=1
    )


def leaves_in_namespace(
    *, leaves: SymbolicLayer, namespace: ModuleType, dtype: Any = None
) -> SymbolicLayer:
    """
    :return: The leaves with their table in an array of the namespace.
    """
    return dataclasses.replace(
        leaves,
        table=DenseProbabilityTable(
            log_probabilities=namespace.asarray(
                leaves.table.log_probabilities, dtype=dtype
            )
        ),
    )


# %% products as one matrix product


@pytest.mark.parametrize("edge_matrix_type", [SparseEdgeMatrix, BlockEdgeMatrix])
def test_products_of_discrete_nodes_are_their_summed_log_probabilities(
    leaves, factors, events, edge_matrix_type, array_backend
):
    """
    The leaves give the products the sums of their log-probabilities as one matrix
    product, impossible, unknown and missing states included.
    """
    leaves_of_backend = leaves_in_namespace(leaves=leaves, namespace=array_backend)
    product = product_layer_of_factors(
        leaves=leaves_of_backend, factors=factors, edge_matrix_type=edge_matrix_type
    )
    values = array_backend.asarray(events)

    assert (
        leaves_of_backend.log_likelihood_of_products(
            products=product.child_column_selection.edges,
            events=values,
            cache=QueryCache(),
        )
        is not None
    )
    np.testing.assert_allclose(
        np.asarray(product.log_likelihood_of_nodes(events=values)),
        summed_log_likelihoods(leaves=leaves, factors=factors, events=events),
    )


def test_products_of_discrete_nodes_in_single_precision(leaves, factors, events):
    """
    In single precision the products keep their log-likelihoods and impossible products
    stay impossible.
    """
    product = product_layer_of_factors(
        leaves=leaves_in_namespace(leaves=leaves, namespace=np, dtype=np.float32),
        factors=factors,
        edge_matrix_type=BlockEdgeMatrix,
    )

    result = product.log_likelihood_of_nodes(events=events)

    assert result.dtype == np.float32
    np.testing.assert_allclose(
        result,
        summed_log_likelihoods(leaves=leaves, factors=factors, events=events),
        rtol=1e-6,
    )


def test_gradients_of_products_of_discrete_nodes_are_those_of_their_nodes(
    leaves, factors, events
):
    """
    The gradient of the possible log-likelihoods of the products by the table is that of
    the summed log-likelihoods of the nodes.
    """
    product = product_layer_of_factors(
        leaves=leaves, factors=factors, edge_matrix_type=BlockEdgeMatrix
    )

    def total_of_products(log_probabilities: jnp.ndarray) -> jnp.ndarray:
        """
        :return: The sum of the possible log-likelihoods of the products.
        """
        result = product.copy_with_child_layers(
            child_layers=[leaves.copy_with_parameters(parameters=[log_probabilities])]
        ).log_likelihood_of_nodes(events=jnp.asarray(events))
        return jnp.sum(jnp.where(jnp.isfinite(result), result, 0.0))

    def total_of_nodes(log_probabilities: jnp.ndarray) -> jnp.ndarray:
        """
        :return: The sum of the possible log-likelihoods of the nodes, added up per
            product.
        """
        nodes = leaves.copy_with_parameters(
            parameters=[log_probabilities]
        ).log_likelihood_of_nodes(events=jnp.asarray(events))
        result = jnp.stack([nodes[:, factor].sum(axis=1) for factor in factors], axis=1)
        return jnp.sum(jnp.where(jnp.isfinite(result), result, 0.0))

    with jax.enable_x64(True):
        table = jnp.asarray(leaves.table.log_probabilities)
        result, expected = (
            jax.grad(total)(table) for total in (total_of_products, total_of_nodes)
        )
        np.testing.assert_allclose(np.asarray(result), np.asarray(expected))


# %% products the matrix product does not compute


def test_products_with_two_factors_over_one_variable_read_the_nodes(leaves, events):
    """
    A product of two nodes over one variable is not one column per variable, so the
    leaves leave it to their log-likelihoods, whose sum it still is.
    """
    factors = [[0, 1, 2]]
    product = product_layer_of_factors(
        leaves=leaves, factors=factors, edge_matrix_type=BlockEdgeMatrix
    )

    assert (
        leaves.log_likelihood_of_products(
            products=product.child_column_selection.edges,
            events=events,
            cache=QueryCache(),
        )
        is None
    )
    np.testing.assert_allclose(
        product.log_likelihood_of_nodes(events=events),
        summed_log_likelihoods(leaves=leaves, factors=factors, events=events),
    )


def test_leaves_with_a_sparse_table_leave_products_to_their_nodes(
    leaves, factors, events
):
    """
    A table that does not hold every log-probability as one array computes the log-
    likelihoods of the nodes.
    """
    sparse = leaves.stored_as(table_type=SparseProbabilityTable)
    product = product_layer_of_factors(
        leaves=sparse, factors=factors, edge_matrix_type=BlockEdgeMatrix
    )

    assert (
        sparse.log_likelihood_of_products(
            products=product.child_column_selection.edges,
            events=events,
            cache=QueryCache(),
        )
        is None
    )


def test_a_pass_that_reads_known_rows_records_them_for_the_leaves(
    leaves, factors, events
):
    """
    A pass that reads which values were known evaluates the leaves themselves, which
    record them.
    """
    product = product_layer_of_factors(
        leaves=leaves, factors=factors, edge_matrix_type=BlockEdgeMatrix
    )
    cache = KnownRowsQueryCache()

    product.log_likelihood_of_nodes(events=events, cache=cache)

    assert id(leaves) in cache.known_rows


# %% networks


def test_folded_networks_over_symbolic_variables_multiply_their_leaves_at_once(
    array_backend,
):
    """
    A folded RAT-SPN over symbolic variables with dense tables gives the log-likelihoods
    of the same network with sparse tables and edges, whose products read their leaves.
    """
    np.random.seed(0)
    variables = SortedSet(
        [
            Symbolic(
                name=f"s{index}",
                domain=Set.from_iterable(iterable=[f"a{state}" for state in range(3)]),
            )
            for index in range(9)
        ]
    )
    network = (
        RegionGraph(variables=variables, depth=2, repetitions=3)
        .create_random_region_graph()
        .to_probabilistic_circuit(input_units=4, sum_units=3)
    )
    events = network.sample(number_of_samples=50).astype(float)
    events[0, 2] = np.nan
    expected = (
        network.store_discrete_probabilities_as(table_type=SparseProbabilityTable)
        .store_edges_as(edge_matrix_type=SparseEdgeMatrix)
        .log_likelihood(events=events)
    )
    folded = network.store_discrete_probabilities_as(
        table_type=DenseProbabilityTable
    ).folded()
    [leaves] = [layer for layer in folded.layers if isinstance(layer, SymbolicLayer)]
    [products] = [layer for layer in folded.layers if layer.child_layers == [leaves]]

    assert (
        leaves.log_likelihood_of_products(
            products=products.child_column_selection.edges,
            events=events,
            cache=QueryCache(),
        )
        is not None
    )
    result = folded.to_namespace(namespace=array_backend).log_likelihood(
        events=array_backend.asarray(events)
    )
    np.testing.assert_allclose(np.asarray(result), expected)
