"""
Tests of combining the factors of product layers from only the child nodes they read.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass

import numpy as np
import pytest
from typing_extensions import Any

from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.base import (
    Layer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.edge_matrix import (
    EveryChildNode,
    SelectedChildNodes,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.inner_layer_edge import (
    InnerLayerEdges,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.product_layer import (
    ProductLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.gaussian_layer import (
    GaussianLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.query_cache import (
    QueryCache,
    QueryCacheKey,
)

# %% fixtures


@pytest.fixture
def wide_layer() -> GaussianLayer:
    """
    A thousand Gaussians over the first variable, each at a location of its own.
    """
    return GaussianLayer(
        node_variables=np.zeros(1000, dtype=np.int64),
        location=np.linspace(-5.0, 5.0, 1000),
        log_scale=np.zeros(1000),
    )


@pytest.fixture
def narrow_layer() -> GaussianLayer:
    """
    Two Gaussians over the second variable.
    """
    return GaussianLayer(
        node_variables=np.ones(2, dtype=np.int64),
        location=np.array([0.0, 1.0]),
        log_scale=np.zeros(2),
    )


@pytest.fixture
def product(wide_layer, narrow_layer) -> ProductLayer:
    """
    Two products: node 5 of the wide layer with node 0 of the narrow one, and node 900
    with node 1.
    """
    return ProductLayer.from_edges(
        child_layers=[wide_layer, narrow_layer],
        edges=InnerLayerEdges(
            nodes=np.array([0, 1, 0, 1]),
            child_layer_indices=np.array([0, 0, 1, 1]),
            child_nodes=np.array([5, 900, 0, 1]),
        ),
        number_of_nodes=2,
    )


# %% selection


def test_selection_reads_only_the_child_nodes_of_edges(
    product, wide_layer, narrow_layer
):
    """
    Of the wide child layer only the two nodes the products multiply are read; the
    narrow one is read whole.
    """
    selection = product.edges.child_column_selection(
        child_layer_sizes=(wide_layer.number_of_nodes, narrow_layer.number_of_nodes)
    )

    [wide_nodes, narrow_nodes] = selection.read_child_nodes
    assert isinstance(wide_nodes, SelectedChildNodes)
    assert wide_nodes.nodes.tolist() == [5, 900]
    assert isinstance(narrow_nodes, EveryChildNode)
    assert selection.edges.shape.number_of_columns == 4


def test_the_values_of_a_single_child_layer_are_read_without_a_copy(wide_layer):
    """
    A product layer that reads every node of its only child layer reads the result of
    that layer itself.
    """
    number_of_children = wide_layer.number_of_nodes
    product = ProductLayer.from_edges(
        child_layers=[wide_layer],
        edges=InnerLayerEdges(
            nodes=np.zeros(number_of_children, dtype=np.int64),
            child_layer_indices=np.zeros(number_of_children, dtype=np.int64),
            child_nodes=np.arange(number_of_children),
        ),
        number_of_nodes=1,
    )
    selection = product.edges.child_column_selection(
        child_layer_sizes=(number_of_children,)
    )
    values = np.zeros((2, number_of_children))

    assert selection.read_child_values(child_values=[values]) is values


def test_products_multiply_the_read_child_nodes(product, wide_layer, narrow_layer):
    """
    The log-likelihood of every product is the sum of those of its factors.
    """
    events = np.array([[0.3, 0.2], [-2.0, 1.5]])

    log_likelihoods = product.log_likelihood_of_nodes(events=events)

    wide = wide_layer.log_likelihood_of_nodes(events=events)
    narrow = narrow_layer.log_likelihood_of_nodes(events=events)
    expected = np.stack(
        [wide[:, 5] + narrow[:, 0], wide[:, 900] + narrow[:, 1]], axis=1
    )
    assert np.allclose(log_likelihoods, expected)


# %% products of products


@pytest.fixture
def product_of_one_product(product: ProductLayer) -> ProductLayer:
    """
    One node that multiplies a Gaussian over the third variable with the second node of
    :func:`product`.
    """
    return ProductLayer.from_edges(
        child_layers=[
            product,
            GaussianLayer(
                node_variables=np.full(1, 2),
                location=np.zeros(1),
                log_scale=np.zeros(1),
            ),
        ],
        edges=InnerLayerEdges(
            nodes=np.array([0, 0]),
            child_layer_indices=np.array([0, 1]),
            child_nodes=np.array([1, 0]),
        ),
        number_of_nodes=1,
    )


@dataclass(kw_only=True)
class OffsetQueryCache(QueryCache):
    """
    A cache that adds one to the log-likelihoods of one layer.
    """

    changed_layer: Layer
    """
    The layer whose log-likelihoods are changed.
    """

    def changes_result(self, *, key: QueryCacheKey) -> bool:
        """
        Whether the result is the log-likelihood of :attr:`changed_layer`, see
        :meth:`QueryCache.changes_result`.
        """
        return key == QueryCacheKey.from_query(
            query=type(self.changed_layer).log_likelihood_of_nodes,
            layer=self.changed_layer,
        )

    def stored_result(self, *, key: QueryCacheKey, result: Any) -> Any:
        """
        The result, one added where :meth:`changes_result`, see
        :meth:`QueryCache.stored_result`.
        """
        return result + 1.0 if self.changes_result(key=key) else result


def test_only_the_read_products_are_multiplied(
    product_of_one_product: ProductLayer, product: ProductLayer
):
    """
    A product that reads one of two products gets its log-likelihood without the pass
    evaluating both.
    """
    events = np.array([[0.3, 0.2, 0.1], [-2.0, 1.5, 0.4]])
    cache = QueryCache()

    log_likelihoods = product_of_one_product.log_likelihood_of_nodes(
        events=events, cache=cache
    )

    key = QueryCacheKey.from_query(
        query=ProductLayer.log_likelihood_of_nodes, layer=product
    )
    assert key not in cache.results
    [_, leaf] = product_of_one_product.child_layers
    np.testing.assert_allclose(
        log_likelihoods,
        product.log_likelihood_of_nodes(events=events)[:, 1:]
        + leaf.log_likelihood_of_nodes(events=events),
    )


def test_read_products_are_those_a_pass_changes(
    product_of_one_product: ProductLayer, product: ProductLayer
):
    """
    Where the pass changes the log-likelihoods of the products, the changed ones are
    read.
    """
    events = np.array([[0.3, 0.2, 0.1], [-2.0, 1.5, 0.4]])

    changed = product_of_one_product.log_likelihood_of_nodes(
        events=events, cache=OffsetQueryCache(changed_layer=product)
    )

    np.testing.assert_allclose(
        changed, product_of_one_product.log_likelihood_of_nodes(events=events) + 1.0
    )
