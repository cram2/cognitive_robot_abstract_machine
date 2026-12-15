"""
Tests of building the node-wise product of layers, or keeping the only layer.
"""

from __future__ import annotations

# %% imports
import numpy as np
import pytest

from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.product_layer import (
    ProductLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.gaussian_layer import (
    GaussianLayer,
)


# %% fixtures


@pytest.fixture
def gaussian_layers() -> list[GaussianLayer]:
    """
    Two Gaussians over the first variable and two over the second.
    """
    return [
        GaussianLayer(
            node_variables=np.full(2, variable_index, dtype=np.int64),
            location=np.array([0.0, 1.0]),
            log_scale=np.zeros(2),
        )
        for variable_index in range(2)
    ]


# %% node-wise product or only child


def test_a_single_child_is_kept(gaussian_layers):
    """
    With one child layer there is nothing to multiply, so the child itself is the
    result.
    """
    only_child = gaussian_layers[0]

    result = ProductLayer.node_wise_product_or_only_child(child_layers=[only_child])

    assert result is only_child


def test_several_children_are_multiplied_node_wise(gaussian_layers):
    """
    With several child layers the result is their node-wise product.
    """
    result = ProductLayer.node_wise_product_or_only_child(child_layers=gaussian_layers)

    expected = ProductLayer.node_wise_product_of(child_layers=gaussian_layers)
    assert isinstance(result, ProductLayer)
    assert result.child_layers == expected.child_layers
    edges = result.inner_layer_edges
    expected_edges = expected.inner_layer_edges
    assert np.array_equal(edges.nodes, expected_edges.nodes)
    assert np.array_equal(edges.child_layer_indices, expected_edges.child_layer_indices)
    assert np.array_equal(edges.child_nodes, expected_edges.child_nodes)
