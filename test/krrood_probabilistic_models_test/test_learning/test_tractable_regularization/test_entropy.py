"""
Tests of the entropy of the nodes of a circuit over its observed and latent variables.
"""

from __future__ import annotations

# %% imports
import numpy as np
import pytest
from scipy.stats import norm

from krrood.probabilistic_models.learning.parameters.tractable_regularization.entropy import (
    NodeEntropies,
)
from krrood.probabilistic_models.learning.parameters.tractable_regularization.exceptions import (
    UnsupportedEntropyLayerError,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.dirac_delta_layer import (
    DiracDeltaLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.gaussian_layer import (
    GaussianLayer,
)

from ...test_tensorized.conftest import array_backend, edge_matrix_type
from .regularization_circuits import SharedProductsCase


# %% entropies


def test_the_root_entropy_adds_the_entropies_of_the_latent_variables(
    array_backend, edge_matrix_type
):
    """
    The entropy of a node is the entropy of its mixture weights plus the expected
    entropy of its children, and a product adds the entropies of its children.
    """
    case = SharedProductsCase()
    root = case.circuit(namespace=array_backend, edge_matrix_type=edge_matrix_type).root
    entropies = NodeEntropies.from_root(root=root).by_layer
    [mixtures, products] = root.child_layers
    np.testing.assert_allclose(
        np.asarray(entropies[products]), case.product_entropies(), rtol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(entropies[mixtures]), case.mixture_entropies(), rtol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(entropies[root]), [case.root_entropy()], rtol=1e-12
    )


def test_a_gaussian_node_has_its_differential_entropy(array_backend):
    """
    The entropy of a Gaussian node is the differential entropy of its normal
    distribution.
    """
    scales = np.array([0.5, 2.0])
    layer = GaussianLayer(
        node_variables=np.zeros(2, dtype=np.int64),
        location=array_backend.asarray([0.0, 3.0]),
        log_scale=array_backend.asarray(np.log(scales)),
    )
    np.testing.assert_allclose(
        np.asarray(NodeEntropies.from_root(root=layer).by_layer[layer]),
        norm(scale=scales).entropy(),
        rtol=1e-12,
    )


def test_a_layer_without_a_closed_form_entropy_is_refused():
    """
    A Dirac delta layer has no entropy.
    """
    layer = DiracDeltaLayer(
        node_variables=np.zeros(1, dtype=np.int64),
        location=np.array([0.0]),
        density_cap=np.array([1.0]),
    )
    with pytest.raises(UnsupportedEntropyLayerError):
        NodeEntropies.from_root(root=layer)
