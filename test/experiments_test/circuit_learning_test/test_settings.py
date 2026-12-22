"""
Tests of how a setting places a learned circuit: folded, with its edges stored as the
setting says.
"""

from __future__ import annotations

# %% imports
import numpy as np
import pytest
from krrood_compute_resources.devices import Device

from experiments.circuit_learning.settings import (
    ComputationSetting,
    EdgeRepresentation,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_storage import (
    ArrayLibrary,
    FloatingPointType,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.folding import (
    LayerFolding,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.base import (
    InnerLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.edge_matrix import (
    BlockEdgeMatrix,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.sum_layer import (
    SumLayer,
)

# %% placing


def test_the_joint_probability_tree_is_folded(tree_circuit):
    """
    The circuit of a joint probability tree has one layer per type of layer and height.
    """
    heights = LayerFolding(root=tree_circuit.root).heights
    kinds = [(type(layer), heights[layer]) for layer in tree_circuit.layers]
    assert len(kinds) == len(set(kinds))


def test_placing_keeps_the_likelihood(tree_circuit, dataset):
    """
    A placed circuit gives every test row the likelihood of the circuit it was placed
    from.
    """
    rows = dataset.encoded(frame=dataset.test)
    np.testing.assert_allclose(
        ComputationSetting.host()
        .placed(circuit=tree_circuit)
        .log_likelihood(events=rows),
        tree_circuit.log_likelihood(events=rows),
    )


# %% edges of the benchmark


def test_the_grid_stores_block_edges_only():
    """
    Every setting of the grid keeps the block edges of a folded circuit.
    """
    grid = ComputationSetting.grid(array_libraries=tuple(ArrayLibrary))
    assert {setting.edge_representation for setting in grid} == {
        EdgeRepresentation.BLOCK
    }


def test_the_grid_has_one_setting_per_library_device_and_floating_point_type():
    """
    The grid holds each combination of array library, device and floating point type
    once.
    """
    grid = ComputationSetting.grid(array_libraries=tuple(ArrayLibrary))
    assert len(grid) == len(ArrayLibrary) * len(Device) * len(FloatingPointType)


def test_the_host_stores_block_edges(tree_circuit):
    """
    The host setting stores the edges of every inner layer as a block edge matrix.
    """
    placed = ComputationSetting.host().placed(circuit=tree_circuit)
    inner_layers = [layer for layer in placed.layers if isinstance(layer, InnerLayer)]
    assert any(isinstance(layer, SumLayer) for layer in inner_layers)
    assert all(isinstance(layer.edges, BlockEdgeMatrix) for layer in inner_layers)
