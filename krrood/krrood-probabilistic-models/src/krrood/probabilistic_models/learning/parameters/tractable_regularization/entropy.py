"""
The entropy of every node of a circuit over its observed variables and the latent
variables of the sum nodes below it, on the array backend of the circuit's parameters.
"""

from __future__ import annotations

# %% imports
import math
from dataclasses import dataclass

from array_api_compat import array_namespace

from krrood.probabilistic_models.learning.parameters.tractable_regularization.exceptions import (
    UnsupportedEntropyLayerError,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    NodeValues,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.base import (
    InnerLayer,
    Layer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.edge_matrix import (
    RowReduction,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.product_layer import (
    ProductLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.sum_layer import (
    SumLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.discrete_layer import (
    DiscreteLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.gaussian_layer import (
    GaussianLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.probability_table import (
    DenseProbabilityTable,
)


# %% entropies


@dataclass(kw_only=True)
class LatentVariableEntropies:
    """
    The entropy of every node over its observed variables and the latent variables of
    the sum nodes below it, :cite:`liu2021tractable`, section 5.

    It is exact for every smooth and decomposable circuit, which the latent variables
    make deterministic. The entropy of a Gaussian node is its differential entropy.
    """

    root: Layer
    """
    The root layer of the circuit.
    """

    def node_entropies(self) -> dict[Layer, NodeValues]:
        """
        :return: The entropy of every node of every layer, differentiable by the
            parameters of the circuit.
        :raises UnsupportedEntropyLayerError: If a layer has no closed form entropy.
        """
        result: dict[Layer, NodeValues] = {}
        for layer in reversed(self.root.all_layers()):
            if not isinstance(layer, InnerLayer):
                result[layer] = self.input_layer_entropies(layer=layer)
                continue
            entropies_of_child_layers = [
                result[child_layer] for child_layer in layer.child_layers
            ]
            child_entropies = array_namespace(*entropies_of_child_layers).concat(
                entropies_of_child_layers, axis=-1
            )
            result[layer] = self.inner_layer_entropies(
                layer=layer, child_entropies=child_entropies
            )
        return result

    @staticmethod
    def inner_layer_entropies(
        *, layer: InnerLayer, child_entropies: NodeValues
    ) -> NodeValues:
        """
        :param layer: A sum or product layer.
        :param child_entropies: The entropy of every node of its child layers, in the
            order of its columns.
        :return: The entropy of every node of the layer.
        :raises UnsupportedEntropyLayerError: If the layer is neither.
        """
        if isinstance(layer, ProductLayer):
            return layer.edges.reduce_child_values_by_row(
                values=child_entropies, reduction=RowReduction.SUM
            )
        if not isinstance(layer, SumLayer):
            raise UnsupportedEntropyLayerError(layer_type=type(layer))
        namespace = layer.namespace
        weights = layer.normalized_weights
        is_positive = weights > 0
        terms = namespace.where(
            is_positive,
            weights
            * (
                layer.edges.values_of_columns(values=child_entropies)
                - namespace.log(namespace.where(is_positive, weights, 1.0))
            ),
            0.0,
        )
        return layer.edges.reduce_by_row(values=terms, reduction=RowReduction.SUM)

    @staticmethod
    def input_layer_entropies(*, layer: Layer) -> NodeValues:
        """
        :param layer: An input layer.
        :return: The entropy of every node of the layer.
        :raises UnsupportedEntropyLayerError: If the layer is neither a discrete layer
            with a dense table nor a Gaussian layer.
        """
        if isinstance(layer, DiscreteLayer) and isinstance(
            layer.table, DenseProbabilityTable
        ):
            namespace = layer.namespace
            probabilities = layer.table.normalized_probabilities
            is_positive = probabilities > 0
            terms = namespace.where(
                is_positive,
                -probabilities
                * namespace.log(namespace.where(is_positive, probabilities, 1.0)),
                0.0,
            )
            return namespace.sum(terms, axis=1)
        if type(layer) is GaussianLayer:
            return 0.5 * math.log(2 * math.pi * math.e) + layer.log_scale
        raise UnsupportedEntropyLayerError(layer_type=type(layer))
