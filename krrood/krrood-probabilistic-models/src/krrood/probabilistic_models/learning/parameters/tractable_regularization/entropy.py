"""
The entropy of every node of a circuit over its observed variables and the latent
variables of the sum nodes below it, on the array backend of the circuit's parameters.
"""

from __future__ import annotations

# %% imports
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from array_api_compat import array_namespace

from krrood.probabilistic_models.learning.parameters.layer_rule import (
    DenseTableLayerRule,
    LayerRule,
    RuledLayerType,
)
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
from krrood.probabilistic_models.probabilistic_circuit.tensorized.probability_array import (
    ProbabilityArray,
)

# %% node entropies


@dataclass(kw_only=True)
class NodeEntropies:
    """
    The entropy of every node of the layers of a circuit over its observed variables and
    the latent variables of the sum nodes below it, :cite:`liu2021tractable`, section 5.

    It is exact for every smooth and decomposable circuit, which the latent variables
    make deterministic. The entropy of a Gaussian node is its differential entropy.
    """

    by_layer: dict[Layer, NodeValues] = field(default_factory=dict)
    """
    The entropy of every node of every layer, differentiable by the parameters of the
    circuit.
    """

    @classmethod
    def from_root(cls, *, root: Layer) -> NodeEntropies:
        """
        :param root: The root layer of a circuit.
        :return: The entropies of every layer of the circuit.
        :raises UnsupportedEntropyLayerError: If a layer has no closed form entropy.
        """
        result = cls()
        for layer in reversed(root.all_layers()):
            result.by_layer[layer] = LayerEntropy.from_layer(
                layer=layer
            ).node_entropies(entropies_below=result)
        return result

    def child_entropies(self, *, layer: InnerLayer) -> NodeValues:
        """
        :param layer: A layer whose child layers have entropies.
        :return: The entropy of every node of its child layers, in the order of its
            columns.
        """
        entropies = [self.by_layer[child_layer] for child_layer in layer.child_layers]
        return array_namespace(*entropies).concat(entropies, axis=-1)


# %% layer entropies


@dataclass(kw_only=True)
class LayerEntropy(LayerRule[RuledLayerType], ABC):
    """
    The entropy of the nodes of one layer, given those of the layers below it.
    """

    @classmethod
    def unsupported_layer_error(
        cls, *, layer_type: type
    ) -> UnsupportedEntropyLayerError:
        return UnsupportedEntropyLayerError(layer_type=layer_type)

    @abstractmethod
    def node_entropies(self, *, entropies_below: NodeEntropies) -> NodeValues:
        """
        :param entropies_below: The entropies of every layer below the layer.
        :return: The entropy of every node of the layer.
        """
        raise NotImplementedError


@dataclass(kw_only=True)
class ProductLayerEntropy(LayerEntropy[ProductLayer]):
    """
    The entropy of a product node, the sum of the entropies of its children.
    """

    def node_entropies(self, *, entropies_below: NodeEntropies) -> NodeValues:
        return self.layer.edges.reduce_child_values_by_row(
            values=entropies_below.child_entropies(layer=self.layer),
            reduction=RowReduction.SUM,
        )


@dataclass(kw_only=True)
class SumLayerEntropy(LayerEntropy[SumLayer]):
    """
    The entropy of a sum node, the entropy of its weights plus the expected entropy of
    its children.
    """

    def node_entropies(self, *, entropies_below: NodeEntropies) -> NodeValues:
        layer = self.layer
        namespace = layer.namespace
        weights = layer.normalized_weights
        expected_child_entropies = namespace.where(
            weights > 0,
            weights
            * layer.edges.values_of_columns(
                values=entropies_below.child_entropies(layer=layer)
            ),
            0.0,
        )
        return layer.edges.reduce_by_row(
            values=expected_child_entropies
            + ProbabilityArray(probabilities=weights).entropy_terms,
            reduction=RowReduction.SUM,
        )


@dataclass(kw_only=True)
class DiscreteLayerEntropy(LayerEntropy[DiscreteLayer], DenseTableLayerRule):
    """
    The entropy of the nodes of a discrete layer whose table is a
    :class:`DenseProbabilityTable`.
    """

    def node_entropies(self, *, entropies_below: NodeEntropies) -> NodeValues:
        table = self.layer.table
        return table.namespace.sum(
            ProbabilityArray(
                probabilities=table.normalized_probabilities
            ).entropy_terms,
            axis=1,
        )


@dataclass(kw_only=True)
class GaussianLayerEntropy(LayerEntropy[GaussianLayer]):
    """
    The differential entropy of the nodes of a Gaussian layer.
    """

    def node_entropies(self, *, entropies_below: NodeEntropies) -> NodeValues:
        return 0.5 * math.log(2 * math.pi * math.e) + self.layer.log_scale
