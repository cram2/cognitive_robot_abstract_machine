"""
The data softening of :cite:`liu2021tractable`, section 4.2, as a transformation of the
leaf tables of a circuit.
"""

from __future__ import annotations

# %% imports
from abc import ABC, abstractmethod
from dataclasses import dataclass

import array_api_compat
from array_api_compat import array_namespace

from krrood.probabilistic_models.learning.parameters.tractable_regularization.exceptions import (
    KeepProbabilityOutOfRangeError,
    UnsupportedSofteningLayerError,
)
from krrood.probabilistic_models.learning.parameters.layer_rule import (
    DenseTableLayerRule,
    LayerRule,
    RuledLayerType,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    BackendArray,
    NodeStateValues,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.base import (
    Layer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.discrete_layer import (
    DiscreteLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.probability_array import (
    ProbabilityArray,
)


# %% data softening


@dataclass(kw_only=True)
class DataSoftening:
    """
    Softens every observed discrete value: it keeps its state with probability
    :attr:`keep_probability` and moves uniformly to one of the other possible states of
    its variable otherwise.

    A state is possible if some node over the variable gives it a positive probability,
    so the padding of a layer over variables of different domain sizes is not.
    Continuous values stay hard.
    """

    keep_probability: float
    """
    The probability that a value keeps its state, called beta in the paper.
    """

    def __post_init__(self) -> None:
        """
        :raises KeepProbabilityOutOfRangeError: If the keep probability is not between
            zero and one.
        """
        if not 0 <= self.keep_probability <= 1:
            raise KeepProbabilityOutOfRangeError(keep_probability=self.keep_probability)

    def softened_root(self, *, root: Layer) -> Layer:
        """
        :param root: The root layer of a circuit.
        :return: The root of a copy of the circuit whose likelihood of hard data is the
            likelihood of the circuit of the softened data, differentiable by the
            parameters of ``root``.
        :raises UnsupportedSofteningLayerError: If a discrete layer has a table that is
            not dense.
        """
        return root.copy_with_circuit_parameters(
            parameters=[
                array
                for layer in root.all_layers()
                for array in LayerSoftening.from_layer(layer=layer).softened_parameters(
                    keep_probability=self.keep_probability
                )
            ]
        )


# %% layer softening


@dataclass(kw_only=True)
class LayerSoftening(LayerRule[RuledLayerType], ABC):
    """
    How the data softening changes the parameters of one layer.
    """

    @classmethod
    def unsupported_layer_error(
        cls, *, layer_type: type
    ) -> UnsupportedSofteningLayerError:
        return UnsupportedSofteningLayerError(layer_type=layer_type)

    @abstractmethod
    def softened_parameters(self, *, keep_probability: float) -> list[BackendArray]:
        """
        :param keep_probability: The probability that a value keeps its state.
        :return: The parameters of a copy of the layer whose likelihood of hard values
            is the likelihood of the layer of the softened values, in the order of the
            layer's parameters.
        """
        raise NotImplementedError


@dataclass(kw_only=True)
class HardLayerSoftening(LayerSoftening[Layer]):
    """
    The softening of a layer whose values stay hard, which keeps its parameters.
    """

    def softened_parameters(self, *, keep_probability: float) -> list[BackendArray]:
        return self.layer.parameters


@dataclass(kw_only=True)
class DiscreteLayerSoftening(LayerSoftening[DiscreteLayer], DenseTableLayerRule):
    """
    The softening of a discrete layer whose table is a :class:`DenseProbabilityTable`:

    its logarithmic probabilities, every state mixed with the other possible states of
    its variable.
    """

    def softened_parameters(self, *, keep_probability: float) -> list[BackendArray]:
        table = self.layer.table
        namespace = table.namespace
        probabilities = table.normalized_probabilities
        is_possible = self.possible_states(probabilities=probabilities)
        possible_states = namespace.sum(
            namespace.astype(is_possible, probabilities.dtype), axis=1, keepdims=True
        )
        # the mass of the other states is summed rather than taken as one minus the
        # state's own, so that the gradient reaches every state a value may come from
        totals = namespace.sum(probabilities, axis=1, keepdims=True)
        has_other_states = possible_states > 1
        other = namespace.where(
            has_other_states,
            (totals - probabilities)
            / namespace.where(has_other_states, possible_states - 1, 1.0),
            probabilities,
        )
        softened = keep_probability * probabilities + (1 - keep_probability) * other
        return [
            ProbabilityArray(
                probabilities=namespace.where(is_possible, softened, 0.0)
            ).logarithms
        ]

    def possible_states(self, *, probabilities: NodeStateValues) -> BackendArray:
        """
        :param probabilities: The probability of every state for every node.
        :return: Whether every state is possible for the variable of every node.
        """
        namespace = array_namespace(probabilities)
        device = array_api_compat.device(probabilities)
        node_variables = namespace.asarray(
            self.layer.structure_array_copies.placed(
                array=self.layer.node_variables, values=probabilities
            ),
            device=device,
        )
        variables = namespace.arange(
            int(self.layer.node_variables[-1]) + 1, device=device
        )
        node_is_over_variable = namespace.astype(
            node_variables[:, None] == variables[None, :], probabilities.dtype
        )
        positive = namespace.astype(probabilities > 0, probabilities.dtype)
        nodes_giving_probability = node_is_over_variable @ (
            namespace.matrix_transpose(node_is_over_variable) @ positive
        )
        return nodes_giving_probability > 0
