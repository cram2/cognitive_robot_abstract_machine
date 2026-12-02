"""
The data softening of :cite:`liu2021tractable`, section 4.2, as a transformation of the
leaf tables of a circuit.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass

import array_api_compat
import numpy as np
from array_api_compat import array_namespace

from krrood.probabilistic_models.learning.parameters.tractable_regularization.exceptions import (
    KeepProbabilityOutOfRangeError,
    UnsupportedSofteningLayerError,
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
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.probability_table import (
    DenseProbabilityTable,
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
                for array in self.softened_parameters(layer=layer)
            ]
        )

    def softened_parameters(self, *, layer: Layer) -> list[BackendArray]:
        """
        :param layer: A layer of a circuit.
        :return: The parameters of a discrete layer, its logarithmic probabilities
            mixed with those of the other possible states, and the parameters of every
            other layer unchanged.
        :raises UnsupportedSofteningLayerError: If the layer is discrete and its table
            is not dense.
        """
        if not isinstance(layer, DiscreteLayer):
            return layer.parameters
        if not isinstance(layer.table, DenseProbabilityTable):
            raise UnsupportedSofteningLayerError(table_type=type(layer.table))
        table = layer.table
        namespace = table.namespace
        probabilities = table.normalized_probabilities
        is_possible = self.possible_states(layer=layer, probabilities=probabilities)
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
        softened = (
            self.keep_probability * probabilities + (1 - self.keep_probability) * other
        )
        is_positive = softened > 0
        return [
            namespace.where(
                is_possible & is_positive,
                namespace.log(namespace.where(is_positive, softened, 1.0)),
                -namespace.inf,
            )
        ]

    @staticmethod
    def possible_states(
        *, layer: DiscreteLayer, probabilities: NodeStateValues
    ) -> BackendArray:
        """
        :param layer: A discrete layer.
        :param probabilities: The probability of every state for every node.
        :return: Whether every state is possible for the variable of every node.
        """
        namespace = array_namespace(probabilities)
        variables, variable_of_node = np.unique(
            layer.node_variables, return_inverse=True
        )
        node_is_over_variable = namespace.asarray(
            np.equal.outer(variable_of_node, np.arange(len(variables))),
            dtype=probabilities.dtype,
            device=array_api_compat.device(probabilities),
        )
        positive = namespace.astype(probabilities > 0, probabilities.dtype)
        nodes_giving_probability = node_is_over_variable @ (
            namespace.matrix_transpose(node_is_over_variable) @ positive
        )
        return nodes_giving_probability > 0
