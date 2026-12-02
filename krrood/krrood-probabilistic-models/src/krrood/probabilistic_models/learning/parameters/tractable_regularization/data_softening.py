"""
The data softening of :cite:`liu2021tractable`, section 4.2, as a transformation of the
leaf tables of a circuit.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass

from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    BackendArray,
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
    its node otherwise.

    A state of probability zero, such as the padding of a layer over variables of
    different domain sizes, is not possible. Continuous values stay hard.
    """

    keep_probability: float
    """
    The probability that a value keeps its state, called beta in the paper.
    """

    def softened_root(self, *, root: Layer) -> Layer:
        """
        :param root: The root layer of a circuit.
        :return: The root of a copy of the circuit whose likelihood of hard data is the
            likelihood of the circuit of the softened data, differentiable by the
            parameters of ``root``.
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
        :return: The parameters of a discrete layer with a dense table, its logarithmic
            probabilities mixed with those of the other possible states, and the
            parameters of every other layer unchanged.
        """
        if not (
            isinstance(layer, DiscreteLayer)
            and isinstance(layer.table, DenseProbabilityTable)
        ):
            return layer.parameters
        table = layer.table
        namespace = table.namespace
        probabilities = table.normalized_probabilities
        is_possible = probabilities > 0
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
        return [
            namespace.where(
                is_possible,
                namespace.log(namespace.where(is_possible, softened, 1.0)),
                -namespace.inf,
            )
        ]
