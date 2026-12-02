"""
Exceptions raised by layered circuits and their layers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from typing_extensions import TYPE_CHECKING

from krrood.probabilistic_models.exceptions import ProbabilisticModelException
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    VariableIndices,
)

if TYPE_CHECKING:
    from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.base import (
        Layer,
    )


@dataclass
class UndefinedCumulativeDistributionError(ProbabilisticModelException, TypeError):
    """
    Exception raised when the cumulative distribution function of a layer over an
    unordered variable is queried.
    """

    layer_type: type
    """
    The type of the layer.
    """

    def error_message(self) -> str:
        return (
            f"{self.layer_type.__name__} has no cumulative distribution function, "
            f"since the states of its variable are not ordered."
        )

    def suggest_correction(self) -> str:
        return "Query the cumulative distribution only over ordered variables."


@dataclass
class NonPositiveScaleError(ProbabilisticModelException, ValueError):
    """
    Exception raised when a layer has a scale that is not positive.
    """

    scale: np.ndarray
    """
    The scales that are not positive.
    """

    def error_message(self) -> str:
        return f"The scales {self.scale.tolist()} are not positive."

    def suggest_correction(self) -> str:
        return "Give every node a positive scale."


@dataclass
class CopiesNotAlignedError(ProbabilisticModelException, ValueError):
    """
    Exception raised when copies of a layer graph that are to be stacked differ in their
    structure.
    """

    copies: tuple[Layer, ...]
    """
    The layer at the same position in every copy of the layer graph, in the order of
    the copies.
    """

    path: tuple[int, ...]
    """
    The index of the child layer taken at every step from the roots of the copies down
    to :attr:`copies`.

    Empty if the roots themselves differ.
    """

    @property
    def misaligned_copies(self) -> tuple[int, ...]:
        """
        :return: The index of every copy whose layer differs from the one of the first
            copy in its type, its number of nodes or its number of child layers.
        """
        structures = [
            (type(copy), copy.number_of_nodes, len(copy.child_layers))
            for copy in self.copies
        ]
        return tuple(
            index
            for index, structure in enumerate(structures)
            if structure != structures[0]
        )

    def structure_of_copy(self, index: int) -> str:
        """
        :param index: The index of a copy.
        :return: The type, number of nodes and number of child layers of the layer in
            that copy.
        """
        copy = self.copies[index]
        return (
            f"copy {index} has a {type(copy).__name__} with "
            f"{copy.number_of_nodes} nodes and {len(copy.child_layers)} child layers"
        )

    def error_message(self) -> str:
        return (
            f"The layers reached from the roots through the child layers "
            f"{list(self.path)} differ in their structure: "
            + "; ".join(
                self.structure_of_copy(index) for index in (0, *self.misaligned_copies)
            )
            + "."
        )

    def suggest_correction(self) -> str:
        return (
            "Only stack copies that a structural pass made from the same layer graph "
            "without pruning it."
        )


@dataclass
class UnsupportedArrayBackendError(ProbabilisticModelException, TypeError):
    """
    Exception raised when a numeric query needs the normal distribution functions of an
    array backend for which none are available.
    """

    namespace_name: str
    """
    The name of the Array API namespace of the backend.
    """

    def error_message(self) -> str:
        return (
            f"No normal distribution functions are available for arrays of "
            f"{self.namespace_name}."
        )

    def suggest_correction(self) -> str:
        return "Use numpy or jax arrays."


@dataclass
class HostOnlyQueryError(ProbabilisticModelException, TypeError):
    """
    Exception raised when a structural query or sampling is asked of a circuit whose
    parameters are not numpy arrays.
    """

    backend: str
    """
    The name of the Array API namespace of the parameters.
    """

    def error_message(self) -> str:
        return (
            f"Structural queries and sampling run on numpy only, but the parameters of "
            f"the circuit are arrays of {self.backend}."
        )

    def suggest_correction(self) -> str:
        return (
            "Convert the circuit to numpy first, with "
            "LayeredProbabilisticCircuit.to_namespace(numpy)."
        )


@dataclass(kw_only=True)
class LayerOverSeveralVariablesError(ProbabilisticModelException, ValueError):
    """
    Exception raised when the single variable of a leaf layer is asked of a layer whose
    nodes are over several variables.
    """

    variables: VariableIndices
    """
    The indices of the variables of the nodes of the layer.
    """

    def error_message(self) -> str:
        return (
            f"The nodes of the layer are over the variables {self.variables.tolist()}, "
            f"not over one variable."
        )

    def suggest_correction(self) -> str:
        return "Ask the variable of every node from node_variables instead."


@dataclass(kw_only=True)
class UnsortedNodeVariablesError(ProbabilisticModelException, ValueError):
    """
    Exception raised when the nodes of a leaf layer are not sorted by their variable.
    """

    node_variables: VariableIndices
    """
    The index of the variable of every node of the layer.
    """

    def error_message(self) -> str:
        return (
            f"The variables of the nodes {self.node_variables.tolist()} are not sorted."
        )

    def suggest_correction(self) -> str:
        return (
            "Order the nodes of the layer by their variable, and the edges of its "
            "parents with them."
        )


@dataclass(kw_only=True)
class RootIsNotOneSumUnitError(ProbabilisticModelException, ValueError):
    """
    Exception raised when a circuit whose root is not a single sum unit is to be grown,
    since growing keeps the root one unit that mixes the original and the copied units
    below it.
    """

    root: Layer
    """
    The root layer of the circuit.
    """

    def error_message(self) -> str:
        return (
            f"The root of the circuit to grow is a {type(self.root).__name__} with "
            f"{self.root.number_of_nodes} units, not a single sum unit."
        )

    def suggest_correction(self) -> str:
        return "Grow a circuit whose root is a sum layer with one unit."
