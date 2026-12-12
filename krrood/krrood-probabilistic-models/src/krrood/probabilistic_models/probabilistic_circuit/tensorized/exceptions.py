"""
Exceptions raised by layered circuits and their layers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from typing_extensions import TYPE_CHECKING, Any

from krrood.probabilistic_models.exceptions import ProbabilisticModelException
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    VariableIndices,
)

if TYPE_CHECKING:
    from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.base import (
        Layer,
    )


@dataclass(kw_only=True)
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


@dataclass(kw_only=True)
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


@dataclass(kw_only=True)
class CopiesNotAlignedError(ProbabilisticModelException, ValueError):
    """
    Exception raised when copies of a layer graph that are to be stacked differ in their
    structure.
    """

    copies: tuple[Layer, ...]
    """
    The layer at the same position in every copy of the layer graph, in the order of the
    copies.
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

    def structure_of_copy(self, *, index: int) -> str:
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
                self.structure_of_copy(index=index)
                for index in (0, *self.misaligned_copies)
            )
            + "."
        )

    def suggest_correction(self) -> str:
        return (
            "Only stack copies that a structural pass made from the same layer graph "
            "without pruning it."
        )


@dataclass(kw_only=True)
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
    Exception raised when an operation that needs the root of a circuit to be a single
    sum unit is given a circuit whose root is not.
    """

    root: Layer
    """
    The root layer of the circuit.
    """

    def error_message(self) -> str:
        return (
            f"The root of the circuit is a {type(self.root).__name__} with "
            f"{self.root.number_of_nodes} units, not a single sum unit."
        )

    def suggest_correction(self) -> str:
        return "Use a circuit whose root is a sum layer with one unit."


@dataclass(kw_only=True)
class UnsupportedArrayLibraryError(ProbabilisticModelException, TypeError):
    """
    Exception raised when an array belongs to none of the array libraries circuits
    compute with.
    """

    array_type: type
    """
    The type of the array.
    """

    def error_message(self) -> str:
        return f"Arrays of type {self.array_type.__name__} are not supported."

    def suggest_correction(self) -> str:
        return "Use numpy, jax or torch arrays."


@dataclass(kw_only=True)
class UnsupportedFloatingPointTypeError(ProbabilisticModelException, TypeError):
    """
    Exception raised when an array has a floating point type circuits do not compute in.
    """

    floating_point_type: Any
    """
    The floating point type of the array, as its array library names it.
    """

    def error_message(self) -> str:
        return f"The floating point type {self.floating_point_type} is not supported."

    def suggest_correction(self) -> str:
        return "Use float32 or float64 arrays."
