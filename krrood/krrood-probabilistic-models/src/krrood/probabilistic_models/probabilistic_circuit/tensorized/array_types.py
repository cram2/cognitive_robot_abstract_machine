"""
Names for the kinds of arrays that layered circuits and their learning pass around.

They tell the reader what an array holds and which shape it has. The values numeric
queries take and return may be arrays of any backend; structure, and the values of the
parts that compute on numpy only, are numpy arrays on the host.
"""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass
from types import NotImplementedType

import numpy as np
import numpy.typing as npt
from krrood.adapters.json_serializer import (
    ExternalClassJSONSerializer,
    NumpyNDarrayJSONSerializer,
)
from typing_extensions import Any, TypeAlias

from krrood.probabilistic_models.probabilistic_circuit.tensorized.has_parameter_arrays import (
    HasParameterArrays,
)

# %% values of any backend


class BackendArray(ABC):
    """
    An array of any backend that implements the Python Array API standard, such as a
    :class:`numpy.ndarray`, a :class:`jax.Array` or a :class:`torch.Tensor`.

    The standard defines no class such arrays derive from, so every class that names the
    Array API namespace of its arrays, or exchanges them through DLPack, is a virtual
    subclass.
    """

    @classmethod
    def __subclasshook__(cls, subclass: type) -> bool | NotImplementedType:
        """
        :param subclass: The class to decide on.
        :return: True if the class has ``__array_namespace__`` or ``__dlpack__``, else
            the usual subclass check decides.
        """
        if cls is BackendArray and (
            hasattr(subclass, "__array_namespace__") or hasattr(subclass, "__dlpack__")
        ):
            return True
        return NotImplemented


@dataclass(kw_only=True)
class BackendArrayJSONSerializer(ExternalClassJSONSerializer[BackendArray]):
    """
    JSON serializer for the arrays of a backend other than numpy, which writes their
    values on the host as a numpy array, so that they are read back as one.
    """

    @classmethod
    def to_json(cls, *, instance: BackendArray, **kwargs: Any) -> dict[str, Any]:
        """
        :meth:`NumpyNDarrayJSONSerializer.to_json` of the host copy of the array, so the
        JSON names :class:`numpy.ndarray` as its type.
        """
        return NumpyNDarrayJSONSerializer.to_json(
            instance=HasParameterArrays.host_copy(array=instance), **kwargs
        )

    @classmethod
    def from_json(
        cls, *, data: dict[str, Any], clazz: type[BackendArray], **kwargs: Any
    ) -> np.ndarray:
        """
        :meth:`NumpyNDarrayJSONSerializer.from_json`, which reads the array as a numpy
        array whatever backend it was written from.
        """
        return NumpyNDarrayJSONSerializer.from_json(
            data=data, clazz=np.ndarray, **kwargs
        )


SampleArray: TypeAlias = BackendArray
"""
Samples of all variables of a circuit, shape (#samples, #variables of the circuit).
"""

SampleColumn: TypeAlias = BackendArray
"""
The values of one variable in a set of samples, shape (#samples,).
"""

SampleValues: TypeAlias = BackendArray
"""
One value per sample, shape (#samples,).
"""

NodeValues: TypeAlias = BackendArray
"""
One value per node of a layer, shape (#nodes,).
"""

SampleNodeValues: TypeAlias = BackendArray
"""
One value per sample and node of a layer, shape (#samples, #nodes).
"""

LeafValues: TypeAlias = BackendArray
"""
The values a leaf layer reads in a set of samples: of its one variable, shape
(#samples,), or of the variable of every node, shape (#samples, #nodes).
"""

LeafStateIndices: TypeAlias = BackendArray
"""
An index into the states of a discrete layer for every value of a :data:`LeafValues`
array, in its shape.
"""

SampleNodeMask: TypeAlias = BackendArray
"""
One flag per sample and node of a layer, shape (#samples, #nodes).
"""

NodeVariableValues: TypeAlias = BackendArray
"""
One value per node of a layer and variable of the circuit, shape (#nodes, #variables of
the circuit).
"""

NodeIntervals: TypeAlias = BackendArray
"""
The lower and upper bound of one interval per node of a layer, shape (#nodes, 2).
"""

EdgeValues: TypeAlias = BackendArray
"""
One value per edge of an inner layer, in the order of the edge matrix of the layer.
"""

NodeStateValues: TypeAlias = BackendArray
"""
One value per node of a layer and state of a discrete variable, shape (#nodes, #states).
"""

# %% numpy arrays on the host

SampleRows: TypeAlias = npt.NDArray[np.int64]
"""
Indices of rows of a :data:`SampleArray`.
"""

NodeIndices: TypeAlias = npt.NDArray[np.int64]
"""
Indices of nodes of a layer.
"""

NodeIntegers: TypeAlias = npt.NDArray[np.int64]
"""
One whole number per node of a layer, shape (#nodes,).
"""

NodeStateMask: TypeAlias = npt.NDArray[np.bool_]
"""
One flag per node of a layer and state of a discrete variable, shape (#nodes, #states).
"""

NodeMask: TypeAlias = npt.NDArray[np.bool_]
"""
One flag per node of a layer, shape (#nodes,).
"""

NodeSelection: TypeAlias = NodeIndices | NodeMask
"""
Which nodes of a layer to keep: their indices, or one flag per node.
"""

ArraySelection: TypeAlias = npt.NDArray[np.int64] | npt.NDArray[np.bool_]
"""
Which elements of an array to keep along its last axes: their positions, or one flag per
element.
"""

NodeIntervalBounds: TypeAlias = npt.NDArray[np.int64]
"""
Whether the lower and upper bound of one interval per node of a layer are open or
closed, as :class:`krrood.random_events.interval.Bound` values of shape (#nodes, 2).
"""

NodeScopeValues: TypeAlias = npt.NDArray[np.float64]
"""
One value per node of a layer and variable in the scope of the layer, shape (#nodes,
#variables of the layer).
"""

NodeScopeMatrices: TypeAlias = npt.NDArray[np.float64]
"""
One square matrix over the variables in the scope of a layer per node of the layer,
shape (#nodes, #variables of the layer, #variables of the layer).
"""

NodeScopeLowerTriangles: TypeAlias = npt.NDArray[np.float64]
"""
The entries on and below the diagonal of one square matrix over the variables in the
scope of a layer per node of the layer, row by row, shape (#nodes, n * (n + 1) // 2) for
n variables of the layer.
"""

NodeScopeIntervals: TypeAlias = npt.NDArray[np.float64]
"""
The lower and upper bound of one interval per node of a layer and variable in its scope,
shape (#nodes, #variables of the layer, 2).
"""

NodeScopeIntervalBounds: TypeAlias = npt.NDArray[np.int64]
"""
Whether the bounds of a :data:`NodeScopeIntervals` array are open or closed, as
:class:`krrood.random_events.interval.Bound` values of shape (#nodes, #variables of the
layer, 2).
"""

ScopeValues: TypeAlias = npt.NDArray[np.float64]
"""
One value per variable of a subset of the scope of a layer, shape (#those variables,).
"""

SampleScopeValues: TypeAlias = npt.NDArray[np.float64]
"""
The values of the variables in the scope of a layer in a set of samples, shape
(#samples, #variables of the layer).
"""

HostSampleArray: TypeAlias = npt.NDArray[np.float64]
"""
Samples of all variables of a circuit as a numpy array, shape (#samples, #variables of
the circuit).
"""

ComponentValues: TypeAlias = npt.NDArray[np.float64]
"""
One value per component of a mixture, shape (#components,).
"""

HostSampleValues: TypeAlias = npt.NDArray[np.float64]
"""
One value per sample as a numpy array, shape (#samples,).
"""

SampleStateIndices: TypeAlias = npt.NDArray[np.int64]
"""
An index into the states of every one of some discrete variables in a set of samples,
shape (#samples, #variables).
"""

VariableValues: TypeAlias = npt.NDArray[np.number]
"""
One number per variable of a circuit, shape (#variables of the circuit,).
"""

NodeVariableMask: TypeAlias = npt.NDArray[np.bool_]
"""
One flag per node of a layer and variable of a circuit, shape (#nodes, #variables).
"""

VariableMask: TypeAlias = npt.NDArray[np.bool_]
"""
One flag per variable of a circuit, shape (#variables of the circuit,).
"""

VariableIndices: TypeAlias = npt.NDArray[np.int64]
"""
Indices of variables of a circuit.
"""

VariablePairValues: TypeAlias = npt.NDArray[np.float64]
"""
One value per pair of some variables of a circuit, shape (#variables, #variables).
"""

VariablePairMask: TypeAlias = npt.NDArray[np.bool_]
"""
One boolean per pair of variables, shape (#variables, #variables).
"""

SampleLevels: TypeAlias = npt.NDArray[np.int64]
"""
The level of the value of every one of some variables in a set of samples, counted from
zero per variable as a discretization of the samples gives them, shape (#samples,
#variables).
"""

LevelPairValues: TypeAlias = npt.NDArray[np.float64]
"""
One value per pair of levels of some variables, the levels of all the variables one
after another along both axes, shape (#levels of all variables, #levels of all
variables).
"""

SampleClusterValues: TypeAlias = npt.NDArray[np.float64]
"""
One value per sample and cluster of a clustering of the samples, shape (#samples,
#clusters).
"""

ClusterLevelValues: TypeAlias = npt.NDArray[np.float64]
"""
One value per cluster of a clustering of samples and level of some variables, the levels
of all the variables one after another, shape (#clusters, #levels of all variables).
"""

SampleFeatureValues: TypeAlias = npt.NDArray[np.float64]
"""
One value per sample and feature computed from the samples, shape (#samples, #features).
"""

EdgeMask: TypeAlias = npt.NDArray[np.bool_]
"""
One flag per edge of an inner layer, in the order of the edge matrix of the layer.
"""

DenseEdgeValues: TypeAlias = npt.NDArray[np.float64]
"""
One value per node of a layer and node of one of its child layers, shape (#nodes, #child
nodes): the edges between the two layers as a dense matrix.
"""

NodeColumnMask: TypeAlias = npt.NDArray[np.bool_]
"""
One flag per node of an inner layer and node of its child layers, shape (#nodes, total
number of nodes of the child layers).
"""

States: TypeAlias = npt.NDArray[np.int64]
"""
The states of a discrete variable, sorted ascending: the position of the domain element
for a symbolic variable and the value itself for an integer variable.
"""

StateIndices: TypeAlias = npt.NDArray[np.int64]
"""
Indices into the states of a discrete variable.
"""

StateMask: TypeAlias = npt.NDArray[np.bool_]
"""
One flag per state of a discrete variable.
"""

StateValues: TypeAlias = npt.NDArray[np.float64]
"""
One value per state of a discrete variable, shape (#states,), or k values per state,
shape (#states, k).
"""

ConditionalStateValues: TypeAlias = npt.NDArray[np.float64]
"""
One value per state of a discrete variable given every state of its parent, shape
(#states of the parent, #states).
"""

TableEntryValues: TypeAlias = npt.NDArray[np.float64]
"""
One value per entry of a probability table, in the order the table lists its entries.
"""
