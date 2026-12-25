"""
The settings a circuit is trained and queried in: the array library, the device, the
floating point type and the storage of the edges.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from krrood.entity_query_language.backends import (
    EntityQueryLanguageGenerativeBackend,
)
from krrood.entity_query_language.factories import a, variable_from
from krrood_compute_resources.devices import Device
from typing_extensions import Any, Self

from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_storage import (
    ArrayLibrary,
    ArrayStorage,
    FloatingPointType,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.edge_matrix import (
    BlockEdgeMatrix,
    DenseEdgeMatrix,
    EdgeMatrix,
    SparseEdgeMatrix,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.layered_probabilistic_circuit import (
    LayeredProbabilisticCircuit,
)

# %% values


class EdgeRepresentation(StrEnum):
    """
    How the edges of a layered circuit's sum and product layers are stored.
    """

    SPARSE = "sparse"
    """
    The row and the column of every edge, as :class:`SparseEdgeMatrix` stores them.
    """

    DENSE = "dense"
    """
    Every entry of the matrix, as :class:`DenseEdgeMatrix` stores them.
    """

    BLOCK = "block"
    """
    Stacked full blocks, as :class:`BlockEdgeMatrix` stores them.
    """


# %% setting


@dataclass(kw_only=True, frozen=True)
class ComputationSetting(ArrayStorage):
    """
    The storage of a circuit's parameters together with the storage of its edges.
    """

    edge_representation: EdgeRepresentation
    """
    The storage of the edges.
    """

    @classmethod
    def reference(cls) -> Self:
        """
        :return: The setting every method that trains on the GPU is measured in first,
            with block edges, which jax compiles fast and which grow with the edges of a
            folded circuit rather than with the square of its nodes.
        """
        return cls(
            array_library=ArrayLibrary.JAX,
            device=Device.GRAPHICS_PROCESSOR,
            floating_point_type=FloatingPointType.FLOAT32,
            edge_representation=EdgeRepresentation.BLOCK,
        )

    @classmethod
    def host(cls) -> Self:
        """
        :return: The setting of methods that learn on the host with numpy alone, with
            block edges.
        """
        return cls(
            array_library=ArrayLibrary.NUMPY,
            device=Device.CENTRAL_PROCESSOR,
            floating_point_type=FloatingPointType.FLOAT64,
            edge_representation=EdgeRepresentation.BLOCK,
        )

    @classmethod
    def grid(
        cls,
        *,
        array_libraries: tuple[ArrayLibrary, ...],
        devices: tuple[Device, ...] = tuple(Device),
    ) -> list[Self]:
        """
        :param array_libraries: The array libraries of the grid.
        :param devices: The devices of the grid.
        :return: Every setting of these libraries and devices with block edges, which
            keep the blocks of a folded circuit, the reference first.
        """
        settings = a(cls)(
            array_library=variable_from(array_libraries),
            device=variable_from(devices),
            floating_point_type=variable_from(tuple(FloatingPointType)),
            edge_representation=EdgeRepresentation.BLOCK,
        )
        return sorted(
            settings.evaluate(backend=EntityQueryLanguageGenerativeBackend()),
            key=lambda setting: setting != cls.reference(),
        )

    @property
    def key(self) -> str:
        """
        :return: A name of the setting usable in file names.
        """
        return "-".join(
            value.value
            for value in (
                self.array_library,
                self.device,
                self.floating_point_type,
                self.edge_representation,
            )
        )

    @property
    def uses_graphics_processor(self) -> bool:
        """
        :return: Whether the setting computes on the GPU.
        """
        return self.device is Device.GRAPHICS_PROCESSOR

    @property
    def edge_matrix_type(self) -> type[EdgeMatrix]:
        """
        :return: The type of edge matrix of the edge storage.
        """
        if self.edge_representation is EdgeRepresentation.DENSE:
            return DenseEdgeMatrix
        if self.edge_representation is EdgeRepresentation.BLOCK:
            return BlockEdgeMatrix
        return SparseEdgeMatrix

    def placed(
        self, *, circuit: LayeredProbabilisticCircuit
    ) -> LayeredProbabilisticCircuit:
        """
        :param circuit: A circuit with host parameters.
        :return: A folded copy of the circuit with its edges and parameters stored as
            this setting says.
        """
        host = circuit.to_namespace(namespace=np).folded()
        host.store_edges_as(edge_matrix_type=self.edge_matrix_type)
        return host.to_namespace(
            namespace=self.namespace,
            device=self.device_object,
            floating_point_type=self.dtype,
        )

    def asarray(self, *, rows: np.ndarray) -> Any:
        """
        :param rows: Rows on the host.
        :return: The rows as an array of this setting.
        """
        return self.namespace.asarray(rows, dtype=self.dtype, device=self.device_object)
