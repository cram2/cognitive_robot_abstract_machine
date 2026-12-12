"""
Converters of rustworkx circuits into layered circuits, one group of units of a type and
scope per layer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sortedcontainers import SortedSet
from typing_extensions import Any

from krrood.probabilistic_models.adapters.rustworkx_tensorized.converter import (
    InputType,
    OutputType,
    RustworkxToTensorizedConverter,
)
from krrood.probabilistic_models.adapters.rustworkx_tensorized.exceptions import (
    NotExactlyOneRootError,
    UnitNotConvertedError,
)
from krrood.probabilistic_models.distributions.binomial import (
    BinomialDistribution,
    TruncatedBinomialDistribution,
)
from krrood.probabilistic_models.distributions.distributions import (
    DiracDeltaDistribution,
    IntegerDistribution,
    SymbolicDistribution,
)
from krrood.probabilistic_models.distributions.gaussian import (
    GaussianDistribution,
    TruncatedGaussianDistribution,
)
from krrood.probabilistic_models.distributions.multivariate_gaussian import (
    MultivariateGaussianDistribution,
)
from krrood.probabilistic_models.distributions.truncated_multivariate_gaussian import (
    TruncatedMultivariateGaussianDistribution,
)
from krrood.probabilistic_models.distributions.uniform import UniformDistribution
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    ProbabilisticCircuit,
    ProductUnit,
    SumUnit,
    Unit,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.base import (
    Layer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.product_layer import (
    ProductLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.sum_layer import (
    SumLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.binomial_layer import (
    BinomialLayer,
    TruncatedBinomialLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.dirac_delta_layer import (
    DiracDeltaLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.discrete_layer import (
    IntegerLayer,
    SymbolicLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.gaussian_layer import (
    GaussianLayer,
    TruncatedGaussianLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.multivariate_gaussian.multivariate_gaussian_layer import (
    MultivariateGaussianLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.multivariate_gaussian.truncated_multivariate_gaussian_layer import (
    TruncatedMultivariateGaussianLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.uniform_layer import (
    UniformLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.layered_probabilistic_circuit import (
    LayeredProbabilisticCircuit,
    LayerNode,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.edge_matrix import (
    SparseEntries,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.inner_layer_edge import (
    InnerLayerEdges,
)


@dataclass(kw_only=True)
class ConvertedLayer:
    """
    A layer created from units of a rustworkx circuit, together with those units.
    """

    layer: Layer
    """
    The created layer.
    """

    units: list[Unit]
    """
    The units the layer was created from, in the order of its nodes.
    """

    node_of_unit: dict[int, int]
    """
    A map from the hash of a unit to the index of its node in the layer.
    """

    @classmethod
    def from_units(cls, *, layer: Layer, units: list[Unit]) -> ConvertedLayer:
        """
        :param layer: The layer created from the units.
        :param units: The units, in the order of the nodes of the layer.
        :return: The converted layer.
        """
        return cls(
            layer=layer,
            units=units,
            node_of_unit={hash(unit): index for index, unit in enumerate(units)},
        )


class UnitsToLayerConverter(RustworkxToTensorizedConverter[InputType, OutputType]):
    """
    Base class for converters of a group of units of one type and scope into one layer.

    The input type is the unit class, or the distribution class for leaves.
    """

    @staticmethod
    def type_of_unit(*, unit: Unit) -> type:
        """
        :param unit: A unit of a rustworkx circuit.
        :return: The distribution class of a leaf, or the class of any other unit.
        """
        return type(unit.distribution) if unit.is_leaf else type(unit)

    @classmethod
    def can_convert(cls, *, data: Any) -> bool:
        """
        See :meth:`Converter.can_convert`.

        :param data: Anything.
        :return: Whether the data is a non-empty list that starts with a unit of the
            input type.
        """
        return (
            isinstance(data, list)
            and len(data) > 0
            and cls.type_of_unit(unit=data[0]) is cls.input_type()
        )


class SumUnitsToSumLayerConverter(UnitsToLayerConverter[SumUnit, SumLayer]):
    """
    Converts sum units into one sum layer.
    """

    @classmethod
    def convert(
        cls, *, data: list[SumUnit], converted_layers: list[ConvertedLayer]
    ) -> ConvertedLayer:
        """
        :param data: The sum units, over the same variables.
        :param converted_layers: The layers converted from their subcircuits.
        :return: The sum layer, with the node of every unit.
        """
        variables = np.array(
            [
                data[0].probabilistic_circuit.variables.index(variable)
                for variable in data[0].variables
            ]
        )

        child_layers = []
        rows, columns, values = [], [], []
        for converted_layer in converted_layers:
            if not np.array_equal(converted_layer.layer.variables, variables):
                continue
            offset = sum(layer.number_of_nodes for layer in child_layers)
            found = False
            for index, unit in enumerate(data):
                for log_weight, subcircuit in unit.log_weighted_subcircuits:
                    if hash(subcircuit) in converted_layer.node_of_unit:
                        rows.append(index)
                        columns.append(
                            offset + converted_layer.node_of_unit[hash(subcircuit)]
                        )
                        values.append(log_weight)
                        found = True
            if found:
                child_layers.append(converted_layer.layer)

        layer = SumLayer.from_entries(
            child_layers=child_layers,
            log_weights=SparseEntries(
                data=np.array(values, dtype=float), rows=rows, columns=columns
            ),
            number_of_nodes=len(data),
        )
        return ConvertedLayer.from_units(layer=layer, units=data)


class ProductUnitsToProductLayerConverter(
    UnitsToLayerConverter[ProductUnit, ProductLayer]
):
    """
    Converts product units into one product layer.
    """

    @classmethod
    def convert(
        cls, *, data: list[ProductUnit], converted_layers: list[ConvertedLayer]
    ) -> ConvertedLayer:
        """
        :param data: The product units, over the same variables.
        :param converted_layers: The layers converted from their subcircuits.
        :return: The product layer, with the node of every unit.
        """
        used_layers: list[ConvertedLayer] = []
        row_of_layer: dict[int, int] = {}
        rows, columns, values = [], [], []

        for unit_index, unit in enumerate(data):
            subcircuit_hashes = {hash(subcircuit) for subcircuit in unit.subcircuits}
            for layer_index, converted_layer in enumerate(converted_layers):
                for subcircuit_hash in subcircuit_hashes:
                    if subcircuit_hash not in converted_layer.node_of_unit:
                        continue
                    if layer_index not in row_of_layer:
                        row_of_layer[layer_index] = len(used_layers)
                        used_layers.append(converted_layer)
                    rows.append(row_of_layer[layer_index])
                    columns.append(unit_index)
                    values.append(converted_layer.node_of_unit[subcircuit_hash])

        edges = InnerLayerEdges(
            nodes=np.array(columns, dtype=np.int64),
            child_layer_indices=np.array(rows, dtype=np.int64),
            child_nodes=np.array(values, dtype=np.int64),
        )
        layer = ProductLayer.from_edges(
            child_layers=[converted_layer.layer for converted_layer in used_layers],
            edges=edges,
            number_of_nodes=len(data),
        )
        return ConvertedLayer.from_units(layer=layer, units=data)


class LeavesToInputLayerConverter(UnitsToLayerConverter[InputType, OutputType]):
    """
    Base class for converters of leaves whose distributions are of one class into the
    input layer that holds that class.
    """

    @classmethod
    def convert(
        cls, *, data: list[Unit], converted_layers: list[ConvertedLayer]
    ) -> ConvertedLayer:
        """
        :return: The input layer of the distributions of the leaves, one node per leaf.
        """
        layer = cls.output_type().from_distributions(
            variable_index=data[0].probabilistic_circuit.variables.index(
                data[0].variable
            ),
            distributions=[unit.distribution for unit in data],
        )
        return ConvertedLayer.from_units(layer=layer, units=data)


class DiracDeltaLeavesToDiracDeltaLayerConverter(
    LeavesToInputLayerConverter[DiracDeltaDistribution, DiracDeltaLayer]
): ...


class UniformLeavesToUniformLayerConverter(
    LeavesToInputLayerConverter[UniformDistribution, UniformLayer]
): ...


class GaussianLeavesToGaussianLayerConverter(
    LeavesToInputLayerConverter[GaussianDistribution, GaussianLayer]
): ...


class TruncatedGaussianLeavesToTruncatedGaussianLayerConverter(
    LeavesToInputLayerConverter[TruncatedGaussianDistribution, TruncatedGaussianLayer]
): ...


class SymbolicLeavesToSymbolicLayerConverter(
    LeavesToInputLayerConverter[SymbolicDistribution, SymbolicLayer]
): ...


class IntegerLeavesToIntegerLayerConverter(
    LeavesToInputLayerConverter[IntegerDistribution, IntegerLayer]
): ...


class BinomialLeavesToBinomialLayerConverter(
    LeavesToInputLayerConverter[BinomialDistribution, BinomialLayer]
):
    """
    Converts leaves of binomial distributions into a :class:`BinomialLayer`.
    """


class TruncatedBinomialLeavesToTruncatedBinomialLayerConverter(
    LeavesToInputLayerConverter[TruncatedBinomialDistribution, TruncatedBinomialLayer]
):
    """
    Converts leaves of truncated binomial distributions into a
    :class:`TruncatedBinomialLayer`.
    """


class MultivariateLeavesToLayerConverter(UnitsToLayerConverter[InputType, OutputType]):
    """
    Base class for converters of leaves whose distributions are over several variables
    at once into the layer that holds their class.
    """

    @classmethod
    def convert(
        cls, *, data: list[Unit], converted_layers: list[ConvertedLayer]
    ) -> ConvertedLayer:
        """
        :return: The input layer of the distributions of the leaves over the variables of the
            circuit, one node per leaf.
        """
        layer = cls.output_type().from_distributions(
            variables=data[0].probabilistic_circuit.variables,
            distributions=[unit.distribution for unit in data],
        )
        return ConvertedLayer.from_units(layer=layer, units=data)


class MultivariateGaussianLeavesToMultivariateGaussianLayerConverter(
    MultivariateLeavesToLayerConverter[
        MultivariateGaussianDistribution, MultivariateGaussianLayer
    ]
): ...


class TruncatedMultivariateGaussianLeavesToTruncatedMultivariateGaussianLayerConverter(
    MultivariateLeavesToLayerConverter[
        TruncatedMultivariateGaussianDistribution, TruncatedMultivariateGaussianLayer
    ]
):
    """
    .. note::
        A layer has one burn-in period length and one way to integrate moments for all
        of its nodes. Both are taken from the first leaf.
    """


@dataclass(kw_only=True)
class ConvertedCircuit:
    """
    A layered circuit created from a rustworkx circuit, together with the layers its
    units became.
    """

    circuit: LayeredProbabilisticCircuit
    """
    The created circuit.
    """

    converted_layers: list[ConvertedLayer]
    """
    Every layer of the circuit, with the units it was created from.
    """

    def node_of(self, *, unit: Unit) -> LayerNode:
        """
        :param unit: A unit of the rustworkx circuit.
        :return: The layer and node that the unit became.
        :raises UnitNotConvertedError: If no layer was created from the unit.
        """
        for converted_layer in self.converted_layers:
            node = converted_layer.node_of_unit.get(hash(unit))
            if node is not None:
                return LayerNode(layer=converted_layer.layer, node=node)
        raise UnitNotConvertedError(unit=unit)


class RustworkxCircuitToLayeredCircuitConverter(
    RustworkxToTensorizedConverter[ProbabilisticCircuit, LayeredProbabilisticCircuit]
):
    """
    Convert a rustworkx circuit into a layered circuit, one level of the rustworkx
    circuit at a time from the leaves up.
    """

    @classmethod
    def convert(cls, *, data: ProbabilisticCircuit) -> LayeredProbabilisticCircuit:
        """
        See :meth:`Converter.convert`.

        :param data: The circuit.
        :return: The layered circuit of the same distribution.
        """
        return cls.convert_with_layers(data=data).circuit

    @classmethod
    def convert_with_layers(cls, *, data: ProbabilisticCircuit) -> ConvertedCircuit:
        """
        :param data: The rustworkx circuit.
        :return: The layered circuit, and which layer and node every unit became.
        """
        converted_layers: list[ConvertedLayer] = []
        for units in reversed(list(data.layers)):
            converted_layers = [
                RustworkxToTensorizedConverter.convert(
                    data=group, converted_layers=converted_layers
                )
                for group in cls.groups_of_level(units=units)
            ] + converted_layers

        roots = [
            converted_layer
            for converted_layer in converted_layers
            if converted_layer.units[0] is data.root
        ]
        if len(roots) != 1:
            raise NotExactlyOneRootError(number_of_roots=len(roots))
        return ConvertedCircuit(
            circuit=LayeredProbabilisticCircuit(
                variables=SortedSet(data.variables), root=roots[0].layer
            ),
            converted_layers=converted_layers,
        )

    @staticmethod
    def groups_of_level(*, units: list[Unit]) -> list[list[Unit]]:
        """
        :param units: The units of one level of a rustworkx circuit.
        :return: The units grouped by exact type and scope, one group per layer.
        """
        groups: dict[tuple[type, tuple], list[Unit]] = {}
        for unit in units:
            key = (UnitsToLayerConverter.type_of_unit(unit=unit), tuple(unit.variables))
            groups.setdefault(key, []).append(unit)
        return list(groups.values())
