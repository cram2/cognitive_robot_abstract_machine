"""
Converters of rustworkx circuits into layered circuits, one group of units of a type and
scope per layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from itertools import chain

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
from krrood.random_events.variable import Variable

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
from krrood.probabilistic_models.distributions.linear_density import (
    LinearDensityDistribution,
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
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.linear_density_layer import (
    LinearDensityLayer,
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


@dataclass(kw_only=True)
class UnitScopes:
    """
    The variables of the units of a rustworkx circuit, each computed once.

    .. warning::
        The scopes are those of the circuit when they were first asked; the circuit
        must not change while they are used.
    """

    scopes: dict[int, tuple[Variable, ...]] = field(default_factory=dict)
    """
    The sorted variables of every unit whose scope was asked, by the hash of the unit.
    """

    def scope(self, *, unit: Unit) -> tuple[Variable, ...]:
        """
        :param unit: A unit of the circuit.
        :return: The variables of the unit, sorted.
        """
        key = hash(unit)
        if key not in self.scopes:
            self.scopes[key] = self.scope_from_subcircuits(unit=unit)
        return self.scopes[key]

    def scope_from_subcircuits(self, *, unit: Unit) -> tuple[Variable, ...]:
        """
        :param unit: A unit of the circuit.
        :return: The variables of the unit, from the scopes of its subcircuits as
            :attr:`Unit.variables` defines them for its type.
        """
        if isinstance(unit, SumUnit):
            return self.scope(unit=unit.subcircuits[0])
        if isinstance(unit, ProductUnit):
            return tuple(
                SortedSet(
                    chain.from_iterable(
                        self.scope(unit=subcircuit) for subcircuit in unit.subcircuits
                    )
                )
            )
        return tuple(unit.variables)


@dataclass(kw_only=True)
class RustworkxConversion:
    """
    The conversion of one rustworkx circuit into layers, one level at a time from the
    leaves up: the layers converted so far and the scopes of the units.
    """

    scopes: UnitScopes
    """
    The variables of every unit of the circuit.
    """

    variables: SortedSet
    """
    The variables of the circuit, in the order the layers index them.
    """

    converted_layers: list[ConvertedLayer] = field(default_factory=list)
    """
    The layers converted so far, those of the latest level first.
    """

    nodes_of_units: dict[int, LayerNode] = field(default_factory=dict)
    """
    The layer and node every converted unit became, by the hash of the unit.
    """

    positions: dict[int, int] = field(default_factory=dict)
    """
    The position of every converted layer in :attr:`converted_layers`, relative to the
    others, by the id of the layer.
    """

    @cached_property
    def variable_indices(self) -> dict[Variable, int]:
        """
        :return: The index of every variable of the circuit.
        """
        return {variable: index for index, variable in enumerate(self.variables)}

    def add_level(self, *, layers: list[ConvertedLayer]) -> None:
        """
        :param layers: The layers converted from the units of the next level, which go
            before every layer converted so far.
        """
        first_position = min(self.positions.values(), default=0) - len(layers)
        for offset, converted_layer in enumerate(layers):
            self.positions[id(converted_layer.layer)] = first_position + offset
            for unit, node in converted_layer.node_of_unit.items():
                self.nodes_of_units[unit] = LayerNode(
                    layer=converted_layer.layer, node=node
                )
        self.converted_layers = layers + self.converted_layers

    def position(self, *, layer: Layer) -> int:
        """
        :param layer: A converted layer.
        :return: Its position relative to the other converted layers.
        """
        return self.positions[id(layer)]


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


@dataclass(kw_only=True)
class EdgesToChildLayer:
    """
    The edges from the sum units of a group to the nodes of one of their child layers.
    """

    layer: Layer
    """
    The child layer.
    """

    rows: list[int] = field(default_factory=list)
    """
    The sum unit of every edge, by its position in the group.
    """

    nodes: list[int] = field(default_factory=list)
    """
    The node of the child layer of every edge.
    """

    log_weights: list[float] = field(default_factory=list)
    """
    The logarithm of the weight of every edge.
    """


class SumUnitsToSumLayerConverter(UnitsToLayerConverter[SumUnit, SumLayer]):
    """
    Converts sum units into one sum layer.
    """

    @classmethod
    def convert(
        cls, *, data: list[SumUnit], conversion: RustworkxConversion
    ) -> ConvertedLayer:
        """
        :param data: The sum units, over the same variables.
        :param conversion: The conversion, with the layers of their subcircuits.
        :return: The sum layer, with the node of every unit.
        """
        variables = np.array(
            [
                conversion.variable_indices[variable]
                for variable in conversion.scopes.scope(unit=data[0])
            ]
        )
        edges_of_child_layers: dict[int, EdgesToChildLayer] = {}
        for index, unit in enumerate(data):
            for log_weight, subcircuit in unit.log_weighted_subcircuits:
                child = conversion.nodes_of_units.get(hash(subcircuit))
                if child is None or not np.array_equal(
                    child.layer.variables, variables
                ):
                    continue
                edges = edges_of_child_layers.setdefault(
                    id(child.layer), EdgesToChildLayer(layer=child.layer)
                )
                edges.rows.append(index)
                edges.nodes.append(child.node)
                edges.log_weights.append(log_weight)

        ordered_edges = sorted(
            edges_of_child_layers.values(),
            key=lambda edges: conversion.position(layer=edges.layer),
        )
        rows, columns, values = [], [], []
        offset = 0
        for edges in ordered_edges:
            rows.extend(edges.rows)
            columns.extend(offset + node for node in edges.nodes)
            values.extend(edges.log_weights)
            offset += edges.layer.number_of_nodes

        layer = SumLayer.from_entries(
            child_layers=[edges.layer for edges in ordered_edges],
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
        cls, *, data: list[ProductUnit], conversion: RustworkxConversion
    ) -> ConvertedLayer:
        """
        :param data: The product units, over the same variables.
        :param conversion: The conversion, with the layers of their subcircuits.
        :return: The product layer, with the node of every unit.
        """
        used_layers: list[Layer] = []
        row_of_layer: dict[int, int] = {}
        rows, columns, values = [], [], []

        for unit_index, unit in enumerate(data):
            children = [
                conversion.nodes_of_units[subcircuit_hash]
                for subcircuit_hash in {
                    hash(subcircuit) for subcircuit in unit.subcircuits
                }
                if subcircuit_hash in conversion.nodes_of_units
            ]
            children.sort(key=lambda child: conversion.position(layer=child.layer))
            for child in children:
                if id(child.layer) not in row_of_layer:
                    row_of_layer[id(child.layer)] = len(used_layers)
                    used_layers.append(child.layer)
                rows.append(row_of_layer[id(child.layer)])
                columns.append(unit_index)
                values.append(child.node)

        edges = InnerLayerEdges(
            nodes=np.array(columns, dtype=np.int64),
            child_layer_indices=np.array(rows, dtype=np.int64),
            child_nodes=np.array(values, dtype=np.int64),
        )
        layer = ProductLayer.from_edges(
            child_layers=used_layers,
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
        cls, *, data: list[Unit], conversion: RustworkxConversion
    ) -> ConvertedLayer:
        """
        :return: The input layer of the distributions of the leaves, one node per leaf.
        """
        layer = cls.output_type().from_distributions(
            variable_index=conversion.variable_indices[data[0].variable],
            distributions=[unit.distribution for unit in data],
        )
        return ConvertedLayer.from_units(layer=layer, units=data)


class DiracDeltaLeavesToDiracDeltaLayerConverter(
    LeavesToInputLayerConverter[DiracDeltaDistribution, DiracDeltaLayer]
): ...


class UniformLeavesToUniformLayerConverter(
    LeavesToInputLayerConverter[UniformDistribution, UniformLayer]
): ...


class LinearDensityLeavesToLinearDensityLayerConverter(
    LeavesToInputLayerConverter[LinearDensityDistribution, LinearDensityLayer]
):
    """
    Converts leaves of linear densities into a :class:`LinearDensityLayer`.
    """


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
        cls, *, data: list[Unit], conversion: RustworkxConversion
    ) -> ConvertedLayer:
        """
        :return: The input layer of the distributions of the leaves over the variables of the
            circuit, one node per leaf.
        """
        layer = cls.output_type().from_distributions(
            variables=conversion.variables,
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
        levels = list(reversed(list(data.layers)))
        scopes = UnitScopes()
        for unit in chain.from_iterable(levels):
            scopes.scope(unit=unit)
        conversion = RustworkxConversion(
            scopes=scopes, variables=SortedSet(scopes.scope(unit=data.root))
        )
        for units in levels:
            conversion.add_level(
                layers=[
                    RustworkxToTensorizedConverter.convert(
                        data=group, conversion=conversion
                    )
                    for group in cls.groups_of_level(units=units, scopes=scopes)
                ]
            )

        roots = [
            converted_layer
            for converted_layer in conversion.converted_layers
            if converted_layer.units[0] is data.root
        ]
        if len(roots) != 1:
            raise NotExactlyOneRootError(number_of_roots=len(roots))
        return ConvertedCircuit(
            circuit=LayeredProbabilisticCircuit(
                variables=conversion.variables, root=roots[0].layer
            ),
            converted_layers=conversion.converted_layers,
        )

    @staticmethod
    def groups_of_level(*, units: list[Unit], scopes: UnitScopes) -> list[list[Unit]]:
        """
        :param units: The units of one level of a rustworkx circuit.
        :param scopes: The variables of the units.
        :return: The units grouped by exact type and scope, one group per layer.
        """
        groups: dict[tuple[type, tuple], list[Unit]] = {}
        for unit in units:
            key = (
                UnitsToLayerConverter.type_of_unit(unit=unit),
                scopes.scope(unit=unit),
            )
            groups.setdefault(key, []).append(unit)
        return list(groups.values())
