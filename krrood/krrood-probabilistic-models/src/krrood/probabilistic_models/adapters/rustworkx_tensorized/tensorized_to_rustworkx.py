"""
Conversion of a layered circuit into a rustworkx circuit, one unit per node of every
layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from sortedcontainers import SortedSet
from typing_extensions import Any, List

from krrood.probabilistic_models.adapters.rustworkx_tensorized.converter import (
    TensorizedToRustworkxConverter,
)
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    ProbabilisticCircuit,
    ProductUnit,
    SumUnit,
    Unit,
    leaf,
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
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.base import (
    UnivariateInputLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.multivariate_gaussian.base import (
    AbstractMultivariateGaussianLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.layered_probabilistic_circuit import (
    LayeredProbabilisticCircuit,
)


@dataclass(kw_only=True)
class RustworkxCircuitBuilder:
    """
    The state of converting the layers of one layered circuit into one rustworkx
    circuit, which converts every layer once.
    """

    variables: SortedSet
    """
    The variables of the circuit, in the order the layers index them.
    """

    circuit: ProbabilisticCircuit = field(default_factory=ProbabilisticCircuit)
    """
    The circuit the units are created in.
    """

    units_by_layer: dict[int, list[Unit]] = field(default_factory=dict)
    """
    The units created for every layer converted so far, keyed by the id of the layer.
    """

    def units_of(self, *, layer: Layer) -> list[Unit]:
        """
        :param layer: A layer of the circuit.
        :return: One unit per node of the layer, in the order of its nodes.
        """
        if id(layer) not in self.units_by_layer:
            self.units_by_layer[id(layer)] = TensorizedToRustworkxConverter.convert(
                data=layer, builder=self
            )
        return self.units_by_layer[id(layer)]


class SumLayerToSumUnitsConverter(
    TensorizedToRustworkxConverter[SumLayer, List[SumUnit]]
):
    """
    Converts a sum layer into sum units.
    """

    @classmethod
    def convert(
        cls, *, data: SumLayer, builder: RustworkxCircuitBuilder
    ) -> list[SumUnit]:
        """
        :param data: The sum layer.
        :param builder: Builds the circuit the units belong to.
        :return: One sum unit per node of the layer.
        """
        units = [
            SumUnit(probabilistic_circuit=builder.circuit)
            for _ in range(data.number_of_nodes)
        ]
        child_units = [
            builder.units_of(layer=child_layer) for child_layer in data.child_layers
        ]
        for edge, log_weight in zip(data.iterate_edges(), data.edge_log_weights):
            units[edge.node].add_subcircuit(
                subcircuit=child_units[edge.child_layer_index][edge.child_node],
                log_weight=float(log_weight),
            )
        for unit in units:
            unit.normalize()
        return units


class ProductLayerToProductUnitsConverter(
    TensorizedToRustworkxConverter[ProductLayer, List[ProductUnit]]
):
    """
    Converts a product layer into product units.
    """

    @classmethod
    def convert(
        cls, *, data: ProductLayer, builder: RustworkxCircuitBuilder
    ) -> list[ProductUnit]:
        """
        :param data: The product layer.
        :param builder: Builds the circuit the units belong to.
        :return: One product unit per node of the layer.
        """
        units = [
            ProductUnit(probabilistic_circuit=builder.circuit)
            for _ in range(data.number_of_nodes)
        ]
        child_units = [
            builder.units_of(layer=child_layer) for child_layer in data.child_layers
        ]
        for edge in data.iterate_edges():
            units[edge.node].add_subcircuit(
                subcircuit=child_units[edge.child_layer_index][edge.child_node]
            )
        return units


class UnivariateInputLayerToLeavesConverter(
    TensorizedToRustworkxConverter[UnivariateInputLayer, List[Unit]]
):
    """
    Convert any univariate input layer into one leaf per node, through the distributions
    of its nodes.
    """

    @classmethod
    def can_convert(cls, *, data: Any) -> bool:
        """
        See :meth:`Converter.can_convert`.

        :param data: Anything.
        :return: Whether the data is a layer of distributions over one variable.
        """
        return isinstance(data, UnivariateInputLayer)

    @classmethod
    def convert(
        cls, *, data: UnivariateInputLayer, builder: RustworkxCircuitBuilder
    ) -> list[Unit]:
        """
        Convert a layer into one leaf per node, see :meth:`Converter.convert`.
        """
        return [
            leaf(distribution, builder.circuit)
            for distribution in data.node_distributions(variables=builder.variables)
        ]


class MultivariateGaussianLayerToLeavesConverter(
    TensorizedToRustworkxConverter[AbstractMultivariateGaussianLayer, List[Unit]]
):
    """
    Convert either multivariate Gaussian layer into one leaf per node, through the
    distributions of its nodes.
    """

    @classmethod
    def can_convert(cls, *, data: Any) -> bool:
        """
        See :meth:`Converter.can_convert`.

        :param data: Anything.
        :return: Whether the data is a layer of multivariate Gaussians.
        """
        return isinstance(data, AbstractMultivariateGaussianLayer)

    @classmethod
    def convert(
        cls,
        *,
        data: AbstractMultivariateGaussianLayer,
        builder: RustworkxCircuitBuilder,
    ) -> list[Unit]:
        """
        Convert a layer into one leaf per node, see :meth:`Converter.convert`.
        """
        return [
            leaf(distribution, builder.circuit)
            for distribution in data.node_distributions(variables=builder.variables)
        ]


class LayeredCircuitToRustworkxCircuitConverter(
    TensorizedToRustworkxConverter[LayeredProbabilisticCircuit, ProbabilisticCircuit]
):
    """
    Converts a layered circuit into a circuit of units.
    """

    @classmethod
    def convert(cls, *, data: LayeredProbabilisticCircuit) -> ProbabilisticCircuit:
        """
        :param data: The layered circuit.
        :return: The circuit of the same distribution.
        """
        builder = RustworkxCircuitBuilder(variables=data.variables)
        builder.units_of(layer=data.root)
        return builder.circuit
