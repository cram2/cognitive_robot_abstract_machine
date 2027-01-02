"""
Products of conditioned copies of a circuit, stacked into one product layer.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
from krrood.random_events.variable import HasVariables, Variable
from sortedcontainers import SortedSet

from krrood.probabilistic_models.distributions.helper import make_dirac
from krrood.probabilistic_models.probabilistic_circuit.groundable_circuit import (
    ConditionedCopies,
    ProductsOfCopies,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    NodeIndices,
    VariableIndices,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.base import (
    Layer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.inner_layer_edge import (
    InnerLayerEdges,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.product_layer import (
    ProductLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.query_cache import (
    QueryCache,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.stacked_copies import (
    AlignedCopiesStacker,
    StackedLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.structural_query import (
    StructuralQuery,
)


@dataclass(kw_only=True)
class ProductFactor:
    """
    One child layer of a product layer, with the node every product multiplies.
    """

    layer: Layer
    """
    The child layer.
    """

    products: NodeIndices
    """
    The products that multiply a node of the child layer.
    """

    nodes: NodeIndices
    """
    The node of the child layer every one of ``products`` multiplies.
    """


@dataclass(kw_only=True)
class LayeredProducts(HasVariables):
    """
    Products of copies as one product layer, with node ``i`` the ``i``-th product.

    The conditioned copies of one circuit only differ in their weights, so they are
    stacked into one layer graph instead of being built one copy at a time.
    """

    products: ProductsOfCopies
    """
    The products.
    """

    @property
    def variables(self) -> SortedSet[Variable]:
        """
        :return: The variables of the products.
        """
        result = SortedSet(self.products.point_masses)
        for component in self.products.components:
            result.update(component.variables)
        for copies in self.products.conditioned_copies:
            result.update(copies.renaming[variable] for variable in copies.variables)
        return result

    def stacked_copies(self, *, copies: ConditionedCopies) -> StackedLayer:
        """
        :param copies: Conditioned copies of a circuit.
        :return: The copies stacked, with node ``i`` of the root belonging to the
            ``i``-th product, over the variables of the circuit.
        """
        circuit = copies.circuit
        kept = np.array(
            [variable in copies.variables for variable in circuit.variables]
        )
        layers = []
        for point in self.products.points:
            conditioned = circuit.root.log_conditional_of_point(
                point=circuit.encoded_point(point=point),
                query=StructuralQuery(variables=circuit.variables),
                cache=QueryCache(),
            )
            # a point the circuit deems impossible leaves the copy unconditioned
            impossible = conditioned.log_probabilities[0] == -np.inf
            source = circuit.root if impossible else conditioned.layer
            layers.append(source.marginal(kept=kept))
        stacked = AlignedCopiesStacker().stack(copies=layers)
        stacked.layer.normalize()
        return stacked

    @property
    def product_indices(self) -> NodeIndices:
        """
        :return: The index of every product.
        """
        return np.arange(len(self.products.points))

    def product_layer(self, *, variables: SortedSet[Variable]) -> ProductLayer:
        """
        :param variables: The variables of the circuit the layer is attached to.
        :return: The product layer.
        """
        factors = (
            self.conditioned_copy_factors(variables=variables)
            + self.point_mass_factors(variables=variables)
            + self.component_factors(variables=variables)
        )
        edges = InnerLayerEdges(
            nodes=np.concatenate([factor.products for factor in factors]),
            child_layer_indices=np.concatenate(
                [
                    np.full(len(factor.products), factor_index, dtype=np.int64)
                    for factor_index, factor in enumerate(factors)
                ]
            ),
            child_nodes=np.concatenate([factor.nodes for factor in factors]),
        )
        return ProductLayer.from_edges(
            child_layers=[factor.layer for factor in factors],
            edges=edges,
            number_of_nodes=len(self.products.points),
        )

    def conditioned_copy_factors(
        self, *, variables: SortedSet[Variable]
    ) -> list[ProductFactor]:
        """
        :param variables: The variables of the circuit the layer is attached to.
        :return: A factor per conditioned copies, whose ``i``-th node is the root of
            the ``i``-th copy. Copies of the same circuit over the same variables are
            stacked once.
        """
        products = self.product_indices
        stacked_of_copies: dict[tuple[int, tuple[Variable, ...]], StackedLayer] = {}
        result = []
        for copies in self.products.conditioned_copies:
            key = (id(copies.circuit), tuple(copies.variables))
            if key not in stacked_of_copies:
                stacked_of_copies[key] = self.stacked_copies(copies=copies)
            stacked = stacked_of_copies[key]
            layer = copy.deepcopy(stacked.layer)
            layer.remap_variables(
                remap=self.variable_remapping(copies=copies, variables=variables)
            )
            roots = stacked.nodes_of_copy(
                copy=products, nodes=np.zeros(len(products), dtype=np.int64)
            )
            result.append(ProductFactor(layer=layer, products=products, nodes=roots))
        return result

    @staticmethod
    def variable_remapping(
        *, copies: ConditionedCopies, variables: SortedSet[Variable]
    ) -> VariableIndices:
        """
        :param copies: Conditioned copies of a circuit.
        :param variables: The variables of the circuit the layer is attached to.
        :return: The index in ``variables`` of the new name of every variable of the
            copied circuit, ``-1`` for the variables the copies do not keep.
        """
        return np.array(
            [
                (
                    variables.index(copies.renaming[variable])
                    if variable in copies.variables
                    else -1
                )
                for variable in copies.circuit.variables
            ],
            dtype=np.int64,
        )

    def point_mass_factors(
        self, *, variables: SortedSet[Variable]
    ) -> list[ProductFactor]:
        """
        :param variables: The variables of the circuit the layer is attached to.
        :return: A factor per point mass variable, whose ``i``-th node is the point mass
            of the ``i``-th product.
        """
        # inline, since layered_probabilistic_circuit imports this module
        from krrood.probabilistic_models.probabilistic_circuit.tensorized.layered_probabilistic_circuit import (
            LayeredProbabilisticCircuit,
        )

        products = self.product_indices
        return [
            ProductFactor(
                layer=LayeredProbabilisticCircuit.point_masses_layer(
                    variable_index=variables.index(variable),
                    distributions=[make_dirac(variable, value) for value in values],
                ),
                products=products,
                nodes=products,
            )
            for variable, values in self.products.point_masses.items()
        ]

    def component_factors(
        self, *, variables: SortedSet[Variable]
    ) -> list[ProductFactor]:
        """
        :param variables: The variables of the circuit the layer is attached to.
        :return: A factor per component, multiplied only by its own product.
        """
        result = []
        for index, component in enumerate(self.products.components):
            component = copy.deepcopy(component)
            component.restore_variables(variables=variables)
            result.append(
                ProductFactor(
                    layer=component.root,
                    products=np.array([index]),
                    nodes=np.zeros(1, dtype=np.int64),
                )
            )
        return result
