"""
Input layers whose nodes each have a density that is a straight line on an interval of a
continuous variable.
"""

from __future__ import annotations

# %% imports
import dataclasses
from dataclasses import dataclass

import numpy as np
from krrood.random_events.variable import Variable
from sortedcontainers import SortedSet
from typing_extensions import Self

from krrood.probabilistic_models.distributions.linear_density import (
    LinearDensityDistribution,
    LineOnInterval,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    BackendArray,
    NodeIndices,
    NodeMask,
    NodeValues,
    SampleColumn,
    SampleNodeValues,
    VariableValues,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.continuous_layer_with_density import (
    ContinuousLayerWithConstrainedSupport,
)

# %% linear density layer


@dataclass(eq=False, repr=False, kw_only=True)
class LinearDensityLayer(ContinuousLayerWithConstrainedSupport):
    """
    A layer of :class:`LinearDensityDistribution` nodes over one continuous variable:

    the density of a node is proportional to its line on its interval.
    """

    anchor: NodeValues
    """
    The value of the variable the line of every node is given at, near its interval.
    """

    height: NodeValues
    """
    The value of the unnormalized density of every node at its anchor.
    """

    slope: NodeValues
    """
    The change of the unnormalized density of every node per unit of the variable.
    """

    @property
    def parameters(self) -> list[BackendArray]:
        """
        :return: The supports, the anchors, the heights and the slopes of the nodes.
        """
        return [self.interval, self.anchor, self.height, self.slope]

    def copy_with_parameters(self, *, parameters: list[BackendArray]) -> Self:
        """
        Replace the supports, the anchors, the heights and the slopes, see
        :meth:`Layer.copy_with_parameters`.
        """
        interval, anchor, height, slope = parameters
        return dataclasses.replace(
            self, interval=interval, anchor=anchor, height=height, slope=slope
        )

    @property
    def number_of_own_parameters(self) -> int:
        # the bounds and the ratio of the slope to the height; the anchor only moves
        # the line along itself and its scale is normalized away
        return 3 * self.number_of_nodes

    def has_equal_parameters(self, *, other: Self) -> bool:
        """
        Like :meth:`ContinuousLayerWithConstrainedSupport.has_equal_parameters`,
        comparing the lines of the nodes too.
        """
        return (
            super().has_equal_parameters(other=other)
            and np.array_equal(self.anchor, other.anchor)
            and np.array_equal(self.height, other.height)
            and np.array_equal(self.slope, other.slope)
        )

    @property
    def normalizing_constant(self) -> NodeValues:
        """
        :return: The integral of the line of every node over its interval.
        """
        return self.mass_from_lower(values=self.upper)

    def mass_from_lower(self, *, values: NodeValues) -> NodeValues:
        """
        :param values: Values of the variable within the intervals, one per node or
            one row per sample with a column per node.
        :return: The integral of the line of every node from its lower bound to the
            values.
        """
        return (
            self.height * (values - self.lower)
            + self.slope
            * ((values - self.anchor) ** 2 - (self.lower - self.anchor) ** 2)
            / 2
        )

    def log_likelihood_of_nodes_from_column(
        self, *, values: SampleColumn
    ) -> SampleNodeValues:
        column = self.float_column(values=values)
        density = (
            self.height + self.slope * (column - self.anchor)
        ) / self.normalizing_constant
        # outside the support the line may be negative, so it is cut off before the log
        with np.errstate(divide="ignore"):
            return self.namespace.where(
                self.included_condition(values=values),
                self.namespace.log(self.namespace.maximum(density, 0.0)),
                -np.inf,
            )

    def cumulative_distribution_of_nodes_from_column(
        self, *, values: SampleColumn
    ) -> SampleNodeValues:
        column = self.namespace.minimum(
            self.namespace.maximum(self.float_column(values=values), self.lower),
            self.upper,
        )
        result = self.mass_from_lower(values=column) / self.normalizing_constant
        return self.namespace.minimum(self.namespace.maximum(result, 0.0), 1.0)

    def moment_of_nodes_own(
        self, *, order: int, center: float, variable: Variable
    ) -> NodeValues:
        """
        Like :meth:`UnivariateInputLayer.moment_of_nodes_own`, in closed form from the
        antiderivative of the moment.
        """
        return (
            self.antiderivative_of_moment_at(
                bound=self.upper, order=order, center=center
            )
            - self.antiderivative_of_moment_at(
                bound=self.lower, order=order, center=center
            )
        ) / self.normalizing_constant

    def antiderivative_of_moment_at(
        self, *, bound: NodeValues, order: int, center: float
    ) -> NodeValues:
        """
        :param bound: One value per node.
        :param order: The order of the moment.
        :param center: The center of the moment.
        :return: The antiderivative of ``line * (value - center) ** order`` of every
            node at its bound.
        """
        shifted = bound - center
        # the line around the center c is (h + b (c - r)) + b (x - c)
        return (self.height + self.slope * (center - self.anchor)) * shifted ** (
            order + 1
        ) / (order + 1) + self.slope * shifted ** (order + 2) / (order + 2)

    def node_distribution(
        self, *, index: int, variable: Variable
    ) -> LinearDensityDistribution:
        return LinearDensityDistribution(
            variable=variable,
            interval=self.simple_interval_of(index=index),
            anchor=float(self.anchor[index]),
            height=float(self.height[index]),
            slope=float(self.slope[index]),
        )

    @classmethod
    def from_distributions(
        cls, *, variable_index: int, distributions: list[LinearDensityDistribution]
    ) -> Self:
        return cls(
            node_variables=np.full(len(distributions), variable_index, dtype=np.int64),
            interval=np.array(
                [
                    [distribution.interval.lower, distribution.interval.upper]
                    for distribution in distributions
                ],
                dtype=float,
            ),
            bounds=np.array(
                [
                    [int(distribution.interval.left), int(distribution.interval.right)]
                    for distribution in distributions
                ],
                dtype=np.int64,
            ),
            anchor=np.array(
                [distribution.anchor for distribution in distributions], dtype=float
            ),
            height=np.array(
                [distribution.height for distribution in distributions], dtype=float
            ),
            slope=np.array(
                [distribution.slope for distribution in distributions], dtype=float
            ),
        )

    def select_nodes(self, *, mask: NodeMask) -> Self:
        """
        Keep the supports and the lines of the selected nodes, see
        :meth:`UnivariateInputLayer.select_nodes`.
        """
        return self.__class__(
            node_variables=self.node_variables[mask],
            interval=self.interval[mask],
            bounds=self.bounds[mask],
            anchor=self.anchor[mask],
            height=self.height[mask],
            slope=self.slope[mask],
        )

    @classmethod
    def concatenate(cls, *, layers: list[Self]) -> Self:
        """
        Concatenate the supports and the lines of the layers, see
        :meth:`LeafLayer.concatenate`.
        """
        return cls(
            node_variables=np.concatenate([layer.node_variables for layer in layers]),
            interval=np.concatenate([layer.interval for layer in layers]),
            bounds=np.concatenate([layer.bounds for layer in layers]),
            anchor=np.concatenate([layer.anchor for layer in layers]),
            height=np.concatenate([layer.height for layer in layers]),
            slope=np.concatenate([layer.slope for layer in layers]),
        )

    def sample_of_nodes(
        self, *, nodes: NodeIndices, variables: SortedSet
    ) -> SampleColumn:
        """
        Like :meth:`UnivariateInputLayer.sample_of_nodes`, inverting the cumulative
        distribution functions of all nodes at once.
        """
        lower, slope = self.lower[nodes], self.slope[nodes]
        density_at_lower = self.height[nodes] + slope * (lower - self.anchor[nodes])
        mass = (
            np.random.uniform(0.0, 1.0, len(nodes)) * self.normalizing_constant[nodes]
        )
        root = np.sqrt(np.maximum(density_at_lower**2 + 2 * slope * mass, 0.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            return lower + np.where(mass > 0, 2 * mass / (density_at_lower + root), 0.0)

    def apply_translation_own(self, *, translation: VariableValues) -> None:
        """
        Translate the supports and the lines of the nodes, see
        :meth:`Layer.apply_translation_own`.
        """
        super().apply_translation_own(translation=translation)
        self.anchor = self.anchor + self.node_variable_values(values=translation)

    def apply_scaling_own(self, *, scaling: VariableValues) -> None:
        """
        Stretch the supports and the lines of the nodes, see
        :meth:`Layer.apply_scaling_own`.
        """
        super().apply_scaling_own(scaling=scaling)
        node_scaling = self.node_variable_values(values=scaling)
        self.anchor = self.anchor * node_scaling
        self.slope = self.slope / node_scaling
