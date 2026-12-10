"""
Input layers whose nodes each put all probability on one value of a continuous variable.
"""

from __future__ import annotations

import dataclasses
import copy
from dataclasses import dataclass

import numpy as np
from krrood.random_events.interval import Bound, Interval
from krrood.random_events.product_algebra import SimpleEvent
from krrood.random_events.variable import Variable
from sortedcontainers import SortedSet
from typing_extensions import Any, Self

from krrood.probabilistic_models.distributions.distributions import (
    DiracDeltaDistribution,
)
from krrood.probabilistic_models.exceptions import ShapeMismatchError
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    BackendArray,
    NodeIndices,
    NodeMask,
    NodeValues,
    SampleColumn,
    SampleNodeValues,
    VariableValues,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.base import (
    Layer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.base import (
    AbstractContinuousLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.query_cache import (
    QueryCache,
    memoized,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.structural_query import (
    LayerWithLogProbabilities,
)


@dataclass(eq=False, repr=False, kw_only=True)
class DiracDeltaLayer(AbstractContinuousLayer):
    """
    A layer of Dirac delta distributions over one continuous variable.
    """

    location: NodeValues
    """
    The location of every node.
    """

    density_cap: NodeValues
    """
    The value that replaces the infinite density of every node.
    """

    tolerance: float = 1e-6
    """
    The tolerance with which a value is considered equal to the location.
    """

    @property
    def number_of_nodes(self) -> int:
        return len(self.location)

    @property
    def number_of_own_parameters(self) -> int:
        return 2 * self.number_of_nodes

    @property
    def parameters(self) -> list[BackendArray]:
        return [self.location, self.density_cap]

    def copy_with_parameters(self, *, parameters: list[BackendArray]) -> Self:
        location, density_cap = parameters
        return dataclasses.replace(self, location=location, density_cap=density_cap)

    def validate_own(self):
        """
        :raises ShapeMismatchError: If there is not one density cap per location, in
            addition to what :meth:`Layer.validate_own` raises.
        """
        super().validate_own()
        if self.location.shape != self.density_cap.shape:
            raise ShapeMismatchError(
                received_shape=self.location.shape,
                expected_shape=self.density_cap.shape,
            )

    def node_distribution(
        self, *, index: int, variable: Variable
    ) -> DiracDeltaDistribution:
        return DiracDeltaDistribution(
            variable=variable,
            location=float(self.location[index]),
            density_cap=float(self.density_cap[index]),
            tolerance=self.tolerance,
        )

    @classmethod
    def from_distributions(
        cls, *, variable_index: int, distributions: list[DiracDeltaDistribution]
    ) -> Self:
        return cls(
            node_variables=np.full(len(distributions), variable_index, dtype=np.int64),
            location=np.array(
                [distribution.location for distribution in distributions]
            ),
            density_cap=np.array(
                [distribution.density_cap for distribution in distributions]
            ),
            tolerance=distributions[0].tolerance,
        )

    def select_nodes(self, *, mask: NodeMask) -> Self:
        return self.__class__(
            node_variables=self.node_variables[mask],
            location=self.location[mask],
            density_cap=self.density_cap[mask],
            tolerance=self.tolerance,
        )

    @classmethod
    def concatenate(cls, *, layers: list[Self]) -> Self:
        return cls(
            node_variables=np.concatenate([layer.node_variables for layer in layers]),
            location=np.concatenate([layer.location for layer in layers]),
            density_cap=np.concatenate([layer.density_cap for layer in layers]),
            tolerance=layers[0].tolerance,
        )

    def has_equal_parameters(self, *, other: Self) -> bool:
        return np.array_equal(self.location, other.location) and np.array_equal(
            self.density_cap, other.density_cap
        )

    def log_likelihood_of_nodes_from_column(
        self, *, values: SampleColumn
    ) -> SampleNodeValues:
        hit = (
            self.namespace.abs(self.float_column(values=values) - self.location)
            < self.tolerance
        )
        with np.errstate(divide="ignore"):
            return self.namespace.where(
                hit, self.namespace.log(self.density_cap), -np.inf
            )

    def cumulative_distribution_of_nodes_from_column(
        self, *, values: SampleColumn
    ) -> SampleNodeValues:
        reached = self.float_column(values=values) >= self.location - self.tolerance
        return self.namespace.astype(reached, self.floating_point_type)

    def moment_of_nodes_own(
        self, *, order: int, center: float, variable: Variable
    ) -> NodeValues:
        """
        Like :meth:`~krrood.probabilistic_models.probabilistic_circuit.tensorized.input_
        layer.ba se.UnivariateInputLayer.moment_of_nodes_own`, in closed form: all the
        mass of a node lies at its location.
        """
        if order == 0:
            return self.namespace.ones_like(self.location)
        if order == 1:
            return self.location - center
        return self.namespace.zeros_like(self.location)

    def sample_of_nodes(
        self, *, nodes: NodeIndices, variables: SortedSet
    ) -> SampleColumn:
        """
        Like :meth:`UnivariateInputLayer.sample_of_nodes`, every sample being the
        location of its node.
        """
        return self.location[nodes].astype(float)

    def type_of_truncated_layer(
        self, *, assignment: Interval, singleton_allowed: bool
    ) -> type[Layer]:
        return self.__class__

    def contains(self, *, assignment: Interval) -> NodeMask:
        """
        :param assignment: The assignment of the variable of this layer.
        :return: Whether the assignment reaches the mass of every node, up to
            :attr:`tolerance`.
        """
        lower_of_window = self.location - self.tolerance
        upper_of_window = self.location + self.tolerance
        inside = self.namespace.zeros(
            self.number_of_nodes, dtype=self.namespace.bool, device=self.device
        )
        for simple_interval in assignment.simple_sets:
            left = (
                simple_interval.lower <= upper_of_window
                if simple_interval.left == Bound.CLOSED
                else simple_interval.lower < upper_of_window
            )
            right = (
                lower_of_window <= simple_interval.upper
                if simple_interval.right == Bound.CLOSED
                else lower_of_window < simple_interval.upper
            )
            inside = inside | (left & right)
        return inside

    def log_truncated_of_assignment(
        self, *, assignment: Interval, variable: Variable, singleton_allowed: bool
    ) -> LayerWithLogProbabilities:
        """
        Truncating a Dirac delta either keeps it unchanged or makes it impossible, so
        the whole layer is truncated by testing which locations the assignment contains.

        See :meth:`~krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.base.UnivariateInputLayer.log_truncated_of_assignment`
        for the parameters and the result.
        """
        return LayerWithLogProbabilities(
            layer=copy.deepcopy(self),
            log_probabilities=np.where(
                self.contains(assignment=assignment), 0.0, -np.inf
            ),
        )

    @memoized
    def probability_of_simple_event_of_nodes(
        self,
        *,
        event: SimpleEvent,
        variables: SortedSet,
        cache: QueryCache | None = None,
    ) -> NodeValues:
        """
        Like :meth:`~krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.base.AbstractContinuousLayer.probability_of_simple_event_of_nodes`, but a
        node has probability one if the event reaches its location up to
        :attr:`tolerance` and zero otherwise.
        """
        if not self.is_over_one_variable:
            return super().probability_of_simple_event_of_nodes(
                event=event, variables=variables
            )
        return self.namespace.astype(
            self.contains(assignment=event[variables[self.variable]]),
            self.floating_point_type,
        )

    def log_conditional_of_value(self, *, value: float) -> LayerWithLogProbabilities:
        log_likelihood = self.log_likelihood_of_nodes_from_column(
            values=np.array([value])
        )[0]
        conditioned = self.__class__(
            node_variables=self.node_variables.copy(),
            location=np.full(self.number_of_nodes, float(value)),
            density_cap=self.density_cap.copy(),
            tolerance=self.tolerance,
        )
        return LayerWithLogProbabilities(
            layer=conditioned, log_probabilities=log_likelihood
        )

    def apply_translation_own(self, *, translation: VariableValues) -> None:
        """
        Translate the locations of the nodes, see :meth:`Layer.apply_translation_own`.
        """
        self.location = self.location + self.node_variable_values(values=translation)

    def apply_scaling_own(self, *, scaling: VariableValues) -> None:
        """
        Scale the locations of the nodes, see :meth:`Layer.apply_scaling_own`.
        """
        self.location = self.location * self.node_variable_values(values=scaling)
