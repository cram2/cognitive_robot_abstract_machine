"""
Input layers over continuous variables whose distributions have a density, possibly on a
constrained support.
"""

from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from krrood.random_events.interval import Bound, Interval, SimpleInterval
from krrood.random_events.variable import Variable
from typing_extensions import Self

from krrood.probabilistic_models.exceptions import ShapeMismatchError
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    BackendArray,
    NodeIntervalBounds,
    NodeIntervals,
    NodeMask,
    NodeValues,
    SampleColumn,
    SampleNodeMask,
    VariableValues,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.base import (
    Layer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.sum_layer import (
    SumLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.base import (
    AbstractContinuousLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.dirac_delta_layer import (
    DiracDeltaLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.structural_query import (
    LayerWithLogProbabilities,
)


@dataclass(eq=False, repr=False, kw_only=True)
class ContinuousLayerWithDensity(AbstractContinuousLayer, ABC):
    """
    Abstract base class for the input layers of continuous distributions that have a
    density.

    A node of such a layer truncated to a composite interval becomes a mixture of its
    truncations to the simple intervals, and a node conditioned on a value or truncated
    to a singleton becomes a Dirac delta.
    """

    @abstractmethod
    def log_truncated_of_non_singleton_interval(
        self, *, interval: SimpleInterval
    ) -> LayerWithLogProbabilities:
        """
        Truncate every node of this layer to a simple interval that is not a singleton.

        :param interval: The simple interval.
        :return: The truncated layer and the log-probabilities of its nodes.
        """
        raise NotImplementedError

    def type_of_layer_truncated_to_interval(
        self, *, interval: SimpleInterval
    ) -> type[Layer]:
        """
        :param interval: A simple interval that is not a singleton.
        :return: The type of the layer :meth:`log_truncated_of_non_singleton_interval`
            returns for that interval.
        """
        return self.__class__

    def type_of_truncated_layer(
        self, *, assignment: Interval, singleton_allowed: bool
    ) -> type[Layer]:
        if len(assignment.simple_sets) > 1:
            return SumLayer
        if not assignment.simple_sets:
            return self.__class__
        [interval] = assignment.simple_sets
        if singleton_allowed and interval.is_singleton():
            return DiracDeltaLayer
        return self.type_of_layer_truncated_to_interval(interval=interval)

    def log_truncated_of_assignment(
        self, *, assignment: Interval, variable: Variable, singleton_allowed: bool
    ) -> LayerWithLogProbabilities:
        pieces = [
            self.log_truncated_of_simple_interval(
                interval=interval, singleton_allowed=singleton_allowed
            )
            for interval in assignment.simple_sets
        ]
        return SumLayer.union_of_pieces(layer=self, pieces=pieces)

    def log_probabilities_of_interval(self, *, interval: SimpleInterval) -> NodeValues:
        """
        :param interval: An interval, which is not a singleton.
        :return: The log-probability of the interval under every node.
        """
        cumulative = self.cumulative_distribution_of_nodes_from_column(
            values=np.array([float(interval.lower), float(interval.upper)])
        )
        probability = cumulative[1] - cumulative[0]
        alive = probability > 0
        return np.where(alive, np.log(np.where(alive, probability, 1.0)), -np.inf)

    def log_truncated_of_simple_interval(
        self, *, interval: SimpleInterval, singleton_allowed: bool
    ) -> LayerWithLogProbabilities:
        """
        Truncate every node of this layer to a simple interval.

        :param interval: The simple interval.
        :param singleton_allowed: Whether a singleton interval truncates to a Dirac
            delta rather than to an impossible node.
        :return: The truncated layer and the log-probabilities of its nodes.
        """
        if not (singleton_allowed and interval.is_singleton()):
            return self.log_truncated_of_non_singleton_interval(interval=interval)
        log_likelihood = self.log_likelihood_of_nodes_from_column(
            values=np.array([interval.lower])
        )[0]
        dirac_delta_layer = DiracDeltaLayer(
            node_variables=self.node_variables.copy(),
            location=np.full(self.number_of_nodes, float(interval.lower)),
            density_cap=np.ones(self.number_of_nodes),
        )
        return LayerWithLogProbabilities(
            layer=dirac_delta_layer, log_probabilities=log_likelihood
        )

    def log_conditional_of_value(self, *, value: float) -> LayerWithLogProbabilities:
        log_likelihood = self.log_likelihood_of_nodes_from_column(
            values=np.array([value])
        )[0]
        dirac_delta_layer = DiracDeltaLayer(
            node_variables=self.node_variables.copy(),
            location=np.full(self.number_of_nodes, float(value)),
            density_cap=np.exp(log_likelihood),
        )
        return LayerWithLogProbabilities(
            layer=dirac_delta_layer, log_probabilities=log_likelihood
        )


@dataclass(eq=False, repr=False, kw_only=True)
class ContinuousLayerWithConstrainedSupport(ContinuousLayerWithDensity, ABC):
    """
    Abstract base class for continuous input layers whose nodes have a constrained
    support.
    """

    interval: NodeIntervals
    """
    The lower and upper bound of the support of every node, shape (#nodes, 2).
    """

    bounds: NodeIntervalBounds
    """
    Whether the lower and upper bound of every node are open or closed, as
    :class:`krrood.random_events.interval.Bound` values of shape (#nodes, 2).
    """

    @property
    def parameters(self) -> list[BackendArray]:
        return [self.interval]

    def copy_with_parameters(self, *, parameters: list[BackendArray]) -> Self:
        (interval,) = parameters
        return dataclasses.replace(self, interval=interval)

    @property
    def lower(self) -> NodeValues:
        """
        :return: The lower bounds of the supports of the nodes.
        """
        return self.interval[:, 0]

    @property
    def upper(self) -> NodeValues:
        """
        :return: The upper bounds of the supports of the nodes.
        """
        return self.interval[:, 1]

    @property
    def left_closed(self) -> NodeMask:
        """
        :return: Whether the lower bound of every node is included.
        """
        return self.bounds[:, 0] == int(Bound.CLOSED)

    @property
    def right_closed(self) -> NodeMask:
        """
        :return: Whether the upper bound of every node is included.
        """
        return self.bounds[:, 1] == int(Bound.CLOSED)

    @property
    def number_of_nodes(self) -> int:
        return len(self.interval)

    def simple_interval_of(self, *, index: int) -> SimpleInterval:
        """
        :param index: The index of a node.
        :return: The support of that node as simple interval.
        """
        return SimpleInterval.from_data(
            lower=float(self.interval[index, 0]),
            upper=float(self.interval[index, 1]),
            left=Bound(int(self.bounds[index, 0])),
            right=Bound(int(self.bounds[index, 1])),
        )

    def validate_own(self):
        """
        :raises ShapeMismatchError: If there are not bounds for every interval, in
            addition to what :meth:`Layer.validate_own` raises.
        """
        super().validate_own()
        if self.interval.shape != self.bounds.shape:
            raise ShapeMismatchError(
                received_shape=self.interval.shape, expected_shape=self.bounds.shape
            )

    def included_condition(self, *, values: SampleColumn) -> SampleNodeMask:
        """
        Check whether values lie inside the support of every node.

        :param values: The values with shape (#events,).
        :return: A boolean array of shape (#events, #nodes).
        """
        column = self.float_column(values=values)

        # these arrays hold one entry per event per node, so the homogeneous cases get
        # their own path rather than evaluating both comparisons and selecting between
        # them; the bounds are structure, so this branches on the host only
        left_closed = self.left_closed
        if left_closed.all():
            left = self.lower <= column
        elif not left_closed.any():
            left = self.lower < column
        else:
            left = self.namespace.where(
                self.namespace.asarray(left_closed, device=self.device),
                self.lower <= column,
                self.lower < column,
            )

        right_closed = self.right_closed
        if right_closed.all():
            right = column <= self.upper
        elif not right_closed.any():
            right = column < self.upper
        else:
            right = self.namespace.where(
                self.namespace.asarray(right_closed, device=self.device),
                column <= self.upper,
                column < self.upper,
            )

        return left & right

    def replace_supports(
        self, *, interval: NodeIntervals, bounds: NodeIntervalBounds
    ) -> Self:
        """
        :param interval: The new lower and upper bound of every node.
        :param bounds: The new kind of every bound.
        :return: A layer whose nodes have these supports and the other parameters of
            the nodes of this layer.
        """
        return dataclasses.replace(self, interval=interval, bounds=bounds)

    def log_truncated_of_non_singleton_interval(
        self, *, interval: SimpleInterval
    ) -> LayerWithLogProbabilities:
        """
        Truncate every node to a simple interval.

        A node keeps its shape on the intersection of its support and the interval.

        :param interval: The simple interval, which is not a singleton.
        :return: The layer over the intersections and the log-probability of the
            interval under every node.
        """
        lower, upper = float(interval.lower), float(interval.upper)
        left_bound, right_bound = int(interval.left), int(interval.right)

        log_probabilities = self.log_probabilities_of_interval(interval=interval)
        alive = log_probabilities > -np.inf

        # the bounds of the intersection: the tighter side wins, and where the two
        # bounds coincide the interval is open if either of them is open. Bound.OPEN is
        # the larger value, so that is a maximum.
        own_left, own_right = self.bounds[:, 0], self.bounds[:, 1]
        new_left = np.where(
            self.lower > lower,
            own_left,
            np.where(self.lower < lower, left_bound, np.maximum(own_left, left_bound)),
        )
        new_right = np.where(
            self.upper < upper,
            own_right,
            np.where(
                self.upper > upper, right_bound, np.maximum(own_right, right_bound)
            ),
        )

        # impossible nodes keep their parameters and are dropped by the prune pass
        interval_of_nodes = np.where(
            alive[:, None],
            np.stack([np.maximum(self.lower, lower), np.minimum(self.upper, upper)], 1),
            self.interval,
        )
        bounds_of_nodes = np.where(
            alive[:, None], np.stack([new_left, new_right], axis=1), self.bounds
        )
        return LayerWithLogProbabilities(
            layer=self.replace_supports(
                interval=interval_of_nodes, bounds=bounds_of_nodes
            ),
            log_probabilities=log_probabilities,
        )

    def select_nodes(self, *, mask: NodeMask) -> Self:
        """
        Keep the supports of the selected nodes, see
        :meth:`UnivariateInputLayer.select_nodes`.
        """
        return self.__class__(
            node_variables=self.node_variables[mask],
            interval=self.interval[mask],
            bounds=self.bounds[mask],
        )

    @classmethod
    def concatenate(cls, *, layers: list[Self]) -> Self:
        return cls(
            node_variables=np.concatenate([layer.node_variables for layer in layers]),
            interval=np.concatenate([layer.interval for layer in layers]),
            bounds=np.concatenate([layer.bounds for layer in layers]),
        )

    def has_equal_parameters(self, *, other: Self) -> bool:
        return np.array_equal(self.interval, other.interval) and np.array_equal(
            self.bounds, other.bounds
        )

    def apply_translation_own(self, *, translation: VariableValues) -> None:
        """
        Translate the supports of the nodes, see :meth:`Layer.apply_translation_own`.
        """
        self.interval = (
            self.interval + self.node_variable_values(values=translation)[:, None]
        )

    def apply_scaling_own(self, *, scaling: VariableValues) -> None:
        """
        Scale the supports of the nodes, see :meth:`Layer.apply_scaling_own`.
        """
        self.interval = (
            self.interval * self.node_variable_values(values=scaling)[:, None]
        )
