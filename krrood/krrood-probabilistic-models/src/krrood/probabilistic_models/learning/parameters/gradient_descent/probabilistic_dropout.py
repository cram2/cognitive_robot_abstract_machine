"""
The probabilistic dropout of :cite:`peharz2020random`, section 3.2, which gradient
descent applies to the likelihood of every training step: inputs are marginalized and
children of sums are excluded at random, independently for every row.
"""

from __future__ import annotations

# %% imports
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from array_api_compat import array_namespace, device
from typing_extensions import Any

from krrood.probabilistic_models.learning.parameters.gradient_descent.exceptions import (
    KeepProbabilityError,
    MultivariateInputDropoutError,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    BackendArray,
    SampleArray,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.base import (
    Layer,
    LeafLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.sum_layer import (
    SumLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.base import (
    UnivariateInputLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.query_cache import (
    QueryCache,
    QueryCacheKey,
)
from krrood.probabilistic_models.seed_sequence import DependsOnSeedSequence

# %% random numbers


@dataclass(kw_only=True)
class RandomNumberStream(ABC):
    """
    Random numbers of one array library, each draw independent of the ones before.
    """

    @abstractmethod
    def draw_uniform(self, *, shape: tuple[int, ...]) -> BackendArray:
        """
        :param shape: The shape of the array.
        :return: Numbers drawn uniformly from the interval [0, 1).
        """
        raise NotImplementedError


# %% dropped nodes


@dataclass(kw_only=True)
class DroppedNodes:
    """
    The nodes dropout drops in every row of one step, by the position of their layer in
    ``all_layers`` of the root, so that they drop the same nodes of every copy of the
    circuit.
    """

    input_nodes_kept: dict[int, BackendArray] = field(default_factory=dict)
    """
    Whether every node of an input layer keeps its likelihood in every row, shape
    (#rows, #nodes); a node that does not is marginalized.
    """

    sum_children_kept: dict[int, BackendArray] = field(default_factory=dict)
    """
    Whether every node of a child layer of a sum layer stays in the mixtures of its
    parents in every row, shape (#rows, #nodes); a node that does not is excluded.
    """

    def new_query_cache(self, *, root: Layer) -> DropoutQueryCache:
        """
        :param root: The root of the circuit the nodes were drawn for, or of a copy of it.
        :return: A fresh cache of one pass over the circuit that drops these nodes.
        """
        keys = [
            QueryCacheKey.from_query(
                query=type(layer).log_likelihood_of_nodes, layer=layer
            )
            for layer in root.all_layers()
        ]
        return DropoutQueryCache(
            input_nodes_kept={
                keys[position]: kept for position, kept in self.input_nodes_kept.items()
            },
            sum_children_kept={
                keys[position]: kept
                for position, kept in self.sum_children_kept.items()
            },
        )


@dataclass(kw_only=True)
class DropoutQueryCache(QueryCache):
    """
    A pass over a circuit in which some nodes have a log-likelihood of zero, being
    marginalized, and some a log-likelihood of minus infinity, being excluded from the
    mixtures of their parents.
    """

    input_nodes_kept: dict[QueryCacheKey, BackendArray]
    """
    See :attr:`DroppedNodes.input_nodes_kept`, by the key of the log-likelihood query of
    the layer.
    """

    sum_children_kept: dict[QueryCacheKey, BackendArray]
    """
    See :attr:`DroppedNodes.sum_children_kept`, by the key of the log-likelihood query
    of the layer.
    """

    def stored_result(self, *, key: QueryCacheKey, result: Any) -> Any:
        """
        The result with the dropped nodes of its layer marginalized or excluded, see
        :meth:`QueryCache.stored_result`.
        """
        namespace = array_namespace(result)
        if key in self.input_nodes_kept:
            result = namespace.where(
                self.input_nodes_kept[key], result, namespace.zeros_like(result)
            )
        if key in self.sum_children_kept:
            result = namespace.where(
                self.sum_children_kept[key],
                result,
                namespace.full_like(result, -float("inf")),
            )
        return result

    def changes_result(self, *, key: QueryCacheKey) -> bool:
        """
        :meth:`QueryCache.changes_result` for the layers with dropped nodes.
        """
        return key in self.input_nodes_kept or key in self.sum_children_kept


# %% dropout


@dataclass(kw_only=True)
class ProbabilisticDropout(DependsOnSeedSequence):
    """
    Dropout at inputs and at sums :cite:`peharz2020random`: in every row, every input
    variable is marked as missing and every child node of a sum layer but the root is
    excluded, each with one minus its keep probability. Nothing is rescaled.

    .. warning:: A row whose sum node lost every child has a likelihood of zero and a
        gradient that is not a number.
    """

    input_keep_probability: float = 1.0
    """
    The probability that an input variable of a row is observed.
    """

    sum_keep_probability: float = 1.0
    """
    The probability that a child node of a sum layer stays in the mixtures of a row.
    """

    def __post_init__(self) -> None:
        """
        :raises KeepProbabilityError: If a keep probability is not in (0, 1].
        """
        for keep_probability in (
            self.input_keep_probability,
            self.sum_keep_probability,
        ):
            if not 0.0 < keep_probability <= 1.0:
                raise KeepProbabilityError(keep_probability=keep_probability)

    def dropped_nodes(
        self,
        *,
        root: Layer,
        events: SampleArray,
        random_numbers: RandomNumberStream,
        observed_columns: tuple[int, ...] = (),
    ) -> DroppedNodes:
        """
        :param root: The root of the circuit.
        :param events: The rows of the step, one column per variable of the circuit.
        :param random_numbers: The random numbers the masks are drawn from.
        :param observed_columns: The columns of the variables that are never dropped.
        :return: The nodes dropped in every row, drawn anew.
        :raises MultivariateInputDropoutError: If inputs are dropped and an input layer
            has nodes over several variables at once.
        """
        layers = root.all_layers()
        return DroppedNodes(
            input_nodes_kept=self.input_nodes_kept(
                layers=layers,
                events=events,
                random_numbers=random_numbers,
                observed_columns=observed_columns,
            ),
            sum_children_kept=self.sum_children_kept(
                layers=layers,
                number_of_rows=events.shape[0],
                random_numbers=random_numbers,
            ),
        )

    def input_nodes_kept(
        self,
        *,
        layers: list[Layer],
        events: SampleArray,
        random_numbers: RandomNumberStream,
        observed_columns: tuple[int, ...],
    ) -> dict[int, BackendArray]:
        """
        :param layers: The layers of the circuit, in the order of ``all_layers``.
        :param events: The rows of the step.
        :param random_numbers: The random numbers the variables are dropped by.
        :param observed_columns: The columns of the variables that are never dropped.
        :return: :attr:`DroppedNodes.input_nodes_kept`, every node of a variable kept or
            marginalized together.
        :raises MultivariateInputDropoutError: If an input layer has nodes over several
            variables at once.
        """
        if self.input_keep_probability == 1.0:
            return {}
        variables_kept = (
            random_numbers.draw_uniform(shape=tuple(events.shape))
            < self.input_keep_probability
        )
        is_observed = array_namespace(variables_kept).asarray(
            [column in observed_columns for column in range(events.shape[1])],
            device=device(variables_kept),
        )
        variables_kept = variables_kept | is_observed
        kept_by_position = {}
        for position, layer in enumerate(layers):
            if not isinstance(layer, LeafLayer):
                continue
            if not isinstance(layer, UnivariateInputLayer):
                raise MultivariateInputDropoutError(layer_type=type(layer))
            kept = layer.column_of(events=variables_kept)
            kept_by_position[position] = kept if kept.ndim == 2 else kept[:, None]
        return kept_by_position

    def sum_children_kept(
        self,
        *,
        layers: list[Layer],
        number_of_rows: int,
        random_numbers: RandomNumberStream,
    ) -> dict[int, BackendArray]:
        """
        :param layers: The layers of the circuit, in the order of ``all_layers``, the
            root first.
        :param number_of_rows: The number of rows of the step.
        :param random_numbers: The random numbers the children are dropped by.
        :return: :attr:`DroppedNodes.sum_children_kept`, for every child layer of a sum
            layer but the root.
        """
        if self.sum_keep_probability == 1.0:
            return {}
        position_of_layer = {
            id(layer): position for position, layer in enumerate(layers)
        }
        dropped_positions = sorted(
            {
                position_of_layer[id(child_layer)]
                for layer in layers[1:]
                if isinstance(layer, SumLayer)
                for child_layer in layer.child_layers
            }
        )
        return {
            position: random_numbers.draw_uniform(
                shape=(number_of_rows, layers[position].number_of_nodes)
            )
            < self.sum_keep_probability
            for position in dropped_positions
        }
