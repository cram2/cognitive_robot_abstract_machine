"""
The entropy regularization of :cite:`liu2021tractable`, algorithm 3, as a change of the
edge counts that tensorized expectation maximization maximizes.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass

from array_api_compat import array_namespace

from krrood.probabilistic_models.learning.parameters.expectation_maximization.layer_maximization import (
    EdgeCounts,
    SufficientStatistics,
)
from krrood.probabilistic_models.learning.parameters.tractable_regularization.exceptions import (
    NegativeEntropyStrengthError,
)
from krrood.probabilistic_models.learning.parameters.tractable_regularization.entropy import (
    LatentVariableEntropies,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    BackendArray,
    NodeValues,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.exceptions import (
    RootIsNotOneSumUnitError,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.base import (
    InnerLayer,
    Layer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.edge_matrix import (
    RowReduction,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.sum_layer import (
    SumLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.step_repetition import (
    StepRepetition,
)


# %% entropy regularization


@dataclass(kw_only=True)
class EntropyRegularization:
    """
    The weights of every mixture maximize the average log-likelihood of the rows plus
    :attr:`strength` times the entropy of the circuit over its observed and latent
    variables, one mixture at a time from the root down, given the entropies of its
    children at the current parameters.
    """

    strength: float
    """
    The weight of the entropy in the objective, called tau in the paper.
    """

    bisection_steps: int = 60
    """
    The number of halvings of the interval of the Lagrange multiplier of every mixture.
    """

    newton_steps: int = 30
    """
    The number of Newton steps that solve for every logarithmic weight given the
    multiplier of its mixture.
    """

    maximum_newton_step: float = 5.0
    """
    The largest change of a logarithmic weight in one Newton step, which keeps the
    exponential of the negated logarithmic weight finite.
    """

    def __post_init__(self) -> None:
        """
        :raises NegativeEntropyStrengthError: If the strength is negative.
        """
        if self.strength < 0:
            raise NegativeEntropyStrengthError(strength=self.strength)

    def regularized_statistics(
        self,
        *,
        root: Layer,
        layers: list[Layer],
        statistics: list[SufficientStatistics],
    ) -> list[SufficientStatistics]:
        """
        :param root: The root layer of the circuit at the parameters the statistics
            were counted with, a sum layer with one node.
        :param layers: The layers of the circuit the statistics belong to.
        :param statistics: The sufficient statistics of every layer of ``layers``.
        :return: The statistics with the edge counts of every sum layer replaced by
            counts whose proportions are its regularized weights.
        :raises RootIsNotOneSumUnitError: If the root is not a sum layer with one node,
            whose edge counts add up to the number of rows.
        """
        edge_counts = {
            layer: layer_statistics
            for layer, layer_statistics in zip(layers, statistics)
            if isinstance(layer_statistics, EdgeCounts)
        }
        if not (
            isinstance(root, SumLayer)
            and root.number_of_nodes == 1
            and root in edge_counts
        ):
            raise RootIsNotOneSumUnitError(root=root)
        regularized = self.regularized_edge_counts(root=root, edge_counts=edge_counts)
        return [
            regularized.get(layer, layer_statistics)
            for layer, layer_statistics in zip(layers, statistics)
        ]

    def regularized_edge_counts(
        self, *, root: SumLayer, edge_counts: dict[SumLayer, EdgeCounts]
    ) -> dict[SumLayer, EdgeCounts]:
        """
        Regularize every sum layer given the top-down probabilities of its nodes under
        the regularized weights of the layers above it.

        :param root: The root layer of the circuit, a sum layer with one node.
        :param edge_counts: The edge counts of every sum layer.
        :return: The counts of every sum layer whose proportions are its regularized
            weights, those of a node without counts scaled to the number of rows times
            its top-down probability.
        """
        namespace = root.namespace
        number_of_rows = namespace.sum(edge_counts[root].counts)
        entropies = LatentVariableEntropies(root=root).node_entropies()
        top_down_probabilities: dict[Layer, NodeValues] = {
            root: namespace.ones_like(entropies[root])
        }
        result = {}
        for layer in root.all_layers():
            if not isinstance(layer, InnerLayer):
                continue
            node_probabilities = top_down_probabilities[layer]
            edge_probabilities = layer.edges.values_of_rows(values=node_probabilities)
            if isinstance(layer, SumLayer):
                counts = edge_counts[layer].counts
                weights = self.regularized_weights(
                    layer=layer,
                    average_counts=counts / number_of_rows,
                    top_down_probabilities=node_probabilities,
                    child_entropies=namespace.concat(
                        [entropies[child] for child in layer.child_layers], axis=-1
                    ),
                )
                node_counts = layer.edges.reduce_by_row(
                    values=counts, reduction=RowReduction.SUM
                )
                # a node no row reached keeps its regularized weights at the count the
                # circuit expects of it
                is_reached = node_counts > 0
                scale = namespace.where(
                    is_reached, node_counts, number_of_rows * node_probabilities
                )
                result[layer] = EdgeCounts(
                    counts=weights * layer.edges.values_of_rows(values=scale)
                )
                edge_probabilities = weights * edge_probabilities
            child_probabilities = layer.edges.reduce_by_column(
                values=layer.edges.edge_values(stored=edge_probabilities),
                reduction=RowReduction.SUM,
            )
            offsets = layer.column_offsets
            for index, child in enumerate(layer.child_layers):
                own = child_probabilities[..., offsets[index] : offsets[index + 1]]
                top_down_probabilities[child] = (
                    own
                    if child not in top_down_probabilities
                    else top_down_probabilities[child] + own
                )
        return result

    def regularized_weights(
        self,
        *,
        layer: SumLayer,
        average_counts: BackendArray,
        top_down_probabilities: NodeValues,
        child_entropies: NodeValues,
    ) -> BackendArray:
        """
        Solve equation 5 of the paper for the weights of every node of a sum layer.

        :param layer: The sum layer.
        :param average_counts: The edge counts divided by the number of rows, laid out
            as the layer's weights, called d in the paper.
        :param top_down_probabilities: The top-down probability of every node.
        :param child_entropies: The entropy of every node of the child layers, in the
            order of the layer's columns.
        :return: The regularized weights laid out as the layer's weights, which add up
            to one for every node with a positive top-down probability or count.
        """
        namespace = layer.namespace
        edges = layer.edges
        is_edge = namespace.isfinite(layer.log_weights)
        zero = namespace.zeros_like(average_counts)
        counts = namespace.where(is_edge, namespace.clip(average_counts, min=0.0), zero)
        pull = self.strength * edges.values_of_rows(values=top_down_probabilities)
        entropies = namespace.where(
            is_edge, edges.values_of_columns(values=child_entropies), zero
        )
        children = edges.values_of_rows(
            values=edges.reduce_by_row(
                values=namespace.astype(is_edge, counts.dtype),
                reduction=RowReduction.SUM,
            )
        )
        log_children = namespace.log(namespace.clip(children, min=1.0))
        # at the lower bound every node has a weight of at least one, at the upper
        # bound every weight is at most one over the number of children of its node
        lower = namespace.min(
            namespace.where(is_edge, counts + pull * entropies, namespace.inf)
        )
        upper = namespace.max(
            namespace.where(
                is_edge,
                counts * children + pull * (log_children + entropies),
                -namespace.inf,
            )
        )
        node_zeros = namespace.zeros_like(top_down_probabilities)

        def bisection_step(
            state: tuple[NodeValues, NodeValues, BackendArray],
        ) -> tuple[NodeValues, NodeValues, BackendArray]:
            """
            :param state: The bounds of the multiplier of every node and the
                logarithmic weights at the last midpoints.
            :return: The half of both intervals that holds the multiplier at which
                the weights of the node add up to one, and the weights at the midpoints.
            """
            lower_bounds, upper_bounds, previous_log_weights = state
            multipliers = (lower_bounds + upper_bounds) / 2
            next_log_weights = self.log_weights_given_multipliers(
                counts=counts,
                pull=pull,
                entropies=entropies,
                multipliers=edges.values_of_rows(values=multipliers),
                start=previous_log_weights,
            )
            totals = edges.reduce_by_row(
                values=namespace.where(is_edge, namespace.exp(next_log_weights), zero),
                reduction=RowReduction.SUM,
            )
            is_too_large = totals > 1
            return (
                namespace.where(is_too_large, multipliers, lower_bounds),
                namespace.where(is_too_large, upper_bounds, multipliers),
                next_log_weights,
            )

        _, _, log_weights = StepRepetition.from_arrays(arrays=[counts]).repeated(
            step=bisection_step,
            times=self.bisection_steps,
            start=(node_zeros + lower, node_zeros + upper, zero),
        )
        regularized = namespace.where(is_edge, namespace.exp(log_weights), zero)
        # without pull the objective is the likelihood alone, which the counts maximize
        proportions = namespace.where(pull > 0, regularized, counts)
        totals = edges.values_of_rows(
            values=edges.reduce_by_row(values=proportions, reduction=RowReduction.SUM)
        )
        has_total = totals > 0
        return namespace.where(
            has_total, proportions / namespace.where(has_total, totals, 1.0), zero
        )

    def log_weights_given_multipliers(
        self,
        *,
        counts: BackendArray,
        pull: BackendArray,
        entropies: BackendArray,
        multipliers: BackendArray,
        start: BackendArray,
    ) -> BackendArray:
        """
        :param counts: The average count of every edge.
        :param pull: The strength times the top-down probability of the node of every
            edge.
        :param entropies: The entropy of the child of every edge.
        :param multipliers: The Lagrange multiplier of the node of every edge.
        :param start: The logarithmic weights the Newton steps start from, capped at
            zero.
        :return: The logarithm ``u`` of every weight that solves
            ``counts * exp(-u) - pull * u + pull * entropy = multiplier``.
        """
        namespace = array_namespace(counts)
        has_count = counts > 0

        def newton_step(log_weights: BackendArray) -> BackendArray:
            """
            :param log_weights: The current logarithmic weights.
            :return: The weights after one Newton step, its size capped.
            """
            exponential = namespace.where(
                has_count, counts * namespace.exp(-log_weights), 0.0
            )
            residual = exponential - pull * (log_weights - entropies) - multipliers
            slope = -exponential - pull
            is_descending = slope < 0
            step = namespace.where(
                is_descending,
                residual / namespace.where(is_descending, slope, -1.0),
                0.0,
            )
            return log_weights - namespace.clip(
                step, min=-self.maximum_newton_step, max=self.maximum_newton_step
            )

        return StepRepetition.from_arrays(arrays=[counts]).repeated(
            step=newton_step,
            times=self.newton_steps,
            start=namespace.clip(start, max=0.0),
        )
