"""
Strudel :cite:`dang2020strudel`: greedy learning of smooth, deterministic and
structured-decomposable circuits, starting from the circuit of a Chow-Liu tree
:cite:`chow1968approximating` and splitting it where most rows flow.
"""

from __future__ import annotations

# %% imports
import time
from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import numpy.typing as npt
from sortedcontainers import SortedSet

from krrood.probabilistic_models.learning.structure.greedy_structure_search import (
    GreedyStructureSearch,
    SearchHistory,
)
from krrood.probabilistic_models.learning.structure.hidden_chow_liu_tree.hidden_chow_liu_tree import (
    ChowLiuTree,
)
from krrood.probabilistic_models.learning.structure.mutual_information import (
    BinnedMutualInformation,
)
from krrood.probabilistic_models.learning.structure.structured_deterministic_circuit import (
    DistinctStates,
    Flows,
    StructuredDeterministicCircuit,
    SumEdge,
)
from krrood.probabilistic_models.learning.structure.variable_states import (
    VariableStates,
)


# %% recorded splits


@dataclass(kw_only=True, frozen=True)
class RecordedSplit:
    """
    A split of a search, by the indices of the units of its edge, which repeating the
    search's splits in order gives the same units.
    """

    sum_unit_index: int
    """
    The index of the sum unit of the split edge.
    """

    child_index: int
    """
    The index of the child of the split edge.
    """

    column: int
    """
    The column of the variable split on.
    """


# %% Strudel


@dataclass(kw_only=True)
class Strudel(
    GreedyStructureSearch[ChowLiuTree, StructuredDeterministicCircuit, RecordedSplit]
):
    """
    Learns a smooth, deterministic and structured-decomposable circuit
    :cite:`dang2020strudel`: the circuit of a Chow-Liu tree rooted at its centre, split
    greedily on the edge most rows flow through (eFlow), on the variable that shares the
    most mutual information with the others on those rows (vMI).
    """

    copy_depth: int = 1
    """
    The levels of units a split copies below every new product, the product included.
    """

    maximum_splits: int = 5000
    """
    The most splits the search makes.
    """

    patience: int = 100
    """
    The number of splits after the best validation log-likelihood so far that the search
    makes before it stops.
    """

    def starting_point(
        self, *, variables: SortedSet, data: npt.NDArray[np.float64]
    ) -> ChowLiuTree:
        return ChowLiuTree.from_mutual_information(
            mutual_information=self.mutual_information.estimate(
                variables=variables, data=data
            )
        ).rooted_at_centre()

    def initial_structure(
        self, *, starting_point: ChowLiuTree, variable_states: list[VariableStates]
    ) -> StructuredDeterministicCircuit:
        return StructuredDeterministicCircuit.from_chow_liu_tree(
            tree=starting_point, variable_states=variable_states
        )

    def search(
        self,
        *,
        structure: StructuredDeterministicCircuit,
        states: DistinctStates,
        validation_states: DistinctStates,
        history: SearchHistory[RecordedSplit],
    ) -> None:
        """
        Split greedily until :attr:`patience` splits passed without improvement, no edge
        is left to split, the search reached its limits or the splits reached
        :attr:`maximum_splits`; see :meth:`GreedyStructureSearch.search`.
        """
        start = time.perf_counter()
        scores = history.mean_validation_log_likelihoods
        flows = self.fitted_flows(
            circuit=structure,
            states=states,
            validation_states=validation_states,
            scores=scores,
        )
        for _ in range(self.maximum_splits):
            if len(scores) - 1 - int(
                np.argmax(scores)
            ) >= self.patience or self.has_reached_limits(
                structure=structure,
                elapsed=timedelta(seconds=time.perf_counter() - start),
            ):
                break
            edge = self.edge_with_most_flow(circuit=structure, flows=flows)
            if edge is None:
                break
            split = RecordedSplit(
                sum_unit_index=edge.sum_unit.index,
                child_index=edge.child.index,
                column=self.most_dependent_variable(
                    columns=structure.split_variables(edge=edge),
                    states=states,
                    distinct_rows=flows.rows_of_edges[edge],
                ),
            )
            self.replay(operation=split, structure=structure)
            history.operations.append(split)
            flows = self.fitted_flows(
                circuit=structure,
                states=states,
                validation_states=validation_states,
                scores=scores,
            )

    def replay(
        self, *, operation: RecordedSplit, structure: StructuredDeterministicCircuit
    ) -> None:
        graph = structure.circuit.graph
        structure.split(
            edge=SumEdge(
                sum_unit=graph[operation.sum_unit_index],
                child=graph[operation.child_index],
            ),
            column=operation.column,
            copy_depth=self.copy_depth,
        )

    def deterministic_circuit(
        self, *, structure: StructuredDeterministicCircuit
    ) -> StructuredDeterministicCircuit:
        return structure

    def fitted_flows(
        self,
        *,
        circuit: StructuredDeterministicCircuit,
        states: DistinctStates,
        validation_states: DistinctStates,
        scores: list[float],
    ) -> Flows:
        """
        Estimate the parameters of the circuit from the training rows and score it on
        the validation rows.

        :param circuit: The circuit.
        :param states: The distinct training rows.
        :param validation_states: The distinct validation rows.
        :param scores: Extended by the mean log-likelihood of the validation rows.
        :return: The flows of the training rows the parameters were estimated from.
        """
        result = circuit.fit(states=states, pseudocount=self.pseudocount)
        scores.append(circuit.mean_log_likelihood(states=validation_states))
        return result

    @staticmethod
    def edge_with_most_flow(
        *, circuit: StructuredDeterministicCircuit, flows: Flows
    ) -> SumEdge | None:
        """
        :param circuit: The circuit.
        :param flows: The flows of the training rows.
        :return: The edge with the most rows flowing through it among those whose child
            has a variable to split on, the first in topological order among several;
            ``None`` if no edge has one.
        """
        by_descending_flow = sorted(
            flows.counts_of_edges, key=lambda edge: -flows.counts_of_edges[edge]
        )
        return next(
            (edge for edge in by_descending_flow if circuit.split_variables(edge=edge)),
            None,
        )

    @staticmethod
    def most_dependent_variable(
        *,
        columns: list[int],
        states: DistinctStates,
        distinct_rows: npt.NDArray[np.int64],
    ) -> int:
        """
        :param columns: The columns of the variables to choose from.
        :param states: The distinct training rows.
        :param distinct_rows: The distinct rows flowing through the edge to split.
        :return: The column whose summed mutual information with the other columns is
            largest on the rows, the first among several.
        """
        if len(distinct_rows) == 0:
            return columns[0]
        mutual_information = BinnedMutualInformation().estimate_from_levels(
            levels=states.states_of_rows(distinct_rows=distinct_rows, columns=columns),
            row_counts=states.row_counts.take(distinct_rows),
        )
        return columns[int(np.argmax(mutual_information.sum(axis=1)))]
