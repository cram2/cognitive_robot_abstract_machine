"""
The bottom-up induction of the variable tree :cite:`liang2017learning` that a
probabilistic sentential decision diagram is normalized for, from the mutual information
between the variables.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import rustworkx as rx
from sortedcontainers import SortedSet

from krrood.probabilistic_models.learning.structure.region_graph.region_graph import (
    VariableRegion,
)
from krrood.probabilistic_models.learning.structure.region_graph.variable_tree import (
    VariableTree,
)


# %% bottom-up induction


@dataclass(kw_only=True)
class BottomUpVariableTreeInduction:
    """
    Builds a balanced variable tree from the leaves up :cite:`liang2017learning`: every
    level pairs the subtrees of the level below so that the summed average pairwise
    mutual information of the pairs is largest, leaving one subtree unpaired on an odd
    level.
    """

    weight_resolution: float = 1e-6
    """
    The mutual information that one unit of the integer weights of the matching stands
    for.
    """

    def variable_tree(
        self, *, variables: SortedSet, mutual_information: npt.NDArray[np.float64]
    ) -> VariableTree:
        """
        :param variables: The variables, one per column of the data.
        :param mutual_information: The symmetric matrix of mutual information between
            the variables, one row per column.
        :return: The variable tree over every variable.
        """
        result = VariableTree(variables=variables)
        level = [result.leaf_region(column=column) for column in range(len(variables))]
        while len(level) > 1:
            level = self.paired_level(
                tree=result, regions=level, mutual_information=mutual_information
            )
        return result

    def paired_level(
        self,
        *,
        tree: VariableTree,
        regions: list[VariableRegion],
        mutual_information: npt.NDArray[np.float64],
    ) -> list[VariableRegion]:
        """
        :param tree: The tree being built, extended by the regions of the next level.
        :param regions: The parentless regions of a level, at least two.
        :param mutual_information: The matrix of mutual information between the
            variables.
        :return: The regions of the next level: the joined pairs of a maximum-weight
            perfect matching, and on an odd level the region a dummy vertex of weight
            zero is matched to, unpaired.
        """
        weights = self.integer_weights(
            tree=tree, regions=regions, mutual_information=mutual_information
        )
        sources, targets = np.triu_indices(len(regions), k=1)
        edge_weights = weights[sources, targets]
        if len(regions) % 2:
            sources = np.concatenate([sources, np.arange(len(regions))])
            targets = np.concatenate([targets, np.full(len(regions), len(regions))])
            edge_weights = np.concatenate([edge_weights, np.zeros(len(regions), int)])
        order = np.lexsort((targets, sources))
        graph = rx.PyGraph()
        graph.add_nodes_from(range(len(regions) + len(regions) % 2))
        graph.extend_from_weighted_edge_list(
            list(
                zip(
                    sources[order].tolist(),
                    targets[order].tolist(),
                    edge_weights[order].tolist(),
                )
            )
        )
        pairs = sorted(
            tuple(sorted(pair))
            for pair in rx.max_weight_matching(
                graph, max_cardinality=True, weight_fn=lambda weight: weight
            )
        )
        return [
            (
                regions[first]
                if second == len(regions)
                else tree.joined_region(left=regions[first], right=regions[second])
            )
            for first, second in pairs
        ]

    def integer_weights(
        self,
        *,
        tree: VariableTree,
        regions: list[VariableRegion],
        mutual_information: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.int64]:
        """
        :param tree: The tree of the regions.
        :param regions: The regions of a level.
        :param mutual_information: The matrix of mutual information between the
            variables.
        :return: The integer weight the matching reads for every pair of regions: the
            mean mutual information over every pair of a variable of each, in units of
            :attr:`weight_resolution`.
        """
        membership = np.zeros((len(regions), len(mutual_information)))
        for position, region in enumerate(regions):
            columns = tree.columns(region=region)
            membership[position, sorted(columns)] = 1.0 / len(columns)
        average = membership @ mutual_information @ membership.T
        return np.rint(average / self.weight_resolution).astype(np.int64)
