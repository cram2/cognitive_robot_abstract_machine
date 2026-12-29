"""
Variable trees :cite:`kisa2014probabilistic` (*vtrees*): region graphs that split every
region into one left and one right region, down to one region per variable.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass

from sortedcontainers import SortedSet

from krrood.probabilistic_models.learning.structure.region_graph.region_graph import (
    BipartiteRegionGraph,
    Partition,
    VariableRegion,
)


# %% partition


@dataclass(eq=False, kw_only=True)
class VariableTreePartition(Partition):
    """
    The split of an inner region of a variable tree into two regions over disjoint
    variables that together cover it.
    """

    left: VariableRegion
    """
    The region over the variables of the left subtree.
    """

    right: VariableRegion
    """
    The region over the variables of the right subtree.
    """


# %% variable tree


@dataclass(eq=False, kw_only=True)
class VariableTree(BipartiteRegionGraph):
    """
    A full binary tree whose leaves are regions over one variable each: every inner
    region has exactly one :class:`VariableTreePartition` into a left and a right
    region.
    """

    variables: SortedSet
    """
    The variables of the tree, one per column of the rows.
    """

    def leaf_region(self, *, column: int) -> VariableRegion:
        """
        :param column: The column of a variable.
        :return: A new leaf region over the variable, added to the tree.
        """
        result = VariableRegion(variables=SortedSet([self.variables[column]]))
        self.add_node(node=result)
        return result

    def joined_region(
        self, *, left: VariableRegion, right: VariableRegion
    ) -> VariableRegion:
        """
        :param left: A region of the tree without a parent.
        :param right: Another region of the tree without a parent, over other variables.
        :return: A new region over the variables of both, partitioned into them.
        """
        result = VariableRegion(variables=SortedSet(left.variables | right.variables))
        partition = VariableTreePartition(left=left, right=right)
        self.add_edges_from(
            edges=[(result, partition), (partition, left), (partition, right)]
        )
        return result

    def partition(self, *, region: VariableRegion) -> VariableTreePartition | None:
        """
        :param region: A region of the tree.
        :return: The partition of the region into its left and right region, ``None``
            for a leaf.
        """
        return next(iter(self.successors(node=region)), None)

    def inner_regions(self) -> list[VariableRegion]:
        """
        :return: The regions that are split into a left and a right region.
        """
        return [
            region
            for region in self.regions()
            if self.partition(region=region) is not None
        ]

    def columns(self, *, region: VariableRegion) -> frozenset[int]:
        """
        :param region: A region of the tree.
        :return: The columns of the variables of the region.
        """
        return frozenset(
            self.variables.index(variable) for variable in region.variables
        )
