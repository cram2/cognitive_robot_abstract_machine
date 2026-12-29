"""
Tests of variable trees, the region graphs that split every region into a left and a
right region.
"""

from __future__ import annotations

# %% imports
from krrood.random_events.variable import Continuous
from sortedcontainers import SortedSet

from krrood.probabilistic_models.learning.structure.region_graph.variable_tree import (
    VariableTree,
)


# %% structure


def test_a_joined_region_is_partitioned_into_its_left_and_right_region():
    """
    Joining two regions adds a region over the variables of both, whose one partition
    keeps which of them is left and which right.
    """
    tree = VariableTree(
        variables=SortedSet(Continuous(name=name) for name in ["a", "b", "c"])
    )
    first = tree.leaf_region(column=2)
    second = tree.leaf_region(column=0)
    joined = tree.joined_region(left=first, right=second)

    partition = tree.partition(region=joined)

    assert partition.left is first
    assert partition.right is second
    assert tree.columns(region=joined) == frozenset([0, 2])
    assert tree.root is joined
    assert tree.inner_regions() == [joined]


def test_a_leaf_region_has_no_partition():
    """
    A leaf region stands for one variable and is not split.
    """
    tree = VariableTree(variables=SortedSet([Continuous(name="a")]))
    leaf = tree.leaf_region(column=0)

    assert tree.partition(region=leaf) is None
    assert tree.columns(region=leaf) == frozenset([0])
    assert tree.inner_regions() == []
