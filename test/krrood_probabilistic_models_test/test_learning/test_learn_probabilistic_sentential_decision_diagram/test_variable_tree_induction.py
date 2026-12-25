"""
Tests of the bottom-up induction of variable trees from pairwise mutual information.
"""

from __future__ import annotations

# %% imports
import numpy as np
import numpy.typing as npt
from krrood.random_events.variable import Continuous
from sortedcontainers import SortedSet

from krrood.probabilistic_models.learning.structure.learn_probabilistic_sentential_decision_diagram.variable_tree_induction import (
    BottomUpVariableTreeInduction,
)
from krrood.probabilistic_models.learning.structure.mutual_information import (
    BinnedMutualInformation,
)
from krrood.probabilistic_models.learning.structure.region_graph.region_graph import (
    VariableRegion,
)
from krrood.probabilistic_models.learning.structure.region_graph.variable_tree import (
    VariableTree,
)
from ..test_hidden_chow_liu_tree.dependent_bits import DependentBits


# %% helpers


def induced_tree(*, mutual_information: npt.NDArray[np.float64]) -> VariableTree:
    """
    :param mutual_information: A symmetric matrix of mutual information.
    :return: The variable tree induced over one continuous variable per row.
    """
    return BottomUpVariableTreeInduction().variable_tree(
        variables=SortedSet(
            Continuous(name=f"x{column:02d}")
            for column in range(len(mutual_information))
        ),
        mutual_information=mutual_information,
    )


def sibling_leaves(*, tree: VariableTree) -> set[frozenset[int]]:
    """
    :param tree: A variable tree.
    :return: The columns of every pair of leaves that are siblings.
    """
    partitions = [tree.partition(region=region) for region in tree.inner_regions()]
    return {
        tree.columns(region=partition.left) | tree.columns(region=partition.right)
        for partition in partitions
        if tree.partition(region=partition.left) is None
        and tree.partition(region=partition.right) is None
    }


def leaf_columns(*, tree: VariableTree, region: VariableRegion) -> list[int]:
    """
    :param tree: A variable tree.
    :param region: A region of it.
    :return: The column of every leaf below the region, from left to right.
    """
    partition = tree.partition(region=region)
    if partition is None:
        return sorted(tree.columns(region=region))
    return leaf_columns(tree=tree, region=partition.left) + leaf_columns(
        tree=tree, region=partition.right
    )


def root_children_columns(*, tree: VariableTree) -> set[frozenset[int]]:
    """
    :param tree: A variable tree with more than one variable.
    :return: The columns of the two children of the root.
    """
    partition = tree.partition(region=tree.root)
    return {
        tree.columns(region=partition.left),
        tree.columns(region=partition.right),
    }


# %% pairing


def test_the_lowest_level_pairs_the_copied_variables():
    """
    The variables that copy each other share the most information, so they are paired on
    the lowest level.
    """
    bits = DependentBits()
    mutual_information = BinnedMutualInformation().estimate(
        variables=bits.variables, data=bits.rows()
    )

    tree = BottomUpVariableTreeInduction().variable_tree(
        variables=bits.variables, mutual_information=mutual_information
    )

    assert sibling_leaves(tree=tree) == bits.copied_pairs


def test_every_variable_is_a_leaf_once_for_an_odd_number_of_variables():
    """
    With an odd number of variables every level leaves one subtree unpaired, and every
    variable is still a leaf exactly once.
    """
    generator = np.random.default_rng(0)
    weights = generator.random((7, 7))
    mutual_information = (weights + weights.T) * (1 - np.eye(7))

    tree = induced_tree(mutual_information=mutual_information)

    assert sorted(leaf_columns(tree=tree, region=tree.root)) == list(range(7))
    assert tree.columns(region=tree.root) == frozenset(range(7))


def test_an_odd_level_leaves_out_the_subtree_whose_absence_pairs_best():
    """
    Of three variables the two that share the most information are paired, and the third
    joins them only on the next level.
    """
    mutual_information = np.array([[0.0, 0.1, 0.2], [0.1, 0.0, 0.9], [0.2, 0.9, 0.0]])

    tree = induced_tree(mutual_information=mutual_information)

    assert root_children_columns(tree=tree) == {frozenset([0]), frozenset([1, 2])}


def test_a_level_takes_the_pairing_with_the_most_mutual_information_in_total():
    """
    The pairing maximizes the summed mutual information of its pairs, so the strongest
    single pair is left apart when pairing it would cost more elsewhere.
    """
    mutual_information = np.zeros((4, 4))
    for first, second, value in [(0, 1, 1.0), (1, 2, 1.1), (2, 3, 0.9)]:
        mutual_information[first, second] = mutual_information[second, first] = value

    tree = induced_tree(mutual_information=mutual_information)

    assert sibling_leaves(tree=tree) == {frozenset([0, 1]), frozenset([2, 3])}


def test_higher_levels_pair_subtrees_by_their_average_mutual_information():
    """
    Subtrees are paired by the mean mutual information between their variables, so one
    strong pair of variables loses against many moderately dependent ones.
    """
    mutual_information = np.zeros((8, 8))
    for first, second in [(0, 1), (2, 3), (4, 5), (6, 7)]:
        mutual_information[first, second] = 2.0
    mutual_information[0, 2] = 1.5
    for first in (4, 5):
        for second in (0, 1):
            mutual_information[first, second] = 0.5
        for second in (2, 3):
            mutual_information[first, second] = 0.0
    for first in (6, 7):
        for second in (2, 3):
            mutual_information[first, second] = 0.5
    mutual_information = mutual_information + mutual_information.T

    tree = induced_tree(mutual_information=mutual_information)

    assert root_children_columns(tree=tree) == {
        frozenset([0, 1, 4, 5]),
        frozenset([2, 3, 6, 7]),
    }


def test_a_single_variable_is_a_leaf():
    """
    The variable tree of one variable is its leaf.
    """
    tree = induced_tree(mutual_information=np.zeros((1, 1)))

    assert tree.partition(region=tree.root) is None
    assert tree.columns(region=tree.root) == frozenset([0])
