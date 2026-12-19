"""
Tests of the bottom-up induction of vtrees from pairwise mutual information.
"""

from __future__ import annotations

# %% imports
import numpy as np

from krrood.probabilistic_models.learning.structure.learn_probabilistic_sentential_decision_diagram.vtree import (
    BottomUpVtreeInduction,
    Vtree,
)
from krrood.probabilistic_models.learning.structure.mutual_information import (
    BinnedMutualInformation,
)
from ..test_hidden_chow_liu_tree.dependent_bits import DependentBits


def sibling_leaves(*, vtree: Vtree) -> set[frozenset[int]]:
    """
    :param vtree: A vtree.
    :return: The columns of every pair of leaves that are siblings.
    """
    return {
        node.columns
        for node in vtree.inner_nodes()
        if node.left.is_leaf and node.right.is_leaf
    }


def leaf_columns(*, vtree: Vtree) -> list[int]:
    """
    :param vtree: A vtree.
    :return: The column of every leaf, from left to right.
    """
    if vtree.is_leaf:
        return list(vtree.columns)
    return leaf_columns(vtree=vtree.left) + leaf_columns(vtree=vtree.right)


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

    vtree = BottomUpVtreeInduction().vtree(mutual_information=mutual_information)

    assert sibling_leaves(vtree=vtree) == bits.copied_pairs


def test_every_variable_is_a_leaf_once_for_an_odd_number_of_variables():
    """
    With an odd number of variables every level leaves one subtree unpaired, and every
    variable is still a leaf exactly once.
    """
    generator = np.random.default_rng(0)
    weights = generator.random((7, 7))
    mutual_information = (weights + weights.T) * (1 - np.eye(7))

    vtree = BottomUpVtreeInduction().vtree(mutual_information=mutual_information)

    assert sorted(leaf_columns(vtree=vtree)) == list(range(7))
    assert vtree.columns == frozenset(range(7))


def test_an_odd_level_leaves_out_the_subtree_whose_absence_pairs_best():
    """
    Of three variables the two that share the most information are paired, and the third
    joins them only on the next level.
    """
    mutual_information = np.array([[0.0, 0.1, 0.2], [0.1, 0.0, 0.9], [0.2, 0.9, 0.0]])

    vtree = BottomUpVtreeInduction().vtree(mutual_information=mutual_information)

    assert {vtree.left.columns, vtree.right.columns} == {
        frozenset([0]),
        frozenset([1, 2]),
    }


def test_a_level_takes_the_pairing_with_the_most_mutual_information_in_total():
    """
    The pairing maximizes the summed mutual information of its pairs, so the strongest
    single pair is left apart when pairing it would cost more elsewhere.
    """
    mutual_information = np.zeros((4, 4))
    for first, second, value in [(0, 1, 1.0), (1, 2, 1.1), (2, 3, 0.9)]:
        mutual_information[first, second] = mutual_information[second, first] = value

    vtree = BottomUpVtreeInduction().vtree(mutual_information=mutual_information)

    assert sibling_leaves(vtree=vtree) == {frozenset([0, 1]), frozenset([2, 3])}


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

    vtree = BottomUpVtreeInduction().vtree(mutual_information=mutual_information)

    assert {vtree.left.columns, vtree.right.columns} == {
        frozenset([0, 1, 4, 5]),
        frozenset([2, 3, 6, 7]),
    }


def test_a_single_variable_is_a_leaf():
    """
    The vtree of one variable is its leaf.
    """
    vtree = BottomUpVtreeInduction().vtree(mutual_information=np.zeros((1, 1)))

    assert vtree.is_leaf
    assert vtree.columns == frozenset([0])
