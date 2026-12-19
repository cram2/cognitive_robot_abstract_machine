"""
Vtrees :cite:`liang2017learning`: full binary trees over the variables that a
probabilistic sentential decision diagram is normalized for, and their induction from
the mutual information between the variables.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import rustworkx as rx


# %% vtree


@dataclass(kw_only=True, frozen=True)
class Vtree:
    """
    A full binary tree whose leaves are the columns of the variables; every inner node
    splits its variables into those of its left subtree, which its primes range over,
    and those of its right subtree, which its subs range over.
    """

    columns: frozenset[int]
    """
    The columns of the variables of this subtree.
    """

    left: Vtree | None = None
    """
    The left subtree, ``None`` for a leaf.
    """

    right: Vtree | None = None
    """
    The right subtree, ``None`` for a leaf.
    """

    @classmethod
    def leaf(cls, *, column: int) -> Vtree:
        """
        :param column: The column of a variable.
        :return: The leaf of the variable.
        """
        return cls(columns=frozenset([column]))

    @classmethod
    def joined(cls, *, left: Vtree, right: Vtree) -> Vtree:
        """
        :param left: A subtree.
        :param right: A subtree over other variables.
        :return: The inner node with the subtrees as its children.
        """
        return cls(columns=left.columns | right.columns, left=left, right=right)

    @property
    def is_leaf(self) -> bool:
        """
        :return: Whether this node is a leaf.
        """
        return self.left is None

    @property
    def column(self) -> int:
        """
        :return: The column of the variable of a leaf.
        """
        [result] = self.columns
        return result

    def inner_nodes(self) -> list[Vtree]:
        """
        :return: The inner nodes of this subtree, every node after its descendants.
        """
        if self.is_leaf:
            return []
        return self.left.inner_nodes() + self.right.inner_nodes() + [self]


# %% bottom-up induction


@dataclass(kw_only=True)
class BottomUpVtreeInduction:
    """
    Builds a balanced vtree from the leaves up :cite:`liang2017learning`: every level
    pairs the subtrees of the level below so that the summed average pairwise mutual
    information of the pairs is largest, leaving one subtree unpaired on an odd level.
    """

    weight_resolution: float = 1e-6
    """
    The mutual information that one unit of the integer weights of the matching stands
    for.
    """

    def vtree(self, *, mutual_information: npt.NDArray[np.float64]) -> Vtree:
        """
        :param mutual_information: The symmetric matrix of mutual information between
            the variables, one row per column of the data.
        :return: The vtree over every column.
        """
        level = [Vtree.leaf(column=column) for column in range(len(mutual_information))]
        while len(level) > 1:
            level = self.paired_level(
                subtrees=level, mutual_information=mutual_information
            )
        return level[0]

    def paired_level(
        self, *, subtrees: list[Vtree], mutual_information: npt.NDArray[np.float64]
    ) -> list[Vtree]:
        """
        :param subtrees: The subtrees of a level, at least two.
        :param mutual_information: The matrix of mutual information between the
            variables.
        :return: The subtrees of the next level: the pairs of a maximum-weight perfect
            matching, and on an odd level the subtree a dummy vertex of weight zero is
            matched to, unpaired.
        """
        graph = rx.PyGraph()
        graph.add_nodes_from(range(len(subtrees) + len(subtrees) % 2))
        for first in range(len(subtrees)):
            for second in range(first + 1, len(subtrees)):
                graph.add_edge(
                    first,
                    second,
                    self.integer_weight(
                        mutual_information=self.average_mutual_information(
                            first=subtrees[first],
                            second=subtrees[second],
                            mutual_information=mutual_information,
                        )
                    ),
                )
            if len(subtrees) % 2:
                graph.add_edge(first, len(subtrees), 0)
        pairs = sorted(
            tuple(sorted(pair))
            for pair in rx.max_weight_matching(
                graph, max_cardinality=True, weight_fn=lambda weight: weight
            )
        )
        return [
            (
                subtrees[first]
                if second == len(subtrees)
                else Vtree.joined(left=subtrees[first], right=subtrees[second])
            )
            for first, second in pairs
        ]

    def integer_weight(self, *, mutual_information: float) -> int:
        """
        :param mutual_information: A mutual information.
        :return: The integer weight the matching reads for it.
        """
        return int(round(mutual_information / self.weight_resolution))

    @staticmethod
    def average_mutual_information(
        *, first: Vtree, second: Vtree, mutual_information: npt.NDArray[np.float64]
    ) -> float:
        """
        :param first: A subtree.
        :param second: A subtree over other variables.
        :param mutual_information: The matrix of mutual information between the
            variables.
        :return: The mean mutual information over every pair of a variable of each.
        """
        return float(
            mutual_information[
                np.ix_(sorted(first.columns), sorted(second.columns))
            ].mean()
        )
