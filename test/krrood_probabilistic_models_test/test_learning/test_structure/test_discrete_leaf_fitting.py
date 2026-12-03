"""
Tests of fitting the leaves of symbolic and integer variables to their frequencies.
"""

from __future__ import annotations

# %% imports
import numpy as np
import pytest
from krrood.random_events.variable import Integer

from krrood.probabilistic_models.learning.structure.discrete_leaf_fitting import (
    DiscreteLeafFitting,
)
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    ProbabilisticCircuit,
)
from ..test_hidden_chow_liu_tree.dependent_bits import DependentBits


# %% symbolic leaves


def test_symbolic_leaf_is_keyed_by_the_hashes_of_the_domain_elements():
    """
    A smoothed symbolic leaf holds the probability of every domain element under its
    hash.
    """
    variable = DependentBits().variables[0]

    unit = DiscreteLeafFitting(pseudocount=0.1).symbolic_leaf(
        circuit=ProbabilisticCircuit(), variable=variable, indices=np.array([0, 0, 0])
    )

    assert set(unit.distribution.probabilities) == {
        hash(simple_set.element) for simple_set in variable.domain.simple_sets
    }


def test_symbolic_leaf_gives_every_state_its_smoothed_frequency():
    """
    The pseudocount is added to the count of every state, seen or not.
    """
    variable = DependentBits().variables[0]
    fitting = DiscreteLeafFitting(pseudocount=0.5)

    unit = fitting.symbolic_leaf(
        circuit=ProbabilisticCircuit(), variable=variable, indices=np.array([0, 0, 0])
    )

    first, second = variable.domain.simple_sets
    normalizer = 3 + 2 * fitting.pseudocount
    assert unit.distribution.probabilities[hash(first)] == pytest.approx(
        (3 + fitting.pseudocount) / normalizer
    )
    assert unit.distribution.probabilities[hash(second)] == pytest.approx(
        fitting.pseudocount / normalizer
    )


def test_unsmoothed_leaf_leaves_out_unseen_states():
    """
    Without a pseudocount, a state that never occurs has no entry in the table.
    """
    variable = DependentBits().variables[0]

    unit = DiscreteLeafFitting().symbolic_leaf(
        circuit=ProbabilisticCircuit(), variable=variable, indices=np.array([1, 1])
    )

    assert unit.distribution.probabilities == {
        hash(variable.domain.simple_sets[1]): 1.0
    }


# %% integer leaves


def test_integer_leaf_gives_every_candidate_its_smoothed_frequency():
    """
    Every candidate gets the pseudocount, so a candidate missing from the values keeps a
    probability above zero.
    """
    fitting = DiscreteLeafFitting(pseudocount=0.1)
    candidates = np.array([1.0, 4.0, 9.0])

    unit = fitting.integer_leaf(
        circuit=ProbabilisticCircuit(),
        variable=Integer(name="count"),
        values=np.array([1.0, 1.0, 9.0]),
        candidates=candidates,
    )

    normalizer = 3 + len(candidates) * fitting.pseudocount
    assert unit.distribution.probabilities == {
        1: pytest.approx((2 + fitting.pseudocount) / normalizer),
        4: pytest.approx(fitting.pseudocount / normalizer),
        9: pytest.approx((1 + fitting.pseudocount) / normalizer),
    }
