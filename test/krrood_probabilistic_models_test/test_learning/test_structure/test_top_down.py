"""
Tests of learning a circuit's structure top down from subcircuits still to learn.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass, field

import numpy as np
import pytest

from krrood.probabilistic_models.learning.structure.top_down import (
    SubcircuitToLearn,
    TopDownStructureLearning,
)
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    ProbabilisticCircuit,
    ProductUnit,
    SumUnit,
)


# %% halving ranges


@dataclass(kw_only=True)
class RangeToHalve(SubcircuitToLearn):
    """
    A range of positions that is split in half until single positions remain.
    """

    start: int
    """
    The first position of the range.
    """

    end: int
    """
    The position after the last one of the range.
    """


@dataclass(kw_only=True)
class RangeHalving(TopDownStructureLearning[RangeToHalve]):
    """
    Splits ranges in half and records every range it expands.
    """

    expanded: list[tuple[int, int]] = field(default_factory=list)
    """
    The start and end of every range expanded, in order.
    """

    def expand(self, *, subcircuit_to_learn: RangeToHalve) -> list[RangeToHalve]:
        start, end = subcircuit_to_learn.start, subcircuit_to_learn.end
        self.expanded.append((start, end))
        if end - start == 1:
            return []
        middle = (start + end) // 2
        return [
            RangeToHalve(start=start, end=middle),
            RangeToHalve(start=middle, end=end),
        ]


# %% tests


def test_learning_expands_every_subcircuit_until_none_is_left():
    """
    Every range the expansions return is expanded once, down to the single positions.
    """
    halving = RangeHalving()

    halving.learn_structure(root=RangeToHalve(start=0, end=8))

    assert len(halving.expanded) == 2 * 8 - 1
    assert len(set(halving.expanded)) == len(halving.expanded)
    assert sorted(end - start for start, end in halving.expanded).count(1) == 8


def test_attach_adds_the_unit_below_a_sum_parent_with_its_weight():
    """
    A subcircuit to learn below a sum attaches its unit with its logarithmic weight.
    """
    circuit = ProbabilisticCircuit()
    parent = SumUnit(probabilistic_circuit=circuit)
    unit = ProductUnit(probabilistic_circuit=circuit)
    subcircuit_to_learn = SubcircuitToLearn(
        parent=parent, logarithmic_weight=float(np.log(0.25))
    )

    assert subcircuit_to_learn.attach(unit=unit) is unit
    assert parent.log_weighted_subcircuits == [
        (pytest.approx(subcircuit_to_learn.logarithmic_weight), unit)
    ]


def test_attach_without_parent_leaves_the_unit_a_root():
    """
    The root of the data has no parent, so its unit stays without one.
    """
    circuit = ProbabilisticCircuit()
    unit = ProductUnit(probabilistic_circuit=circuit)

    SubcircuitToLearn().attach(unit=unit)

    assert circuit.root is unit
