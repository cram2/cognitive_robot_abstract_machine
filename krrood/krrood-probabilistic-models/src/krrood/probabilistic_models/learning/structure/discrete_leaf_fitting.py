"""
Leaves of symbolic and integer variables fitted to the frequencies of their values.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from krrood.random_events.variable import Integer, Symbolic

from krrood.probabilistic_models.distributions.distributions import (
    IntegerDistribution,
    SymbolicDistribution,
)
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    ProbabilisticCircuit,
    Unit,
    leaf,
)
from krrood.probabilistic_models.utils import MissingDict
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    HostSampleValues,
    StateIndices,
    StateValues,
)


# %% discrete leaves


@dataclass(kw_only=True)
class DiscreteLeafFitting:
    """
    Fits the leaf of a symbolic or integer variable to the frequencies of its values,
    smoothed by a pseudocount.
    """

    pseudocount: float = 0.0
    """
    The count added to every state of a symbolic variable, and to every candidate value
    of an integer variable.
    """

    def smoothed_frequencies(
        self, *, keys: list[int], counts: StateValues
    ) -> MissingDict:
        """
        :param keys: The key of every state in the probability table of a distribution.
        :param counts: How often every state occurs, counting every row by its weight.
        :return: The smoothed frequency of every state, leaving out the states whose
            frequency is zero.
        """
        smoothed = counts + self.pseudocount
        return MissingDict(
            float,
            {
                key: float(probability)
                for key, probability in zip(keys, smoothed / smoothed.sum())
                if probability > 0
            },
        )

    def symbolic_leaf(
        self,
        *,
        circuit: ProbabilisticCircuit,
        variable: Symbolic,
        indices: StateIndices,
        weights: HostSampleValues | None = None,
    ) -> Unit:
        """
        :param circuit: The circuit the leaf is added to.
        :param variable: The variable of the leaf.
        :param indices: The position in the domain of every value.
        :param weights: The weight of every value, one each if ``None``.
        :return: The leaf of the smoothed frequencies of the domain elements.
        """
        simple_sets = variable.domain.simple_sets
        return leaf(
            SymbolicDistribution(
                variable=variable,
                probabilities=self.smoothed_frequencies(
                    keys=[simple_set.element_index for simple_set in simple_sets],
                    counts=np.bincount(
                        indices, weights=weights, minlength=len(simple_sets)
                    ),
                ),
            ),
            circuit,
        )

    def integer_leaf(
        self,
        *,
        circuit: ProbabilisticCircuit,
        variable: Integer,
        values: HostSampleValues,
        candidates: npt.NDArray[np.float64],
        weights: HostSampleValues | None = None,
    ) -> Unit:
        """
        :param circuit: The circuit the leaf is added to.
        :param variable: The variable of the leaf.
        :param values: The values of the variable.
        :param candidates: The sorted values that can get a probability, every one of
            the values among them.
        :param weights: The weight of every value, one each if ``None``.
        :return: The leaf of the smoothed frequencies of the candidates.
        """
        return leaf(
            IntegerDistribution(
                variable=variable,
                probabilities=self.smoothed_frequencies(
                    keys=[int(candidate) for candidate in candidates],
                    counts=np.bincount(
                        np.searchsorted(candidates, values),
                        weights=weights,
                        minlength=len(candidates),
                    ),
                ),
            ),
            circuit,
        )
