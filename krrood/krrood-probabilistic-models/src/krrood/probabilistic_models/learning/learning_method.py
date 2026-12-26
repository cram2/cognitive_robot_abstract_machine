"""
The ways a probabilistic circuit is fitted on a dataframe, so that a model owning a
circuit can be told how to fit it instead of fitting it itself.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import pandas as pd
from krrood.random_events.variable import Variable
from typing_extensions import Iterable, Sequence

from krrood.probabilistic_models.learning.exceptions import UnknownValuesError
from krrood.probabilistic_models.learning.structure.jpt.variables import (
    AnnotatedVariable,
    infer_variables_from_dataframe,
)
from krrood.probabilistic_models.adapters.rustworkx_tensorized.rustworkx_to_tensorized import (
    RustworkxCircuitToLayeredCircuitConverter,
)
from krrood.probabilistic_models.probabilistic_circuit.groundable_circuit import (
    GroundableCircuit,
)
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    ProbabilisticCircuit,
    SumUnit,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    SampleArray,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.layered_probabilistic_circuit import (
    LayeredProbabilisticCircuit,
)


@dataclass(kw_only=True)
class CircuitLearner(ABC):
    """
    Learns a circuit, or the parameters of one, from rows of data.
    """

    @staticmethod
    def check_for_unknown_values(
        *, data: SampleArray, variables: Iterable[Variable]
    ) -> None:
        """
        Refuse rows a learner cannot use because it needs the value of every variable.

        :param data: The rows to learn from, one column per variable.
        :param variables: The variables, in the order of the columns.
        :raises UnknownValuesError: If the value of a variable is unknown in a row.
        """
        unknown_variables = [
            variable
            for variable, is_unknown in zip(
                variables, pd.isna(data).any(axis=0), strict=True
            )
            if is_unknown
        ]
        if unknown_variables:
            raise UnknownValuesError(variables=unknown_variables)


@dataclass(kw_only=True)
class LearningMethod(CircuitLearner, ABC):
    """
    A way of fitting a probabilistic circuit on a dataframe.
    """

    @abstractmethod
    def fit(
        self,
        *,
        data: pd.DataFrame,
        variables: Iterable[AnnotatedVariable] | None = None,
    ) -> GroundableCircuit:
        """
        Fit a circuit on the rows of a dataframe.

        :param data: The training rows, one column per variable.
        :param variables: The variables inferred over the rows, one per column, carrying
            the annotation (mean, standard deviation, split thresholds) the fit is
            guided by. ``None`` infers them from the data.
        :return: The fitted circuit.
        """


@dataclass(kw_only=True)
class StratifiedLearning(LearningMethod):
    """
    Fits one circuit per distinct joint value of some variables, whose values must be
    known, and mixes them by the relative frequency of each value.

    The fitted circuit is support-deterministic over those variables, the precondition a
    causal query on them needs.
    """

    variables: Sequence[str]
    """
    The names of the variables whose joint value the rows are partitioned by; a single
    variable is a one-element sequence.
    """

    method: LearningMethod
    """
    What every partition is fitted with.
    """

    def fit(
        self,
        *,
        data: pd.DataFrame,
        variables: Iterable[AnnotatedVariable] | None = None,
    ) -> ProbabilisticCircuit:
        if variables is None:
            variables = infer_variables_from_dataframe(data)
        variables = list(variables)
        partitioning_variables = [
            annotated.variable
            for annotated in variables
            if annotated.variable.name in self.variables
        ]
        self.check_for_unknown_values(
            data=data[[variable.name for variable in partitioning_variables]],
            variables=partitioning_variables,
        )
        result = ProbabilisticCircuit()
        root = SumUnit(probabilistic_circuit=result)
        total_row_count = len(data)
        for _, partition in data.groupby(list(self.variables), sort=False):
            partition_circuit = self.method.fit(
                data=partition.reset_index(drop=True), variables=variables
            )
            node_index_map = result.mount(other=partition_circuit.root)
            root.add_subcircuit(
                subcircuit=node_index_map[partition_circuit.root.index],
                log_weight=math.log(len(partition) / total_row_count),
            )
        return result


@dataclass(kw_only=True)
class LayeredLearning(LearningMethod):
    """
    Fits a circuit with another learning method and converts it into a layered circuit.
    """

    method: LearningMethod
    """
    What the circuit is fitted with.
    """

    def fit(
        self,
        *,
        data: pd.DataFrame,
        variables: Iterable[AnnotatedVariable] | None = None,
    ) -> LayeredProbabilisticCircuit:
        return RustworkxCircuitToLayeredCircuitConverter.convert(
            data=self.method.fit(data=data, variables=variables)
        )
