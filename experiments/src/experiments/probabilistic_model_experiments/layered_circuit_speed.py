"""
Speed of the layered numpy probabilistic circuit compared to the rustworkx circuit it is
converted from, on a joint probability tree fitted to correlated normal samples: the
non-structural queries, truncating to events with a growing number of simple sets, and
conditioning on a partial point.
"""

from __future__ import annotations

import enum
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from krrood.random_events.interval import SimpleInterval
from krrood.random_events.product_algebra import Event, SimpleEvent
from krrood.random_events.variable import Continuous
from typing_extensions import Any, Callable, Self

from experiments.experiment_definitions import (
    ExperimentResult,
    ExperimentsTable,
    MeanAndStandardDeviation,
    TypstRenderer,
    Unit,
)
from krrood.entity_query_language.backends import (
    EntityQueryLanguageGenerativeBackend,
)
from krrood.entity_query_language.factories import a, variable_from
from krrood.exceptions import DataclassException
from krrood.probabilistic_models.adapters.rustworkx_tensorized.rustworkx_to_tensorized import (
    RustworkxCircuitToLayeredCircuitConverter,
)
from krrood.probabilistic_models.learning.structure.jpt.jpt import JointProbabilityTree
from krrood.probabilistic_models.learning.structure.jpt.variables import (
    infer_variables_from_dataframe,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.layered_probabilistic_circuit import (
    LayeredProbabilisticCircuit,
)
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    ProbabilisticCircuit as RustworkxProbabilisticCircuit,
)


class BenchmarkStage(enum.Enum):
    """
    Whether a query benchmark ran on the original circuit or on the circuit truncated to
    the most simple sets.
    """

    BEFORE_TRUNCATION = "before truncation"
    AFTER_TRUNCATION = "after truncation"


@dataclass(kw_only=True)
class CorrelatedNormalTreeFactory:
    """
    Learns a joint probability tree fitted to correlated normal samples, shared by every
    measurement in this experiment.
    """

    number_of_variables: int = 4
    """
    Number of continuous variables of the fitted samples.
    """

    number_of_samples: int = 5000
    """
    Number of samples drawn to fit the tree.
    """

    minimum_samples_per_leaf: float = 0.02
    """
    Minimum fraction of samples a leaf of the tree must hold.
    """

    minimum_samples_per_quantile: int = 50
    """
    Minimum number of samples per quantile when inferring the variables' domains.
    """

    def learn_circuit(self) -> JointProbabilityTree:
        """
        :return: A joint probability tree fitted to correlated normal samples.
        """
        np.random.seed(69)
        covariance = np.random.uniform(
            0, 1, (self.number_of_variables, self.number_of_variables)
        )
        covariance = covariance @ covariance.T
        data = np.random.multivariate_normal(
            np.zeros(self.number_of_variables), covariance, self.number_of_samples
        )
        frame = pd.DataFrame(
            data, columns=[f"x_{index}" for index in range(self.number_of_variables)]
        )
        variables = infer_variables_from_dataframe(
            frame, minimum_samples_per_quantile=self.minimum_samples_per_quantile
        )
        return JointProbabilityTree(
            annotated_variables=variables,
            minimum_samples_per_leaf=self.minimum_samples_per_leaf,
        ).fit(data=frame)


@dataclass(kw_only=True)
class StaircaseTruncation:
    """
    Truncating a circuit to a staircase of disjoint boxes.
    """

    number_of_simple_sets: int
    """
    How many disjoint boxes the staircase is made of.
    """

    @classmethod
    def variants(cls) -> list[Self]:
        """
        :return: The truncations the benchmark measures, from the fewest simple sets to
            the most.
        """
        truncations = a(cls)(number_of_simple_sets=variable_from([5, 10, 25, 50, 100]))
        return list(
            truncations.evaluate(backend=EntityQueryLanguageGenerativeBackend())
        )


def staircase_of_boxes(
    first: Continuous,
    second: Continuous,
    first_interval: SimpleInterval,
    second_interval: SimpleInterval,
    number_of_boxes: int,
) -> Event:
    """
    Build an event out of ``number_of_boxes`` disjoint boxes, each with its own window
    of both variables, so that the boxes are not merged into composite intervals.

    :param first: The first variable to slice.
    :param second: The second variable to slice.
    :param first_interval: The range of the first variable.
    :param second_interval: The range of the second variable.
    :param number_of_boxes: The number of boxes.
    :return: The event.
    """
    first_edges = np.linspace(
        first_interval.lower, first_interval.upper, number_of_boxes + 1
    )
    second_edges = np.linspace(
        second_interval.lower, second_interval.upper, number_of_boxes + 1
    )

    result = None
    for index in range(number_of_boxes):
        box = SimpleEvent.from_data(
            {
                first: SimpleInterval.from_data(
                    lower=first_edges[index], upper=first_edges[index + 1]
                ).as_composite_set(),
                second: SimpleInterval.from_data(
                    lower=second_edges[index], upper=second_edges[index + 1]
                ).as_composite_set(),
            }
        ).as_composite_set()
        result = box if result is None else result | box
    return result


@dataclass(kw_only=True)
class TimedCall:
    """
    The duration of a function over several runs, and the result of its last run.
    """

    duration: MeanAndStandardDeviation
    """
    The duration in milliseconds.
    """

    result: Any
    """
    The result of the last run.
    """

    @classmethod
    def measure(cls, *, function: Callable[[], Any], repeats: int = 3) -> TimedCall:
        """
        :param function: The function to time.
        :param repeats: How often to run it.
        :return: The duration over all runs and the result of the last one.
        """
        durations = []
        result = None
        for _ in range(repeats):
            start = time.perf_counter()
            result = function()
            durations.append((time.perf_counter() - start) * 1000)
        return cls(
            duration=MeanAndStandardDeviation.from_measurements(
                measurements=durations, unit=Unit.MILLISECONDS
            ),
            result=result,
        )


@dataclass(kw_only=True)
class CircuitsDisagreeError(DataclassException):
    """
    Raised when the two circuits a benchmark compares answer the same query differently.
    """

    query: str
    """
    The query both circuits answered.
    """

    largest_difference: float
    """
    The largest absolute difference between the two answers.
    """

    absolute_tolerance: float
    """
    The absolute difference that was allowed.
    """

    def error_message(self) -> str:
        return (
            f"The answers of the two circuits to the query '{self.query}' differ by up "
            f"to {self.largest_difference}, which is more than the allowed absolute "
            f"difference of {self.absolute_tolerance}."
        )

    def suggest_correction(self) -> str:
        return (
            "Check that the layered circuit was converted from the rustworkx circuit "
            "it is compared to and that both were given the same query."
        )


def raise_if_answers_disagree(
    query: str,
    rustworkx_answer: Any,
    layered_answer: Any,
    absolute_tolerance: float = 1e-8,
):
    """
    Make sure a measurement compares two circuits that still answer alike.

    :param query: The query both circuits answered.
    :param rustworkx_answer: The answer of the rustworkx circuit.
    :param layered_answer: The answer of the layered circuit.
    :param absolute_tolerance: The absolute difference allowed between the answers.
    :raises CircuitsDisagreeError: If the answers differ by more than the tolerance.
    """
    if np.allclose(rustworkx_answer, layered_answer, atol=absolute_tolerance):
        return
    raise CircuitsDisagreeError(
        query=query,
        largest_difference=float(
            np.max(np.abs(np.asarray(rustworkx_answer) - np.asarray(layered_answer)))
        ),
        absolute_tolerance=absolute_tolerance,
    )


def speedup_of(
    rustworkx_duration: MeanAndStandardDeviation,
    layered_duration: MeanAndStandardDeviation,
) -> float:
    """
    :param rustworkx_duration: The duration on the rustworkx circuit.
    :param layered_duration: The duration on the layered circuit.
    :return: How many times faster the layered circuit was, by mean duration.
    """
    return round(rustworkx_duration.mean / layered_duration.mean, 1)


@dataclass(kw_only=True)
class QueryDurationResult(ExperimentResult):
    """
    Wall-clock duration of one query, rustworkx vs the layered numpy circuit.
    """

    stage: BenchmarkStage
    """
    Whether this query ran on the original circuit or the one truncated to the most
    simple sets.
    """

    query: str
    """
    Name of the query, with its batch size where relevant.
    """

    rustworkx_duration: MeanAndStandardDeviation
    """
    Duration of the runs on the rustworkx circuit.
    """

    layered_duration: MeanAndStandardDeviation
    """
    Duration of the runs on the layered circuit.
    """

    speedup: float
    """
    How many times faster the layered circuit answered than rustworkx, by mean duration.
    """

    @classmethod
    def from_calls(
        cls,
        *,
        stage: BenchmarkStage,
        query: str,
        rustworkx_call: TimedCall,
        layered_call: TimedCall,
    ) -> QueryDurationResult:
        """
        :param stage: Whether this is measuring the original or the truncated circuit.
        :param query: Name of the query.
        :param rustworkx_call: The timed query on the rustworkx circuit.
        :param layered_call: The timed query on the layered circuit.
        :return: The result.
        """
        return cls(
            stage=stage,
            query=query,
            rustworkx_duration=rustworkx_call.duration,
            layered_duration=layered_call.duration,
            speedup=speedup_of(rustworkx_call.duration, layered_call.duration),
        )


def measure_query_durations(
    stage: BenchmarkStage,
    rustworkx_circuit: RustworkxProbabilisticCircuit,
    layered: LayeredProbabilisticCircuit,
) -> list[QueryDurationResult]:
    """
    Measure ``log_likelihood``, ``sample`` and ``probability_of_simple_event`` on both
    circuits.

    :param stage: Whether this is measuring the original or the truncated circuit.
    :param rustworkx_circuit: The rustworkx circuit.
    :param layered: The layered circuit it was converted from.
    :return: One result per query.
    """
    results = []

    for amount in (100, 1000, 10000):
        samples = rustworkx_circuit.sample(number_of_samples=amount)
        rustworkx_call = TimedCall.measure(
            function=lambda: rustworkx_circuit.log_likelihood(events=samples)
        )
        layered_call = TimedCall.measure(
            function=lambda: layered.log_likelihood(events=samples)
        )
        query = f"log_likelihood, {amount} events"
        raise_if_answers_disagree(query, rustworkx_call.result, layered_call.result)
        results.append(
            QueryDurationResult.from_calls(
                stage=stage,
                query=query,
                rustworkx_call=rustworkx_call,
                layered_call=layered_call,
            )
        )

    for amount in (1000, 10000):
        results.append(
            QueryDurationResult.from_calls(
                stage=stage,
                query=f"sample, {amount}",
                rustworkx_call=TimedCall.measure(
                    function=lambda: rustworkx_circuit.sample(number_of_samples=amount)
                ),
                layered_call=TimedCall.measure(
                    function=lambda: layered.sample(number_of_samples=amount)
                ),
            )
        )

    bounding_box = rustworkx_circuit.support.bounding_box()
    results.append(
        QueryDurationResult.from_calls(
            stage=stage,
            query="probability_of_simple_event",
            rustworkx_call=TimedCall.measure(
                function=lambda: rustworkx_circuit.probability_of_simple_event(
                    event=bounding_box
                )
            ),
            layered_call=TimedCall.measure(
                function=lambda: layered.probability_of_simple_event(event=bounding_box)
            ),
        )
    )

    return results


@dataclass(kw_only=True)
class TruncationScalingResult(ExperimentResult):
    """
    Cost of truncating a circuit to an event with a growing number of disjoint simple
    sets, and the size of the resulting layered circuit.
    """

    number_of_simple_sets: int
    """
    Number of disjoint simple sets the truncating event is composed of.
    """

    rustworkx_duration: MeanAndStandardDeviation
    """
    Duration of truncating the rustworkx circuit once per simple set and mixing the
    results.
    """

    layered_duration: MeanAndStandardDeviation
    """
    Duration of truncating the layered circuit in a single batched pass.
    """

    speedup: float
    """
    How many times faster the layered circuit's batched pass is than rustworkx, by mean
    duration.
    """

    result_number_of_nodes: int
    """
    Number of nodes of the layered result.
    """

    result_number_of_layers: int
    """
    Number of layers of the layered result.
    """


@dataclass(kw_only=True)
class TruncationScaling:
    """
    The measurements of truncating to a growing number of simple sets, and the circuits
    truncated to the most of them.
    """

    results: list[TruncationScalingResult]
    """
    One result per number of simple sets.
    """

    rustworkx_truncated: RustworkxProbabilisticCircuit
    """
    The rustworkx circuit truncated to the most simple sets.
    """

    layered_truncated: LayeredProbabilisticCircuit
    """
    The layered circuit truncated to the most simple sets.
    """

    @property
    def largest_number_of_simple_sets(self) -> int:
        """
        :return: The most simple sets the circuits were truncated to.
        """
        return max(result.number_of_simple_sets for result in self.results)


def measure_truncation_scaling(
    rustworkx_circuit: RustworkxProbabilisticCircuit,
    layered: LayeredProbabilisticCircuit,
    truncations: list[StaircaseTruncation],
) -> TruncationScaling:
    """
    Measure truncating both circuits to staircases of disjoint boxes.

    :param rustworkx_circuit: The rustworkx circuit.
    :param layered: The layered circuit it was converted from.
    :param truncations: The staircases to truncate to.
    :return: The measurements and the circuits truncated to the most simple sets.
    """
    bounding_box = rustworkx_circuit.support.bounding_box()
    first, second = layered.variables[0], layered.variables[1]

    results = []
    largest_rustworkx_truncated = None
    largest_layered_truncated = None

    largest = max(truncations, key=lambda truncation: truncation.number_of_simple_sets)

    for truncation in truncations:
        event = staircase_of_boxes(
            first,
            second,
            bounding_box[first].simple_sets[0],
            bounding_box[second].simple_sets[0],
            truncation.number_of_simple_sets,
        )

        rustworkx_call = TimedCall.measure(
            function=lambda: rustworkx_circuit.truncated(event=event.__deepcopy__())
        )
        layered_call = TimedCall.measure(
            function=lambda: layered.truncated(event=event.__deepcopy__())
        )
        rustworkx_truncated = rustworkx_call.result.distribution
        layered_truncated = layered_call.result.distribution
        raise_if_answers_disagree(
            f"truncation to {truncation.number_of_simple_sets} simple sets",
            rustworkx_call.result.probability,
            layered_call.result.probability,
        )

        if truncation is largest:
            largest_rustworkx_truncated = rustworkx_truncated
            largest_layered_truncated = layered_truncated

        results.append(
            TruncationScalingResult(
                number_of_simple_sets=len(event.simple_sets),
                rustworkx_duration=rustworkx_call.duration,
                layered_duration=layered_call.duration,
                speedup=speedup_of(rustworkx_call.duration, layered_call.duration),
                result_number_of_nodes=layered_truncated.number_of_nodes,
                result_number_of_layers=len(layered_truncated.layers),
            )
        )

    return TruncationScaling(
        results=results,
        rustworkx_truncated=largest_rustworkx_truncated,
        layered_truncated=largest_layered_truncated,
    )


@dataclass(kw_only=True)
class ConditioningResult(ExperimentResult):
    """
    Wall-clock duration of conditioning on a partial point, rustworkx vs the layered
    numpy circuit.
    """

    number_of_conditioned_variables: int
    """
    Number of variables the point assigns a value to.
    """

    rustworkx_duration: MeanAndStandardDeviation
    """
    Duration of the runs on the rustworkx circuit.
    """

    layered_duration: MeanAndStandardDeviation
    """
    Duration of the runs on the layered circuit.
    """

    speedup: float
    """
    How many times faster the layered circuit answered than rustworkx, by mean duration.
    """


def measure_conditioning(
    rustworkx_circuit: JointProbabilityTree, layered: LayeredProbabilisticCircuit
) -> list[ConditioningResult]:
    """
    Measure conditioning on points that fix a growing number of variables.

    The probability is checked against the marginal likelihood, since rustworkx reports
    a wrong one for circuits with shared subcircuits.

    :param rustworkx_circuit: The rustworkx circuit.
    :param layered: The layered circuit it was converted from.
    :return: One result per number of conditioned variables.
    """
    sample = rustworkx_circuit.sample(number_of_samples=1)[0]
    variables = layered.variables
    results = []

    for number_of_conditioned in range(1, len(variables) + 1):
        point = {
            variables[index]: sample[index] for index in range(number_of_conditioned)
        }
        conditioned_variables = list(point.keys())

        marginal_check = layered.marginal(variables=conditioned_variables)
        row = np.array([[point[variable] for variable in conditioned_variables]])
        expected_log_probability = float(marginal_check.log_likelihood(events=row)[0])

        rustworkx_call = TimedCall.measure(
            function=lambda: rustworkx_circuit.__deepcopy__().log_conditional_in_place(
                point=point
            ),
            repeats=5,
        )
        layered_call = TimedCall.measure(
            function=lambda: layered.__deepcopy__().log_conditional_in_place(
                point=point
            ),
            repeats=5,
        )
        raise_if_answers_disagree(
            f"conditioning on {number_of_conditioned} variables",
            expected_log_probability,
            layered_call.result.log_likelihood,
        )

        results.append(
            ConditioningResult(
                number_of_conditioned_variables=number_of_conditioned,
                rustworkx_duration=rustworkx_call.duration,
                layered_duration=layered_call.duration,
                speedup=speedup_of(rustworkx_call.duration, layered_call.duration),
            )
        )

    return results


def main() -> None:
    """
    Print the query durations of the layered circuit before and while truncating it.
    """
    rustworkx_circuit = CorrelatedNormalTreeFactory().learn_circuit()
    layered = RustworkxCircuitToLayeredCircuitConverter.convert(data=rustworkx_circuit)

    before_table = ExperimentsTable(
        experiments=measure_query_durations(
            BenchmarkStage.BEFORE_TRUNCATION, rustworkx_circuit, layered
        )
    )
    print(
        TypstRenderer(experiments_table=before_table).render_figure(
            caption=f"Query durations on a joint probability tree with "
            f"{layered.number_of_nodes} nodes, rustworkx vs the layered numpy circuit."
        )
    )
    print()

    scaling = measure_truncation_scaling(
        rustworkx_circuit, layered, StaircaseTruncation.variants()
    )
    print(
        TypstRenderer(
            experiments_table=ExperimentsTable(experiments=scaling.results)
        ).render_figure(
            caption="Truncating the circuit to a staircase of disjoint boxes with a growing "
            "number of simple sets. The layered result stays at a constant number of "
            "layers regardless of how many simple sets it was truncated to."
        )
    )
    print()

    after_table = ExperimentsTable(
        experiments=measure_query_durations(
            BenchmarkStage.AFTER_TRUNCATION,
            scaling.rustworkx_truncated,
            scaling.layered_truncated,
        )
    )
    print(
        TypstRenderer(experiments_table=after_table).render_figure(
            caption=f"Query durations on the circuit truncated to "
            f"{scaling.largest_number_of_simple_sets} simple sets "
            f"({scaling.layered_truncated.number_of_nodes} nodes)."
        )
    )
    print()

    conditioning_results = measure_conditioning(rustworkx_circuit, layered)
    print(
        TypstRenderer(
            experiments_table=ExperimentsTable(experiments=conditioning_results)
        ).render_figure(
            caption=f"Conditioning durations on a joint probability tree with "
            f"{layered.number_of_nodes} nodes, as the number of conditioned "
            f"variables grows, rustworkx vs the layered numpy circuit."
        )
    )


if __name__ == "__main__":
    main()
