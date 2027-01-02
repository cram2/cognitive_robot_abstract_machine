"""
Truncating a circuit to several objects expands only the sub-circuit over the variables
the objects differ in.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from krrood.random_events.interval import closed, singleton
from krrood.random_events.product_algebra import Event, SimpleEvent
from krrood.random_events.set import Set
from krrood.random_events.variable import Continuous, Symbolic

from krrood.probabilistic_models.adapters.rustworkx_tensorized.rustworkx_to_tensorized import (
    RustworkxCircuitToLayeredCircuitConverter,
)
from krrood.probabilistic_models.distributions.gaussian import GaussianDistribution
from krrood.probabilistic_models.probabilistic_circuit.disjoint_simple_events import (
    DisjointSimpleEvents,
)
from krrood.probabilistic_models.probabilistic_circuit.groundable_circuit import (
    GroundableCircuit,
)
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    ProbabilisticCircuit,
    ProductUnit,
    SumUnit,
    leaf,
)

# %% circuits and objects


@pytest.fixture(params=["rustworkx", "layered"])
def convert_circuit(
    request,
) -> Callable[[ProbabilisticCircuit], GroundableCircuit]:
    """
    Gives a circuit of rustworkx units in each of the circuit representations.
    """
    if request.param == "rustworkx":
        return lambda circuit: circuit
    return lambda circuit: RustworkxCircuitToLayeredCircuitConverter.convert(
        data=circuit
    )


def features_of_references(
    *, number_of_references: int, features_per_reference: int = 2
) -> list[list[Continuous]]:
    """
    :param number_of_references: The number of references.
    :param features_per_reference: The number of variables of every reference.
    :return: The variables describing the object of every reference.
    """
    return [
        [
            Continuous(name=f"reference_{reference}_feature_{feature}")
            for feature in range(features_per_reference)
        ]
        for reference in range(number_of_references)
    ]


def mixture_over(
    *, variables: list[Continuous], circuit: ProbabilisticCircuit, shift: float = 0.0
) -> SumUnit:
    """
    :param variables: The variables of the mixture.
    :param circuit: The circuit to build it in.
    :param shift: A shift of every mean.
    :return: A mixture of two products of Gaussians over the variables.
    """
    mixture = SumUnit(probabilistic_circuit=circuit)
    for mean, weight in [(0.0, 0.3), (1.5, 0.7)]:
        product = ProductUnit(probabilistic_circuit=circuit)
        mixture.add_subcircuit(subcircuit=product, log_weight=np.log(weight))
        for position, variable in enumerate(variables):
            product.add_subcircuit(
                subcircuit=leaf(
                    GaussianDistribution(
                        variable=variable,
                        location=mean + shift + 0.2 * position,
                        scale=1.0,
                    ),
                    circuit,
                )
            )
    return mixture


def circuit_of_separate_references(
    *, references: list[list[Continuous]]
) -> ProbabilisticCircuit:
    """
    :param references: The variables of every reference.
    :return: A mixture of two products with one factor per reference.
    """
    circuit = ProbabilisticCircuit()
    root = SumUnit(probabilistic_circuit=circuit)
    for shift, weight in [(0.0, 0.4), (0.7, 0.6)]:
        product = ProductUnit(probabilistic_circuit=circuit)
        root.add_subcircuit(subcircuit=product, log_weight=np.log(weight))
        for variables in references:
            product.add_subcircuit(
                subcircuit=mixture_over(
                    variables=variables, circuit=circuit, shift=shift
                )
            )
    return circuit


def circuit_of_entangled_references(
    *, references: list[list[Continuous]]
) -> ProbabilisticCircuit:
    """
    :param references: The variables of every reference.
    :return: A product with one factor per feature, each over that feature of every
        reference.
    """
    circuit = ProbabilisticCircuit()
    product = ProductUnit(probabilistic_circuit=circuit)
    for variables in zip(*references):
        product.add_subcircuit(
            subcircuit=mixture_over(variables=list(variables), circuit=circuit)
        )
    return circuit


def event_of_objects(*, variables: list[Continuous], number_of_objects: int) -> Event:
    """
    :param variables: The variables describing an object.
    :param number_of_objects: The number of objects.
    :return: The union of one small box per object.
    """
    return Event.from_simple_sets(
        *[
            SimpleEvent.from_data(
                {
                    variable: closed(index + position, index + position + 0.5)
                    for position, variable in enumerate(variables)
                }
            )
            for index in range(number_of_objects)
        ]
    )


def identified_event(*, simple_events: list[SimpleEvent]) -> Event:
    """
    :param simple_events: The features of objects.
    :return: The union of the features, each with the identifier of its object, which no
        circuit has a variable for.
    """
    identifier = Symbolic(
        name="identifier", domain=Set.from_iterable(iterable=range(len(simple_events)))
    )
    return Event.from_simple_sets(
        *(
            SimpleEvent.from_data({identifier: index, **dict(simple_event.items())})
            for index, simple_event in enumerate(simple_events)
        )
    )


def assert_is_truncation(
    *,
    truncated: GroundableCircuit,
    circuit: ProbabilisticCircuit,
    events: list[Event],
    log_probability: float,
) -> None:
    """
    Assert that a circuit is another one truncated to the intersection of events, on
    every event alone and on points inside and outside of them.

    :param truncated: The truncated circuit.
    :param circuit: The original circuit.
    :param events: The events, over disjoint sets of variables.
    :param log_probability: The reported log-probability of the intersection.
    """
    intersection = events[0].__deepcopy__()
    intersection.fill_missing_variables(variables=circuit.variables)
    for event in events[1:]:
        other = event.__deepcopy__()
        other.fill_missing_variables(variables=circuit.variables)
        intersection = intersection.intersection_with(other=other)
    probability = circuit.probability(event=intersection.__deepcopy__())
    assert np.exp(log_probability) == pytest.approx(probability)

    for simple_event in list(intersection.simple_sets)[::3]:
        box = simple_event.as_composite_set()
        assert truncated.probability(event=box.__deepcopy__()) == pytest.approx(
            circuit.probability(event=box) / probability
        )
        center = np.array(
            [
                [
                    simple_event[variable].simple_sets[0].center()
                    for variable in circuit.variables
                ]
            ]
        )
        assert truncated.likelihood(events=center) == pytest.approx(
            circuit.likelihood(events=center) / probability
        )
    outside = np.full((1, len(circuit.variables)), 50.0)
    assert truncated.likelihood(events=outside) == pytest.approx(0.0)


def node_count(*, circuit: GroundableCircuit) -> int:
    """
    :param circuit: A circuit in either representation.
    :return: The number of its nodes.
    """
    if isinstance(circuit, ProbabilisticCircuit):
        return len(circuit.nodes())
    return circuit.number_of_nodes


def truncate_to_every_event(
    *, circuit: GroundableCircuit, events: list[Event]
) -> tuple[GroundableCircuit, float]:
    """
    :param circuit: The circuit to truncate.
    :param events: The events to truncate to, one after another.
    :return: The truncated circuit and the log-probability of all events.
    """
    log_probability = 0.0
    for event in events:
        truncation = circuit.log_truncated(
            event=completed_event(event=event, circuit=circuit)
        )
        circuit = truncation.distribution
        log_probability += truncation.log_probability
    return circuit, log_probability


def completed_event(*, event: Event, circuit: GroundableCircuit) -> Event:
    """
    :param event: An event over some variables of the circuit.
    :param circuit: The circuit.
    :return: A copy of the event over all variables of the circuit.
    """
    result = event.__deepcopy__()
    result.fill_missing_variables(variables=circuit.variables)
    return result


def number_of_nodes_truncated_to_objects(
    *,
    convert_circuit: Callable[[ProbabilisticCircuit], GroundableCircuit],
    number_of_references: int,
) -> int:
    """
    :param convert_circuit: Gives the circuit in the representation under test.
    :param number_of_references: The number of references, each truncated to objects.
    :return: The size of the truncated circuit of separate references.
    """
    references = features_of_references(number_of_references=number_of_references)
    truncated, _ = truncate_to_every_event(
        circuit=convert_circuit(circuit_of_separate_references(references=references)),
        events=[
            event_of_objects(variables=variables, number_of_objects=4)
            for variables in references
        ],
    )
    return node_count(circuit=truncated)


# %% exactness


@pytest.mark.parametrize(
    "build_circuit", [circuit_of_separate_references, circuit_of_entangled_references]
)
@pytest.mark.parametrize("number_of_references", [1, 2, 3])
def test_truncating_to_the_objects_of_every_reference_is_exact(
    convert_circuit, build_circuit, number_of_references
):
    references = features_of_references(number_of_references=number_of_references)
    circuit = build_circuit(references=references)
    events = [
        event_of_objects(variables=variables, number_of_objects=3)
        for variables in references
    ]
    truncated, log_probability = truncate_to_every_event(
        circuit=convert_circuit(circuit), events=events
    )
    assert_is_truncation(
        truncated=truncated,
        circuit=circuit,
        events=events,
        log_probability=log_probability,
    )


@pytest.mark.parametrize("features_per_reference", [1, 2])
def test_an_identifier_the_circuit_does_not_model_is_ignored(
    convert_circuit, features_per_reference
):
    [variables] = features_of_references(
        number_of_references=1, features_per_reference=features_per_reference
    )
    circuit = circuit_of_separate_references(references=[variables])
    objects = event_of_objects(variables=variables, number_of_objects=3)
    truncation = convert_circuit(circuit).log_truncated(
        event=identified_event(simple_events=list(objects.simple_sets))
    )
    assert_is_truncation(
        truncated=truncation.distribution,
        circuit=circuit,
        events=[objects],
        log_probability=truncation.log_probability,
    )


def test_objects_that_differ_only_in_an_identifier_are_one_event(convert_circuit):
    [variables] = features_of_references(number_of_references=1)
    circuit = circuit_of_separate_references(references=[variables])
    objects = event_of_objects(variables=variables, number_of_objects=2)
    [first, second] = objects.simple_sets
    truncation = convert_circuit(circuit).log_truncated(
        event=identified_event(simple_events=[first, second, second])
    )
    assert_is_truncation(
        truncated=truncation.distribution,
        circuit=circuit,
        events=[objects],
        log_probability=truncation.log_probability,
    )


def test_an_object_the_circuit_excludes_has_no_share(convert_circuit):
    [variables] = features_of_references(number_of_references=1)
    circuit = circuit_of_separate_references(references=[variables])
    first, second = (
        SimpleEvent.from_data(
            {variable: closed(value, value + 1.0) for variable in variables}
        ).as_composite_set()
        for value in (0.0, 1000.0)
    )
    truncation = convert_circuit(circuit).log_truncated(event=first | second)
    assert truncation.log_probability == pytest.approx(
        circuit.log_truncated(event=first).log_probability
    )
    assert truncation.distribution.probability(event=first) == pytest.approx(1.0)


def test_only_excluded_objects_are_impossible(convert_circuit):
    [variables] = features_of_references(number_of_references=1)
    circuit = convert_circuit(circuit_of_separate_references(references=[variables]))
    first, second = (
        SimpleEvent.from_data(
            {variable: closed(value, value + 1.0) for variable in variables}
        ).as_composite_set()
        for value in (1000.0, 2000.0)
    )
    truncation = circuit.log_truncated(event=first | second)
    assert truncation.distribution is None
    assert truncation.log_probability == -np.inf


# %% events over some of the variables


@pytest.mark.parametrize("number_of_objects", [1, 3])
def test_variables_an_event_leaves_out_are_unconstrained(
    convert_circuit, number_of_objects
):
    """
    Leaving a variable out is the same as allowing all of its values.
    """
    references = features_of_references(number_of_references=2)
    circuit = circuit_of_separate_references(references=references)
    event = event_of_objects(
        variables=references[0], number_of_objects=number_of_objects
    )
    complete_event = event.fill_missing_variables_pure(variables=circuit.variables)
    converted = convert_circuit(circuit)
    partial, complete = [
        converted.log_truncated(event=truncating_event, singleton_allowed=True)
        for truncating_event in (event, complete_event)
    ]
    assert partial.log_probability == pytest.approx(complete.log_probability)
    points = complete.distribution.sample(number_of_samples=20)
    np.testing.assert_allclose(
        partial.distribution.log_likelihood(events=points),
        complete.distribution.log_likelihood(events=points),
    )


def test_an_event_over_no_variable_of_the_circuit_is_certain(convert_circuit):
    circuit = circuit_of_separate_references(
        references=features_of_references(number_of_references=1)
    )
    event = SimpleEvent.from_data({Continuous(name="other"): closed(0.0, 1.0)})
    truncation = convert_circuit(circuit).log_truncated(event=event.as_composite_set())
    assert truncation.log_probability == pytest.approx(0.0)


# %% copies conditioned on a point


def test_a_conditioned_copy_is_the_conditioned_circuit(convert_circuit):
    references = features_of_references(number_of_references=2)
    circuit = convert_circuit(circuit_of_separate_references(references=references))
    points = circuit.sample(number_of_samples=5)
    likelihoods = circuit.log_likelihood(events=points)
    point = {references[0][0]: 0.5}
    copy_of_circuit = circuit.conditioned_on_point(point=point)
    np.testing.assert_allclose(circuit.log_likelihood(events=points), likelihoods)
    circuit.condition_on_point_in_place(point=point)
    points = circuit.sample(number_of_samples=5)
    np.testing.assert_allclose(
        copy_of_circuit.log_likelihood(events=points),
        circuit.log_likelihood(events=points),
    )


# %% values allowed by any of the events


def test_the_union_over_a_variable_holds_the_values_of_every_event():
    """
    Values that overlap are merged, and values of a set are collected.
    """
    height = Continuous(name="height")
    color = Symbolic(name="color", domain=Set.from_iterable(iterable=["r", "g", "b"]))
    events = DisjointSimpleEvents(
        simple_events=[
            SimpleEvent.from_data({height: closed(0.0, 2.0), color: "r"}),
            SimpleEvent.from_data({height: closed(1.0, 3.0), color: "g"}),
            SimpleEvent.from_data({height: singleton(5.0), color: "g"}),
        ]
    )
    assert events.allowed_values(variable=height) == closed(0.0, 3.0) | singleton(5.0)
    assert events.allowed_values(variable=color) == color.make_value(value=("r", "g"))


# %% size


def test_separate_references_add_up_in_size(convert_circuit):
    sizes = [
        number_of_nodes_truncated_to_objects(
            convert_circuit=convert_circuit, number_of_references=number_of_references
        )
        for number_of_references in (2, 3, 4)
    ]
    assert sizes[2] - sizes[1] == sizes[1] - sizes[0]


def test_the_part_of_the_circuit_the_objects_do_not_describe_is_not_copied(
    convert_circuit,
):
    described, *others = features_of_references(number_of_references=4)
    event = event_of_objects(variables=described, number_of_objects=5)
    growths = []
    for references in ([described, others[0]], [described, *others]):
        circuit = convert_circuit(circuit_of_separate_references(references=references))
        truncated = circuit.log_truncated(
            event=completed_event(event=event, circuit=circuit)
        ).distribution
        growths.append(node_count(circuit=truncated) - node_count(circuit=circuit))
    assert growths[0] == growths[1]
