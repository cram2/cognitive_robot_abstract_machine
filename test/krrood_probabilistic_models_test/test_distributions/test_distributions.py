"""
Tests of the integer, symbolic and Dirac delta distributions.
"""

from __future__ import annotations

import json
from enum import IntEnum

import numpy as np
import plotly.graph_objects as go
import pytest
from krrood.random_events.interval import closed, open, open_closed, singleton
from krrood.random_events.product_algebra import SimpleEvent, VariableMap
from krrood.random_events.set import Set, SetElement
from krrood.random_events.variable import Integer, Symbolic

from krrood.adapters.json_serializer import from_json, to_json
from krrood.probabilistic_models.distributions.distributions import (
    DiracDeltaDistribution,
    IntegerDistribution,
    SymbolicDistribution,
    UnivariateDistribution,
)
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    ProbabilisticCircuit,
    leaf,
)
from krrood.probabilistic_models.utils import (
    MissingDict,
    event_compatible_for_truncation_with_singletons,
)


class Letter(IntEnum):
    """
    The categories of a symbolic variable.
    """

    A = 0
    B = 1
    C = 2


# %% fixtures


@pytest.fixture
def integer_variable() -> Integer:
    """
    An integer variable.
    """
    return Integer(name="x")


@pytest.fixture
def letter_variable() -> Symbolic:
    """
    A symbolic variable over :class:`Letter`.
    """
    return Symbolic(name="x", domain=Set.from_iterable(iterable=Letter))


@pytest.fixture
def integer_distribution(integer_variable) -> IntegerDistribution:
    """
    A distribution over the integers 1, 2 and 4.
    """
    probabilities = MissingDict(float, {1: 4 / 20, 2: 5 / 20, 4: 11 / 20})
    return IntegerDistribution(variable=integer_variable, probabilities=probabilities)


@pytest.fixture
def letter_distribution(letter_variable) -> SymbolicDistribution:
    """
    A distribution over :class:`Letter` that never takes :attr:`Letter.C`.
    """
    element_indices = letter_variable.domain.element_indices
    probabilities = MissingDict(
        float, {element_indices[Letter.A]: 7 / 20, element_indices[Letter.B]: 13 / 20}
    )
    return SymbolicDistribution(variable=letter_variable, probabilities=probabilities)


@pytest.fixture
def dirac_delta(x) -> DiracDeltaDistribution:
    """
    A Dirac delta at zero with a density cap of two.
    """
    return DiracDeltaDistribution(variable=x, location=0, density_cap=2)


# %% every distribution


@pytest.mark.parametrize(
    "distribution_fixture, values",
    [
        ("integer_distribution", [1, 3, 4]),
        (
            "letter_distribution",
            [Letter.A, Letter.C, Set.from_iterable(iterable=[Letter.A, Letter.B])],
        ),
        ("dirac_delta", [0, 1]),
    ],
)
def test_the_likelihood_of_a_value_is_that_of_conditioning_on_it(
    distribution_fixture, values, request
):
    distribution: UnivariateDistribution = request.getfixturevalue(distribution_fixture)
    for value in values:
        conditioning = distribution.log_conditional(
            point={distribution.variable: value}
        )
        assert distribution.log_likelihood_of_value(value=value) == pytest.approx(
            conditioning.log_likelihood
        )


@pytest.mark.parametrize(
    "distribution_fixture",
    ["integer_distribution", "letter_distribution", "dirac_delta"],
)
def test_samples_lie_in_the_support(distribution_fixture, request):
    distribution: UnivariateDistribution = request.getfixturevalue(distribution_fixture)
    samples = distribution.sample(number_of_samples=100)
    assert np.all(distribution.likelihood(events=samples) > 0)


@pytest.mark.parametrize(
    "distribution_fixture",
    ["integer_distribution", "letter_distribution", "dirac_delta"],
)
def test_plot_builds_a_figure(distribution_fixture, request):
    distribution: UnivariateDistribution = request.getfixturevalue(distribution_fixture)
    figure = go.Figure(distribution.plot(), distribution.plotly_layout())
    assert len(figure.data) > 0


@pytest.mark.parametrize(
    "distribution_fixture", ["integer_distribution", "dirac_delta"]
)
def test_serialization_round_trip(distribution_fixture, request):
    distribution: UnivariateDistribution = request.getfixturevalue(distribution_fixture)
    deserialized = from_json(to_json(distribution))
    assert isinstance(deserialized, type(distribution))
    assert deserialized == distribution


# %% integer distribution


def test_integer_likelihood(integer_distribution):
    likelihood = integer_distribution.likelihood(events=np.array([[1], [2], [3], [4]]))
    assert likelihood == pytest.approx([4 / 20, 5 / 20, 0, 11 / 20])


def test_integer_probability(integer_distribution, integer_variable):
    event = SimpleEvent.from_data({integer_variable: closed(1, 3)}).as_composite_set()
    assert integer_distribution.probability(event=event) == pytest.approx(9 / 20)


def test_integer_mode(integer_distribution, integer_variable):
    mode = integer_distribution.mode()
    assert mode.likelihood == pytest.approx(11 / 20)
    assert (
        mode.event
        == SimpleEvent.from_data({integer_variable: singleton(4)}).as_composite_set()
    )


def test_integer_truncation(integer_distribution, integer_variable):
    event = SimpleEvent.from_data(
        {integer_variable: closed(0, 1) | closed(3, 4)}
    ).as_composite_set()
    truncation = integer_distribution.truncated(event=event)
    assert truncation.probability == pytest.approx(15 / 20)
    assert truncation.distribution.probabilities[1] == pytest.approx(4 / 15)
    assert truncation.distribution.probabilities[4] == pytest.approx(11 / 15)


def test_integer_truncation_to_an_impossible_event(
    integer_distribution, integer_variable
):
    event = SimpleEvent.from_data({integer_variable: open(0, 1)}).as_composite_set()
    truncation = integer_distribution.truncated(event=event)
    assert truncation.distribution is None
    assert truncation.probability == 0


def test_integer_truncation_to_a_singleton(integer_variable):
    distribution = IntegerDistribution(
        variable=integer_variable, probabilities=MissingDict(float, {1: 0.3, 2: 0.7})
    )
    event = SimpleEvent.from_data({integer_variable: singleton(1)}).as_composite_set()
    truncation = distribution.truncated(event=event, singleton_allowed=True)
    assert isinstance(truncation.distribution, IntegerDistribution)
    assert truncation.distribution.probabilities[1] == 1.0
    assert truncation.probability == pytest.approx(0.3)


def test_integer_fit(integer_distribution):
    """
    Fitted to data, an integer distribution has the frequency of every value as its
    probability.
    """
    integer_distribution.fit(data=[1, 2, 2, 2])
    assert integer_distribution.probabilities[1] == 1 / 4
    assert integer_distribution.probabilities[2] == 3 / 4


def test_integer_likelihood_of_minus_one(integer_variable):
    """
    The likelihood of -1 is its probability, although Python hashes -1 as -2.
    """
    probabilities = MissingDict(float, {-2: 0.1, -1: 0.3, 0: 0.6})
    distribution = IntegerDistribution(
        variable=integer_variable, probabilities=probabilities
    )
    likelihood = distribution.likelihood(events=np.array([[-2], [-1], [0]]))
    assert likelihood == pytest.approx(
        [probabilities[-2], probabilities[-1], probabilities[0]]
    )


def test_integer_fit_of_minus_one(integer_distribution):
    """
    Fitted on data holding -1, the distribution keeps the frequency of -1 at -1.
    """
    integer_distribution.fit(data=np.array([-2, -1, -1, 0]))
    assert dict(integer_distribution.probabilities) == {-2: 1 / 4, -1: 2 / 4, 0: 1 / 4}


def test_integer_support(integer_distribution):
    assert integer_distribution.univariate_support == (
        singleton(1) | singleton(2) | singleton(4)
    )


def test_integer_support_without_probabilities_is_empty(integer_variable):
    distribution = IntegerDistribution(
        variable=integer_variable, probabilities=MissingDict(float)
    )
    assert distribution.univariate_support.is_empty()


def test_integer_cumulative_distribution_function(integer_distribution):
    cdf = integer_distribution.cumulative_distribution_function(
        events=np.array([[0], [1], [2], [3], [4]])
    )
    assert cdf == pytest.approx([0, 4 / 20, 9 / 20, 9 / 20, 1])


# %% symbolic distribution


def test_symbolic_category_unseen_before_serialization_has_no_probability_after_it(
    letter_distribution,
):
    """
    A distribution read back from JSON text keeps giving the values it never saw a
    probability of zero, as the distribution it was written from does.
    """
    deserialized = from_json(json.loads(json.dumps(to_json(letter_distribution))))
    letter_c = deserialized.variable.domain.element_indices[Letter.C]
    assert deserialized.probabilities[letter_c] == 0.0


def test_symbolic_mode(letter_distribution, letter_variable):
    mode = letter_distribution.mode()
    assert mode.likelihood == pytest.approx(13 / 20)
    assert (
        mode.event
        == SimpleEvent.from_data({letter_variable: Letter.B}).as_composite_set()
    )


def test_symbolic_probability(letter_distribution, letter_variable):
    event = SimpleEvent.from_data(
        {letter_variable: (Letter.A, Letter.C)}
    ).as_composite_set()
    assert letter_distribution.probability(event=event) == pytest.approx(7 / 20)


def test_symbolic_support(letter_distribution, letter_variable):
    all_elements = letter_variable.domain.simple_sets[0].all_elements
    assert letter_distribution.univariate_support == Set.from_simple_sets(
        SetElement.from_data(element=Letter.A, all_elements=all_elements),
        SetElement.from_data(element=Letter.B, all_elements=all_elements),
    )


def test_symbolic_fit(letter_distribution, letter_variable):
    element_indices = letter_variable.domain.element_indices
    letter_distribution.fit(
        data=np.array(
            [
                element_indices[letter]
                for letter in (Letter.A, Letter.B, Letter.B, Letter.B)
            ]
        )
    )
    a = SimpleEvent.from_data({letter_variable: Letter.A}).as_composite_set()
    b = SimpleEvent.from_data({letter_variable: Letter.B}).as_composite_set()
    assert letter_distribution.probability(event=a) == 1 / 4
    assert letter_distribution.probability(event=b) == 3 / 4


def test_symbolic_truncation_to_a_singleton():
    variable = Symbolic(name="x", domain=Set.from_iterable(iterable=["a", "b"]))
    distribution = SymbolicDistribution(
        variable=variable,
        probabilities=MissingDict(float, {0: 0.4, 1: 0.6}),
    )
    event = SimpleEvent.from_data({variable: "a"}).as_composite_set()
    truncation = distribution.truncated(event=event, singleton_allowed=True)
    assert isinstance(truncation.distribution, SymbolicDistribution)
    assert truncation.probability == pytest.approx(0.4)


# %% elements with equal hashes


@pytest.fixture
def equal_hashes_variable() -> Symbolic:
    """
    A symbolic variable over -1 and -2, which have the same :func:`hash`.
    """
    return Symbolic(name="x", domain=Set.from_iterable(iterable=(-1, -2)))


@pytest.fixture
def equal_hashes_distribution(equal_hashes_variable) -> SymbolicDistribution:
    """
    A distribution taking -1 with probability 0.3 and -2 with probability 0.7.
    """
    return SymbolicDistribution(
        variable=equal_hashes_variable,
        probabilities=MissingDict(float, {0: 0.3, 1: 0.7}),
    )


def test_elements_with_equal_hashes_keep_their_own_probability(
    equal_hashes_distribution, equal_hashes_variable
):
    event = SimpleEvent.from_data({equal_hashes_variable: -1}).as_composite_set()
    assert equal_hashes_distribution.probability(event=event) == pytest.approx(0.3)


def test_elements_with_equal_hashes_keep_their_own_likelihood(
    equal_hashes_distribution,
):
    log_likelihood = equal_hashes_distribution.log_likelihood(
        events=np.array([[0], [1]])
    )
    assert np.exp(log_likelihood) == pytest.approx([0.3, 0.7])


def test_the_mode_of_elements_with_equal_hashes_is_the_likelier_one(
    equal_hashes_distribution, equal_hashes_variable
):
    assert (
        equal_hashes_distribution.mode().event
        == SimpleEvent.from_data({equal_hashes_variable: -2}).as_composite_set()
    )


# %% a domain holding None


@pytest.fixture
def none_holding_variable() -> Symbolic:
    """
    A symbolic variable whose domain holds ``None`` next to two letters.
    """
    return Symbolic(name="x", domain=Set.from_iterable(iterable=(None, "a", "b")))


@pytest.fixture
def none_holding_distribution(none_holding_variable) -> SymbolicDistribution:
    """
    A distribution taking ``None`` with probability 0.6 and ``"a"`` with 0.4.
    """
    return SymbolicDistribution.from_probabilities_of_elements(
        variable=none_holding_variable, probabilities={None: 0.6, "a": 0.4}
    )


def test_the_support_holds_none_when_it_is_likely(
    none_holding_distribution, none_holding_variable
):
    assert none_holding_distribution.univariate_support == (
        none_holding_variable.make_value(value=[None, "a"])
    )


def test_the_mode_is_none_when_it_is_likeliest(
    none_holding_distribution, none_holding_variable
):
    assert (
        none_holding_distribution.mode().event
        == SimpleEvent.from_data({none_holding_variable: None}).as_composite_set()
    )


def test_none_is_plotted_with_its_probability(none_holding_distribution):
    assert none_holding_distribution.probabilities_for_plotting()[str(None)] == (
        pytest.approx(0.6)
    )


# %% events over a variable of the same name with another domain


@pytest.fixture
def blue_or_green() -> SymbolicDistribution:
    """
    A distribution over the colours blue and green, fitted where red never occurred.
    """
    colour = Symbolic(
        name="colour", domain=Set.from_iterable(iterable=("blue", "green"))
    )
    return SymbolicDistribution.from_probabilities_of_elements(
        variable=colour, probabilities={"blue": 0.25, "green": 0.75}
    )


@pytest.fixture
def every_colour() -> Symbolic:
    """
    The variable of :func:`blue_or_green` over red as well.
    """
    return Symbolic(
        name="colour", domain=Set.from_iterable(iterable=("red", "green", "blue"))
    )


def test_an_event_over_more_elements_has_the_probability_of_its_elements(
    blue_or_green, every_colour
):
    event = SimpleEvent.from_data({every_colour: ("red", "green")}).as_composite_set()
    assert blue_or_green.probability(event=event) == pytest.approx(0.75)


def test_a_truncation_by_an_event_over_more_elements_keeps_its_elements(
    blue_or_green, every_colour
):
    event = SimpleEvent.from_data({every_colour: ("red", "green")}).as_composite_set()
    truncation = blue_or_green.log_truncated(event=event)
    assert truncation.log_probability == pytest.approx(np.log(0.75))
    assert dict(truncation.distribution.probabilities) == {
        blue_or_green.variable.domain.element_indices["green"]: 1.0
    }


def test_a_uniform_distribution_over_more_elements_spreads_over_those_of_the_domain(
    blue_or_green, every_colour
):
    uniform = SymbolicDistribution.uniform_over_values(
        variable=blue_or_green.variable, values=every_colour.domain
    )
    assert dict(uniform.probabilities) == {
        blue_or_green.variable.domain.element_indices["blue"]: 0.5,
        blue_or_green.variable.domain.element_indices["green"]: 0.5,
    }


# %% Dirac delta distribution


def test_dirac_delta_likelihood(dirac_delta):
    assert list(dirac_delta.likelihood(events=np.array([[0], [1]]))) == [2, 0]


def test_dirac_delta_cumulative_distribution_function(dirac_delta):
    cdf = dirac_delta.cumulative_distribution_function(
        events=np.array([[-1], [0], [1]])
    )
    assert list(cdf) == [0, 1, 1]


def test_dirac_delta_probability_of_an_event_holding_the_location(dirac_delta, x):
    event = SimpleEvent.from_data({x: closed(0, 1) | closed(1.5, 2)}).as_composite_set()
    assert dirac_delta.probability(event=event) == 1


def test_dirac_delta_probability_of_an_event_beside_the_location(dirac_delta, x):
    event = SimpleEvent.from_data(
        {x: open_closed(dirac_delta.tolerance, 1)}
    ).as_composite_set()
    assert dirac_delta.probability(event=event) == 0.0


def test_dirac_delta_truncation_to_an_event_holding_the_location(dirac_delta, x):
    event = SimpleEvent.from_data({x: closed(-1, 2)}).as_composite_set()
    truncation = dirac_delta.truncated(event=event)
    assert truncation.distribution == dirac_delta
    assert truncation.probability == 1


def test_dirac_delta_truncation_to_an_impossible_event(dirac_delta, x):
    event = SimpleEvent.from_data({x: closed(1, 2)}).as_composite_set()
    truncation = dirac_delta.truncated(event=event)
    assert truncation.distribution is None
    assert truncation.probability == 0


def test_dirac_delta_truncation_to_its_own_support_keeps_the_distribution(x):
    """
    Truncating a Dirac delta to its own support, at a location that is no short binary
    fraction, keeps the distribution.
    """
    distribution = DiracDeltaDistribution(variable=x, location=3.427709925174713)
    support = SimpleEvent.from_data(
        {x: distribution.univariate_support}
    ).as_composite_set()
    assert distribution.probability(event=support) == 1.0
    truncation = distribution.truncated(event=support)
    assert truncation.distribution == distribution
    assert truncation.probability == 1.0


def test_dirac_delta_truncation_to_a_singleton(x):
    distribution = DiracDeltaDistribution(variable=x, location=1.0, density_cap=2.0)

    at_location = SimpleEvent.from_data({x: singleton(1.0)}).as_composite_set()
    truncation = distribution.truncated(event=at_location)
    assert truncation.distribution == distribution
    assert truncation.probability == pytest.approx(1.0)

    elsewhere = SimpleEvent.from_data({x: singleton(0.0)}).as_composite_set()
    truncation = distribution.truncated(event=elsewhere, singleton_allowed=True)
    assert truncation.distribution is None
    assert truncation.probability == 0.0


def test_dirac_delta_mode(dirac_delta):
    log_mode = dirac_delta.univariate_log_mode()
    assert log_mode.assignment == singleton(0)
    assert log_mode.log_likelihood == np.log(2)


def test_dirac_delta_samples_are_its_location(dirac_delta):
    assert np.all(
        dirac_delta.likelihood(events=dirac_delta.sample(number_of_samples=100)) == 2
    )


def test_dirac_delta_moments(dirac_delta, x):
    expectation = dirac_delta.expectation(variables=[x])
    assert expectation[x] == 0
    assert dirac_delta.variance(variables=[x])[x] == 0
    assert dirac_delta.moment(order=VariableMap({x: 3}), center=expectation)[x] == 0


def test_dirac_delta_scaling_multiplies_the_location(x):
    """
    Scaled, a Dirac delta keeps its mass at the scaled location.
    """
    location, factor = 2.0, 3.0
    distribution = DiracDeltaDistribution(variable=x, location=location)
    distribution.apply_scaling(scaling={x: factor})
    assert distribution.location == location * factor


# %% events compatible with truncation to singletons


def test_an_event_of_singletons_is_compatible_with_truncation(x):
    event = SimpleEvent.from_data(
        {x: singleton(1.0) | singleton(2.0)}
    ).as_composite_set()
    assert event_compatible_for_truncation_with_singletons(event)


def test_an_event_mixing_singletons_and_intervals_is_incompatible_with_truncation(x):
    event = SimpleEvent.from_data(
        {x: singleton(3.0) | closed(0.0, 2.0)}
    ).as_composite_set()
    assert not event_compatible_for_truncation_with_singletons(event)


def test_symbolic_variables_do_not_affect_compatibility_with_truncation(x):
    y = Symbolic(name="y", domain=Set.from_iterable(iterable=["a", "b"]))
    event = SimpleEvent.from_data(
        {x: singleton(1.0) | singleton(2.0), y: ("a", "b")}
    ).as_composite_set()
    assert event_compatible_for_truncation_with_singletons(event)


# %% truncating leaves over discrete variables


@pytest.mark.parametrize(
    "distribution, expected_log_probability",
    [
        (
            IntegerDistribution(
                variable=Integer(name="count"),
                probabilities=MissingDict(float, {0: 0.25, 1: 0.25, 2: 0.5}),
            ),
            np.log(0.75),
        ),
        (DiracDeltaDistribution(variable=Integer(name="count"), location=1), 0.0),
    ],
)
def test_a_leaf_over_an_integer_truncates_like_its_distribution(
    distribution, expected_log_probability
):
    event = SimpleEvent.from_data({distribution.variable: closed(1, 2)})
    truncation = distribution.log_truncated(event=event.as_composite_set())
    circuit = ProbabilisticCircuit()
    unit = leaf(distribution, circuit)
    unit.log_truncated_of_simple_events_in_place(events=[event])
    assert unit.result_of_current_query == pytest.approx(expected_log_probability)
    assert truncation.log_probability == pytest.approx(expected_log_probability)
    assert unit.distribution == truncation.distribution
