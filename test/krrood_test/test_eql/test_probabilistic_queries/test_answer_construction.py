"""
Building the answers of a probabilistic backend from model samples.
"""

import enum
from dataclasses import dataclass

import numpy as np
import pytest

from krrood.probabilistic_models.distributions.distributions import (
    IntegerDistribution,
    SymbolicDistribution,
)
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    ProbabilisticCircuit,
    ProductUnit,
    leaf,
)
from krrood.probabilistic_models.utils import MissingDict

from krrood.parametrization.probabilistic_backend import ProbabilisticBackend
from krrood.entity_query_language.factories import a
from krrood.entity_query_language.query.match import (
    AbstractMatchExpression,
    AttributeMatch,
)
from krrood.parametrization.exceptions import AmbiguousVariableName
from krrood.parametrization.model_registries import DictRegistry
from krrood.parametrization.parameterizer import UnderspecifiedParameters


class Color(enum.Enum):
    """
    Colors with string values, whose hashes are too large for a float to hold exactly.
    """

    RED = "red"
    BLUE = "blue"


class LargeNumber(enum.IntEnum):
    """
    Members whose hashes a float cannot tell apart.
    """

    FIRST = 2**53
    SECOND = 2**53 + 1


@dataclass(kw_only=True)
class Counter:
    number: LargeNumber


@dataclass(kw_only=True)
class Die:
    face: int
    color: Color


def die_query():
    return a(Die)(face=..., color=...)


def backend_of_dice() -> ProbabilisticBackend:
    """
    :return: A backend whose model gives the faces 1 and 6 and both colors, built over
        the variables the backend creates for :func:`die_query`.
    """
    variables = UnderspecifiedParameters(statement=die_query()).variables
    face, color = variables["Die.face"], variables["Die.color"]
    circuit = ProbabilisticCircuit()
    root = ProductUnit(probabilistic_circuit=circuit)
    root.add_subcircuit(
        subcircuit=leaf(
            IntegerDistribution(
                variable=face, probabilities=MissingDict(float, {1: 0.5, 6: 0.5})
            ),
            circuit,
        )
    )
    root.add_subcircuit(
        subcircuit=leaf(
            SymbolicDistribution(
                variable=color,
                probabilities=MissingDict(
                    float,
                    {
                        color.domain.element_indices[Color.RED]: 0.5,
                        color.domain.element_indices[Color.BLUE]: 0.5,
                    },
                ),
            ),
            circuit,
        )
    )
    return ProbabilisticBackend(model_registry=DictRegistry(models={Die: circuit}))


def test_integer_attributes_are_answered_as_integers():
    dice = list(die_query().evaluate(backend=backend_of_dice()))
    assert {die.face for die in dice} <= {1, 6}
    assert all(type(die.face) is int for die in dice)


def test_symbolic_attributes_are_answered_as_domain_elements():
    dice = list(die_query().evaluate(backend=backend_of_dice()))
    assert all(isinstance(die.color, Color) for die in dice)


def number_of_match_walks_for(amount: int, monkeypatch) -> int:
    """
    :param amount: How many dice to ask for.
    :return: How often the attribute matches of the query were walked to answer it.
    """
    walks = []
    original = AbstractMatchExpression._matches_with_variables_

    def counted(self):
        walks.append(self)
        return original.fget(self)

    backend = backend_of_dice()
    query = die_query()
    query.limit(n=amount)
    monkeypatch.setattr(
        AbstractMatchExpression, "_matches_with_variables_", property(counted)
    )
    dice = list(query.evaluate(backend=backend))
    monkeypatch.undo()
    assert len(dice) == amount
    return len(walks)


def test_the_attributes_are_looked_up_once_per_query(monkeypatch):
    assert number_of_match_walks_for(5, monkeypatch) == number_of_match_walks_for(
        200, monkeypatch
    )


def test_a_variable_named_like_several_attributes_is_refused(monkeypatch):
    """
    The attributes of a query have distinct names, so two of them are given the same
    name here.
    """
    parameters = UnderspecifiedParameters(statement=die_query())
    variable = parameters.variables["Die.face"]
    monkeypatch.setattr(
        AttributeMatch, "name_from_variable_access_path", property(lambda _: "Die.face")
    )
    with pytest.raises(AmbiguousVariableName) as error:
        list(
            parameters.bindings_from_model_samples(
                variables=[variable], samples=np.array([[1.0]])
            )
        )
    assert error.value.variable is variable
    assert len(error.value.attribute_matches) == 2


def test_domain_elements_whose_hashes_a_float_rounds_alike_are_answered_apart():
    query = a(Counter)(number=...)
    query.limit(n=10)
    number = UnderspecifiedParameters(statement=query).variables["Counter.number"]
    circuit = ProbabilisticCircuit()
    leaf(
        SymbolicDistribution(
            variable=number,
            probabilities=MissingDict(
                float, {number.domain.element_indices[LargeNumber.SECOND]: 1.0}
            ),
        ),
        circuit,
    )
    backend = ProbabilisticBackend(
        model_registry=DictRegistry(models={Counter: circuit})
    )
    counters = list(query.evaluate(backend=backend))
    assert {counter.number for counter in counters} == {LargeNumber.SECOND}
