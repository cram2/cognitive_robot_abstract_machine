"""
Relations a query leaves open with ``...``, weighed into a distribution over the
structures the class circuit of the relational circuit gives a probability.
"""

from __future__ import annotations


import numpy as np
import pytest

from krrood.entity_query_language.factories import a
from krrood.entity_query_language.query.match import Match
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.exceptions import (
    NoPossibleStructureError,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.exceptions import (
    OpenRelationNotGroundableError,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.open_structure_limits import (
    OpenStructureLimits,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.relational_probabilistic_circuit import (
    RelationalProbabilisticCircuit,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.distributions import (
    CircuitStructureDistribution,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.grounding import (
    StructureGrounding,
)

from .class_circuit_structures import ClassCircuitStructures

from ..dataset.ordered_and_unordered_parts import (
    Dessert,
    Flower,
    Herb,
    Kitchen,
    MainCourse,
    Menu,
    Plate,
    Starter,
)

# %% fixtures


@pytest.fixture
def kitchen() -> Kitchen:
    return Kitchen()


@pytest.fixture
def plates(kitchen: Kitchen) -> list[Plate]:
    return kitchen.plates(count=30, seed=0)


@pytest.fixture
def plate_circuit(plates: list[Plate]) -> RelationalProbabilisticCircuit:
    return RelationalProbabilisticCircuit().fit(instances=plates)


@pytest.fixture
def menu_circuit(kitchen: Kitchen) -> RelationalProbabilisticCircuit:
    return RelationalProbabilisticCircuit().fit(
        instances=kitchen.menus(count=40, seed=0)
    )


@pytest.fixture
def plate_structures(plate_circuit):
    return StructureGrounding(relational_circuit=plate_circuit).ground(query=a(Plate)())


@pytest.fixture
def menu_structures(menu_circuit):
    return StructureGrounding(relational_circuit=menu_circuit).ground(query=a(Menu)())


def part_classes(structure: Match, *, relation_name: str) -> list[type]:
    """
    :return: The class of every part the structure gives the relation, in order.
    """
    return [part._type_ for part in structure._kwargs_[relation_name]]


def queries(structures: CircuitStructureDistribution) -> list[Match]:
    """
    :return: The query of every structure of the distribution, most probable first.
    """
    return [structure.query for structure in structures.most_probable_structures()]


def probabilities(
    structures: CircuitStructureDistribution, *, relation_name: str
) -> dict[tuple[type, ...], float]:
    """
    :return: The probability of every structure of the distribution, keyed by the
        classes of the parts of the relation.
    """
    return {
        tuple(structure.part_classes[relation_name]): float(
            np.exp(structure.log_weight)
        )
        for structure in structures.most_probable_structures()
    }


def expected_probabilities(
    circuit: RelationalProbabilisticCircuit,
    structures: CircuitStructureDistribution,
    *,
    relation_name: str,
) -> dict[tuple[type, ...], float]:
    """
    :return: The probability the class circuit gives every structure of the
        distribution, given that one of them holds.
    """
    sequences = list(probabilities(structures, relation_name=relation_name))
    expected = ClassCircuitStructures(circuit=circuit).probabilities(
        structures=[{relation_name: list(sequence)} for sequence in sequences]
    )
    return dict(zip(sequences, expected))


# %% a set relation left open


def test_an_open_set_relation_allows_the_counts_of_the_training_instances(
    plate_structures, plates
):
    seen_counts = {
        (
            sum(isinstance(garnish, Herb) for garnish in plate.garnishes),
            sum(isinstance(garnish, Flower) for garnish in plate.garnishes),
        )
        for plate in plates
    }
    structure_counts = {
        (
            part_classes(structure, relation_name="garnishes").count(Herb),
            part_classes(structure, relation_name="garnishes").count(Flower),
        )
        for structure in queries(plate_structures)
    }
    assert structure_counts == seen_counts


def test_the_structures_of_an_open_relation_weigh_by_the_class_circuit(
    plate_structures, plate_circuit
):
    assert probabilities(plate_structures, relation_name="garnishes") == pytest.approx(
        expected_probabilities(
            plate_circuit, plate_structures, relation_name="garnishes"
        )
    )


def test_the_limits_keep_the_structures_of_an_allowed_number_of_parts(
    plate_circuit, plate_structures
):
    structures = StructureGrounding(
        relational_circuit=plate_circuit,
        open_structure_limits=OpenStructureLimits(
            minimum_number_of_parts=1, maximum_number_of_parts=1
        ),
    ).ground(query=a(Plate)())
    assert {
        tuple(part_classes(structure, relation_name="garnishes"))
        for structure in queries(structures)
    } == {
        tuple(part_classes(structure, relation_name="garnishes"))
        for structure in queries(plate_structures)
        if len(part_classes(structure, relation_name="garnishes")) == 1
    }


def test_the_parts_of_an_open_relation_state_no_fields(plate_structures):
    flower = next(
        part
        for structure in queries(plate_structures)
        for part in structure._kwargs_["garnishes"]
        if part._type_ is Flower
    )
    assert flower._kwargs_ == {}


# %% a list relation left open


def test_an_open_list_relation_allows_the_orders_seen(menu_structures):
    assert {
        tuple(part_classes(structure, relation_name="courses"))
        for structure in queries(menu_structures)
    } == {
        (MainCourse,),
        (Starter, MainCourse),
        (MainCourse, Dessert),
        (Starter, MainCourse, Dessert),
    }


def test_the_orders_of_an_open_list_relation_weigh_by_the_class_circuit(
    menu_structures, menu_circuit
):
    assert probabilities(menu_structures, relation_name="courses") == pytest.approx(
        expected_probabilities(menu_circuit, menu_structures, relation_name="courses")
    )


def test_the_limits_keep_the_most_probable_orders_by_their_number(
    menu_circuit, menu_structures
):
    limits = OpenStructureLimits(maximum_number_of_structures=2)
    structures = StructureGrounding(relational_circuit=menu_circuit).ground(
        query=a(Menu)()
    )
    assert [
        structure.part_classes["courses"]
        for structure in structures.most_probable_structures(limits=limits)
    ] == [
        structure.part_classes["courses"]
        for structure in menu_structures.most_probable_structures()
    ][:2]


def test_the_limits_keep_the_structures_of_the_highest_weights():
    limits = OpenStructureLimits(maximum_number_of_structures=2)
    log_weights = {"first": -2.0, "second": -1.0, "third": -3.0}
    assert limits.most_probable_structures(
        structures=log_weights, log_weight=log_weights.get
    ) == ["second", "first"]


def test_the_most_probable_orders_come_first(menu_structures):
    log_weights = [
        structure.log_weight for structure in menu_structures.most_probable_structures()
    ]
    assert log_weights == sorted(log_weights, reverse=True)


def test_the_limits_keep_the_orders_of_an_allowed_number_of_parts(
    menu_circuit, menu_structures
):
    structures = StructureGrounding(
        relational_circuit=menu_circuit,
        open_structure_limits=OpenStructureLimits(
            minimum_number_of_parts=2, maximum_number_of_parts=2
        ),
    ).ground(query=a(Menu)())
    assert set(probabilities(structures, relation_name="courses")) == {
        courses
        for courses in probabilities(menu_structures, relation_name="courses")
        if len(courses) == 2
    }


def test_no_order_is_possible_when_no_number_of_parts_is_allowed(menu_circuit):
    with pytest.raises(NoPossibleStructureError):
        StructureGrounding(
            relational_circuit=menu_circuit,
            open_structure_limits=OpenStructureLimits(
                minimum_number_of_parts=1, maximum_number_of_parts=0
            ),
        ).ground(query=a(Menu)())


# %% an open relation outside a structure grounding


def test_grounding_an_open_relation_into_one_circuit_raises(menu_circuit):
    query = a(Menu)()
    query.resolve()
    with pytest.raises(OpenRelationNotGroundableError):
        menu_circuit.ground(query=query)
