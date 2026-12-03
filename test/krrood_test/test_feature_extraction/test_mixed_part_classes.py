"""
Fitting and grounding relational circuits of relations whose parts are of several
concrete subclasses of the declared element type.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from krrood.adapters.json_serializer import from_json, to_json
from krrood.entity_query_language.factories import a
from krrood.entity_query_language.query.match import Match
from krrood.probabilistic_models.probabilistic_circuit.relational.exceptions import (
    SeveralPartClassesError,
    UnknownPartClassError,
)
from krrood.parametrization.feature_extraction.part_class_counts import (
    ExchangeableRelation,
    PartClassCount,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.relational_probabilistic_circuit import (
    RelationalProbabilisticCircuit,
)

from ..dataset.example_classes import (
    KRROODOrientation,
    KRROODPosition,
    SceneObject,
    SceneObjectType,
    SceneRoom,
)
from ..dataset.mixed_part_classes import (
    Hammer,
    Screwdriver,
    Wrench,
    Toolbox,
    ToolboxPacking,
)

# %% fixtures


@pytest.fixture
def toolbox_packing() -> ToolboxPacking:
    return ToolboxPacking()


@pytest.fixture
def toolboxes(toolbox_packing: ToolboxPacking) -> list[Toolbox]:
    return toolbox_packing.packed_toolboxes(count=30, seed=0)


@pytest.fixture
def toolbox_circuit(toolboxes: list[Toolbox]) -> RelationalProbabilisticCircuit:
    return RelationalProbabilisticCircuit().fit(instances=toolboxes)


@pytest.fixture
def hammer_count() -> PartClassCount:
    return PartClassCount(owner_class=Toolbox, relation_name="tools", part_class=Hammer)


@pytest.fixture
def screwdriver_count() -> PartClassCount:
    return PartClassCount(
        owner_class=Toolbox, relation_name="tools", part_class=Screwdriver
    )


@pytest.fixture
def two_hammers_and_a_screwdriver() -> Match:
    query = a(Toolbox)(
        capacity=...,
        tools=[
            a(Hammer)(mass=..., head_mass=...),
            a(Hammer)(mass=..., head_mass=...),
            a(Screwdriver)(mass=..., tip_width=...),
        ],
    )
    query.resolve()
    return query


# %% fitting


def test_every_concrete_part_class_gets_a_template_of_its_own(toolbox_circuit):
    template = toolbox_circuit.exchangeable_distribution_templates["tools"]
    assert {
        part_class_template.class_
        for part_class_template in template.part_class_templates
    } == {Hammer, Screwdriver}


def test_a_template_models_the_attributes_of_its_own_part_class(toolbox_circuit):
    template = toolbox_circuit.exchangeable_distribution_templates["tools"]
    latent_names = {variable.name for variable in template.latent_variables}
    attribute_names = {
        part_class: {
            variable.name
            for variable in template.template_of_part_class(
                part_class=part_class
            ).class_probabilistic_circuit.variables
        }
        - latent_names
        for part_class in (Hammer, Screwdriver)
    }
    assert attribute_names == {
        Hammer: {"mass", "head_mass"},
        Screwdriver: {"mass", "tip_width"},
    }


def test_the_class_circuit_models_the_count_of_every_part_class(
    toolbox_circuit, hammer_count, screwdriver_count
):
    names = {
        variable.name
        for variable in toolbox_circuit.class_probabilistic_circuit.variables
    }
    assert {hammer_count.name, screwdriver_count.name} <= names


def test_the_counts_are_the_latent_variables_of_a_relation_without_declared_statistics(
    toolbox_circuit, hammer_count, screwdriver_count
):
    template = toolbox_circuit.exchangeable_distribution_templates["tools"]
    assert {variable.name for variable in template.latent_variables} == {
        hammer_count.name,
        screwdriver_count.name,
    }


def test_a_count_counts_the_parts_of_its_class(toolbox_packing, hammer_count):
    toolbox = toolbox_packing.toolbox(
        hammer_count=2, screwdriver_count=1, generator=np.random.default_rng(0)
    )
    assert hammer_count.value_in(instance=toolbox) == 2


def test_a_relation_of_one_part_class_without_declared_statistics_is_counted(
    toolbox_packing, hammer_count
):
    toolbox = toolbox_packing.toolbox(
        hammer_count=2, screwdriver_count=0, generator=np.random.default_rng(0)
    )
    (relation,) = ExchangeableRelation.relations_holding_parts(
        owner_class=Toolbox, instances=[toolbox]
    )
    assert relation.part_class_counts == [hammer_count]


def test_declared_statistics_of_a_relation_of_one_part_class_replace_its_count():
    room = SceneRoom(
        position=KRROODPosition(x=0.0, y=0.0, z=0.0),
        orientation=KRROODOrientation(x=0.0, y=0.0, z=0.0, w=1.0),
        objects=[SceneObject(type=SceneObjectType.CHAIR)],
    )
    (relation,) = ExchangeableRelation.relations_holding_parts(
        owner_class=SceneRoom, instances=[room]
    )
    assert relation.part_class_counts == []


def test_a_relation_that_is_none_in_every_instance_is_not_modelled(toolbox_circuit):
    assert set(toolbox_circuit.exchangeable_distribution_templates) == {"tools"}


def test_the_template_of_a_relation_with_several_part_classes_is_ambiguous(
    toolbox_circuit,
):
    template = toolbox_circuit.exchangeable_distribution_templates["tools"]
    with pytest.raises(SeveralPartClassesError):
        template.template_distribution


# %% grounding


def test_grounding_uses_the_template_of_the_class_of_each_part(
    toolbox_circuit, two_hammers_and_a_screwdriver
):
    grounded = toolbox_circuit.ground(two_hammers_and_a_screwdriver)
    names = {variable.name for variable in grounded.variables}
    assert grounded.is_valid()
    assert {
        "Toolbox.tools[0].head_mass",
        "Toolbox.tools[1].head_mass",
        "Toolbox.tools[2].tip_width",
    } <= names
    assert "Toolbox.tools[2].head_mass" not in names


def test_grounding_conditions_the_owner_on_the_counts_of_the_query(
    toolbox_circuit, toolbox_packing, two_hammers_and_a_screwdriver
):
    np.random.seed(0)
    grounded = toolbox_circuit.ground(two_hammers_and_a_screwdriver)
    capacity = next(
        variable
        for variable in grounded.variables
        if variable.name == "Toolbox.capacity"
    )
    capacities = grounded.marginal([capacity]).sample(2000)[:, 0]
    assert capacities.min() >= 3 * toolbox_packing.litres_per_tool - 0.05
    assert capacities.max() <= 3 * toolbox_packing.litres_per_tool + 0.15


def test_grounding_a_part_of_a_class_never_fitted_raises(toolbox_circuit):
    query = a(Toolbox)(capacity=..., tools=[a(Wrench)(mass=..., jaw_width=...)])
    query.resolve()
    with pytest.raises(UnknownPartClassError):
        toolbox_circuit.ground(query)


# %% serialization


def test_a_deserialized_circuit_keeps_the_template_of_every_part_class(
    toolbox_circuit, two_hammers_and_a_screwdriver
):
    restored = from_json(json.loads(json.dumps(to_json(toolbox_circuit))))
    np.random.seed(0)
    assert {
        variable.name
        for variable in restored.ground(two_hammers_and_a_screwdriver).variables
    } == {
        variable.name
        for variable in toolbox_circuit.ground(two_hammers_and_a_screwdriver).variables
    }
