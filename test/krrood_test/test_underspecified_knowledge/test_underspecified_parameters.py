from dataclasses import dataclass
from typing_extensions import Any

import numpy as np
import pytest

from krrood.parametrization.exceptions import (
    AttributeNotParameterized,
    InvalidEllipsis,
    ModelVariableNotBound,
    ValueOutsideVariableDomain,
)
from krrood.parametrization.model_registries import FullyFactorizedRegistry
from ..dataset.derived_attributes import Rectangle
from ..dataset.semantic_world_like_classes import Body
from krrood.entity_query_language.exceptions import UnstatedFieldCannotBeGenerated
from krrood.entity_query_language.factories import (
    variable,
    a,
    an,
)
from krrood.entity_query_language.core.variable import Variable as KRROODVariable
from krrood.entity_query_language.query.match import Match
from krrood.parametrization.parameterizer import UnderspecifiedParameters
from krrood.parametrization.pattern_variable_domains import ValueDomain
from krrood.probabilistic_models.distributions.uniform import UniformDistribution
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    ProbabilisticCircuit,
    ProductUnit,
    leaf,
)
from krrood.random_events.interval import closed, singleton, reals
from krrood.random_events.set import Set
from krrood.random_events.variable import Symbolic

from ..dataset.example_classes import (
    KRROODOrientation,
    KRROODPose,
    KRROODPosition,
    TestEnum,
    ListOfEnum,
    EnumAction,
    ActionWithMissingAggregationsMixin,
)
from ..dataset.semantic_world_like_classes import Cabinet, Container, Body, Handle


def test_enum_domain():
    """
    Test that a KRROOD variable with an Enum domain is correctly handled.
    """
    query = an(EnumAction)(
        obj=Body(name="body"),
        enum=variable(
            TestEnum, [TestEnum.OPTION_A, TestEnum.OPTION_B, TestEnum.OPTION_C]
        ),
    )
    parameters = UnderspecifiedParameters(statement=query)
    variables = parameters.variables

    assert len(variables) == 2
    assert len(parameters.truncation_assignments_from_krrood_variables) == 1


def test_an_unstated_field_that_cannot_be_drawn_raises():
    query = an(EnumAction)(
        enum=variable(
            TestEnum, [TestEnum.OPTION_A, TestEnum.OPTION_B, TestEnum.OPTION_C]
        )
    )
    with pytest.raises(UnstatedFieldCannotBeGenerated):
        parameters = UnderspecifiedParameters(statement=query)


def test_assignments_for_conditioning():
    """
    Test that assignments_for_conditioning returns only literal facts.
    """
    query = a(KRROODPosition)(x=1.0, z=variable(float, domain=[2.0, 3.0]))
    parameters = UnderspecifiedParameters(statement=query)
    assignments = parameters.conditioning_assignments_from_literal_values

    variables = parameters.variables
    # The variable name for 'x' literal should be 'KRROODPosition.x'
    x_var = variables.get("KRROODPosition.x")

    assert x_var in assignments
    assert assignments[x_var] == 1.0
    assert len(assignments) == 1


def test_union_types_easy():
    query = a(KRROODPosition)
    query.where(
        query.x < 5.0,
    )
    parameters = UnderspecifiedParameters(statement=query)
    variables = parameters.variables
    assert variables["KRROODPosition.x"].domain == reals()


def test_union_types():
    query = a(KRROODPosition)(z=variable(int, domain=[10, 20]))
    query.where(query.x < 5.0)

    parameters = UnderspecifiedParameters(statement=query)
    variables = parameters.variables
    assert variables["KRROODPosition.x"].domain == reals()


def test_domain_object_with_exchangeable_parts_but_no_aggregation_mixin_is_skipped():
    """
    Prove that a domain object whose class has exchangeable parts but does not inherit
    from HasExchangeablePartAggregations produces no variables for those parts and
    raises no exception.
    """
    container = Container(name="container")
    cabinet = Cabinet(container=container)
    query = an(ActionWithMissingAggregationsMixin)(
        domain_object=variable(Cabinet, [cabinet])
    )
    parameters = UnderspecifiedParameters(statement=query)
    assert not any("drawers" in name for name in parameters.variables)


def test_iterable_of_primitives_produces_indexed_variables():
    """
    Each primitive element in a list literal must produce a distinct conditioning
    variable named ``ClassName.field[index]`` in ``parameters.variables``.

    Regression test for a bug in
    ``_extract_variables_from_iterable_literal`` where the return value
    of ``_handle_compatible_type_literal`` was discarded, so primitive
    elements were silently dropped from the returned variable dict.

    A ``List[Any]`` field is used because ``issubclass(Any,
    compatible_types)`` returns ``False``, which bypasses the outer
    type-mismatch guard and lets the list reach
    ``_extract_variables_from_iterable_literal`` while still having
    float elements that satisfy ``isinstance(element,
    compatible_types)``.
    """

    @dataclass(kw_only=True)
    class FloatMeasurements:
        readings: list[Any]

    query = a(FloatMeasurements)(readings=[1.0, 2.0, 3.0])
    parameters = UnderspecifiedParameters(statement=query)

    assert "FloatMeasurements.readings[0]" in parameters.variables
    assert "FloatMeasurements.readings[1]" in parameters.variables
    assert "FloatMeasurements.readings[2]" in parameters.variables


def test_list_of_enum_field_produces_indexed_variables():
    """
    Assigning a literal list of enum values to a ``List[EnumType]`` field must produce
    one conditioning variable per element, named ``ClassName.field[index]``.

    Regression test for a bug in the type-mismatch guard in
    ``_handle_literal_attribute_match``: the guard fired for any value that was not
    itself in ``compatible_types``, including lists. Because the EQL system strips the
    ``List[...]`` container and exposes only the element type as ``_type_``, a
    ``List[TestEnum]`` field and a bare ``TestEnum`` field were indistinguishable, so
    assigning a list to the former raised ``TypeError`` instead of forwarding to
    ``_extract_variables_from_iterable_literal``.
    """
    query = a(ListOfEnum)(list_of_enum=[TestEnum.OPTION_A, TestEnum.OPTION_B])
    parameters = UnderspecifiedParameters(statement=query)

    assert "ListOfEnum.list_of_enum[0]" in parameters.variables
    assert "ListOfEnum.list_of_enum[1]" in parameters.variables


# %% variable lookup by attribute


def test_variable_of_nested_attribute_is_the_variable_its_literal_conditions():
    x = 1.0
    y = 2.0
    pose = a(KRROODPose)(position=a(KRROODPosition)(x=x, y=y))
    parameters = UnderspecifiedParameters(statement=pose)
    conditions = parameters.conditioning_assignments_from_literal_values

    assert conditions[parameters.variable_of(attribute=pose.position.x)] == x
    assert conditions[parameters.variable_of(attribute=pose.position.y)] == y


def test_variable_of_attribute_missing_from_the_pattern_raises():
    rectangle = a(Rectangle)(width=1.0)
    parameters = UnderspecifiedParameters(statement=rectangle)

    with pytest.raises(AttributeNotParameterized):
        parameters.variable_of(attribute=rectangle.perimeter)


# %% translating between model samples and bindings


def test_model_sample_from_bindings_inverts_bindings_from_model_samples():
    query = an(EnumAction)(obj=Body(name="body"))
    parameters = UnderspecifiedParameters(statement=query)
    model = parameters.resolve_conditioned_and_truncated_model(
        model=FullyFactorizedRegistry().get_model(parameters=parameters)
    )
    samples = model.sample(number_of_samples=1)
    [bindings] = parameters.bindings_from_model_samples(
        variables=model.variables, samples=samples
    )
    assert (
        parameters.model_sample_from_bindings(
            variables=model.variables, bindings=bindings
        ).tolist()
        == samples.tolist()
    )


def test_model_sample_from_bindings_rejects_an_unbound_model_variable():
    query = an(EnumAction)(obj=Body(name="body"))
    parameters = UnderspecifiedParameters(statement=query)
    model = FullyFactorizedRegistry().get_model(parameters=parameters)
    with pytest.raises(ModelVariableNotBound):
        parameters.model_sample_from_bindings(variables=model.variables, bindings={})


@dataclass(kw_only=True)
class PoseOverPositions:
    """
    A pose pattern whose position is a variable ranging over positions.
    """

    positions: list[KRROODPosition]
    """
    The positions the variable ranges over.
    """

    position: KRROODVariable
    """
    The variable the pattern assigns to the pose's position.
    """

    query: Match
    """
    The pose pattern.
    """


@pytest.fixture
def pose_over_two_positions() -> PoseOverPositions:
    """
    :return: A pose pattern whose position ranges over two positions.
    """
    positions = [
        KRROODPosition(x=1.0, y=2.0, z=3.0),
        KRROODPosition(x=4.0, y=5.0, z=6.0),
    ]
    position = variable(KRROODPosition, positions)
    return PoseOverPositions(
        positions=positions,
        position=position,
        query=a(KRROODPose)(
            position=position, orientation=KRROODOrientation(x=0.0, y=0.0, z=0.0, w=1.0)
        ),
    )


def test_model_sample_from_bindings_derives_the_features_of_a_bound_domain_object(
    pose_over_two_positions,
):
    positions = pose_over_two_positions.positions
    position = pose_over_two_positions.position
    parameters = UnderspecifiedParameters(statement=pose_over_two_positions.query)
    model = parameters.resolve_conditioned_and_truncated_model(
        model=FullyFactorizedRegistry().get_model(parameters=parameters)
    )
    bindings = {position._id_: positions[1]}
    samples = parameters.model_sample_from_bindings(
        variables=model.variables, bindings=bindings
    )
    [sample] = samples
    sample_values = {
        model_variable.name: value
        for model_variable, value in zip(model.variables, sample)
    }
    assert [
        sample_values["KRROODPose.position.x"],
        sample_values["KRROODPose.position.y"],
        sample_values["KRROODPose.position.z"],
    ] == [positions[1].x, positions[1].y, positions[1].z]
    assert list(
        parameters.bindings_from_model_samples(
            variables=model.variables, samples=samples
        )
    ) == [bindings]


# %% one variable assigned to several attributes


def test_a_value_chosen_for_two_attributes_has_the_density_of_both():
    value = variable(float, domain=[1.0, 2.0, 3.0])
    query = a(KRROODPosition)(x=value, y=value, z=0.0)
    parameters = UnderspecifiedParameters(statement=query)
    [x, y] = [parameters.variables[f"KRROODPosition.{name}"] for name in ("x", "y")]
    circuit = ProbabilisticCircuit()
    product = ProductUnit(probabilistic_circuit=circuit)
    for variable_, bounds in ((x, (0.5, 2.5)), (y, (1.5, 3.5))):
        product.add_subcircuit(
            subcircuit=leaf(
                UniformDistribution(
                    variable=variable_, interval=closed(*bounds).simple_sets[0]
                ),
                circuit,
            )
        )
    truncation = parameters.log_truncated_to_domains(model=circuit)
    assert truncation.log_probability == pytest.approx(np.log(0.25))
    assert (
        truncation.distribution.sample(number_of_samples=5).tolist() == [[2.0, 2.0]] * 5
    )


def test_an_enumeration_member_chosen_for_two_attributes_is_the_same_in_both():
    first, second = [
        Symbolic(name=name, domain=Set.from_iterable(iterable=TestEnum))
        for name in ("first", "second")
    ]
    members = [TestEnum.OPTION_A, TestEnum.OPTION_C]
    event = ValueDomain(variables=[first, second], values=members).event
    assert [(point[first], point[second]) for point in event.simple_sets] == [
        (first.make_value(value=member),) * 2 for member in members
    ]


# %% bindings outside the domain of a model variable


def test_model_sample_from_bindings_refuses_an_object_outside_the_domain(
    pose_over_two_positions,
):
    position = pose_over_two_positions.position
    parameters = UnderspecifiedParameters(statement=pose_over_two_positions.query)
    identifier = parameters.variables["KRROODPose.position"]
    outside_position = KRROODPosition(x=7.0, y=8.0, z=9.0)
    with pytest.raises(ValueOutsideVariableDomain) as error:
        parameters.model_sample_from_bindings(
            variables=[identifier], bindings={position._id_: outside_position}
        )
    assert error.value.variable == identifier
    assert error.value.value is outside_position


def test_model_sample_from_bindings_refuses_a_feature_of_an_object_outside_the_domain(
    pose_over_two_positions,
):
    position = pose_over_two_positions.position
    parameters = UnderspecifiedParameters(statement=pose_over_two_positions.query)
    feature = parameters.variables["KRROODPose.position.x"]
    outside_position = KRROODPosition(x=7.0, y=8.0, z=9.0)
    with pytest.raises(ValueOutsideVariableDomain) as error:
        parameters.model_sample_from_bindings(
            variables=[feature], bindings={position._id_: outside_position}
        )
    assert error.value.variable == feature
    assert error.value.value is outside_position


def test_model_sample_from_bindings_refuses_a_value_that_is_no_element_of_a_symbolic_variable():
    query = an(EnumAction)(obj=Body(name="body"))
    parameters = UnderspecifiedParameters(statement=query)
    enum = parameters.variables["EnumAction.enum"]
    with pytest.raises(ValueOutsideVariableDomain) as error:
        parameters.model_sample_from_bindings(
            variables=[enum],
            bindings={
                query._find_assigned_variable_(
                    access_path_name="EnumAction.enum"
                )._id_: TestEnum.OPTION_A.value
            },
        )
    assert error.value.variable == enum
    assert error.value.value == TestEnum.OPTION_A.value
