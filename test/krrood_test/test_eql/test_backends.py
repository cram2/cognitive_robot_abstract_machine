"""
Answering entity queries with each backend.
"""

import gc
from datetime import datetime
from types import EllipsisType

import pytest
from sqlalchemy.orm import sessionmaker

import numpy as np
from krrood.probabilistic_models.distributions.distributions import (
    DiracDeltaDistribution,
)
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    ProbabilisticCircuit,
    ProductUnit,
    SumUnit,
    leaf,
)
from krrood.random_events.variable import Continuous

from ..dataset.derived_attributes import Rectangle
from ..dataset.identity_hashed_values_created_on_access import (
    PlacementOnAPoint,
    PointsCreatedOnEveryAccess,
)
from ..dataset.semantic_world_like_classes import Apple, Body
from krrood.entity_query_language.backends import (
    EntityQueryLanguageBackend,
    EntityQueryLanguageGenerativeBackend,
)
from krrood.ormatic.eql_interface import SQLAlchemyBackend
from krrood.parametrization.probabilistic_backend import ProbabilisticBackend
from krrood.entity_query_language.core.base_expressions import (
    OperationResult,
    ProbabilisticOperationResult,
)
from krrood.entity_query_language.core.variable import Literal
from krrood.entity_query_language.exceptions import (
    StatedElementsBetweenEllipsesInPattern,
)
from krrood.entity_query_language.factories import (
    variable,
    entity,
    a,
    an,
    flat_variable,
    variable_from,
)
from krrood.ormatic.data_access_objects.helper import to_data_access_object
from krrood.entity_query_language.core.variable import Variable as KRROODVariable
from krrood.parametrization.model_registries import DictRegistry
from krrood.patterns.role import Role
from krrood.parametrization.parameterizer import UnderspecifiedParameters
from krrood.random_events.interval import reals
from krrood.random_events.set import Set
from krrood.random_events.variable import Symbolic
from ..dataset.example_classes import (
    KRROODPose,
    KRROODPosition,
    KRROODPositions,
    KRROODPositionsSubclassWithAnotherKRROODPosition,
    KRROODOrientation,
    Atom,
    Element,
    TestEnum,
    NestedAction,
    EnumAction,
)
from ..dataset.value_comparisons import IsGreaterThan


def test_nested_action():

    apple = Apple(name="apple", size=7)

    query = a(NestedAction)(
        obj=variable(Apple, domain=[apple]),
        pose=a(KRROODPose)(
            position=a(KRROODPosition)(x=0.02),
            orientation=a(KRROODOrientation)(w=variable(float, domain=[0.0, 1.0])),
        ),
    )

    parameters = UnderspecifiedParameters(statement=query)
    variables = parameters.variables
    names_of_actual_specified_parameters = [
        match.name_from_variable_access_path
        for match in parameters.statement._matches_with_variables_
        if (
            isinstance(match.assigned_variable, Literal)
            or isinstance(match.assigned_variable, KRROODVariable)
        )
        and not isinstance(match.assigned_value, EllipsisType)
        and not match.assigned_value is None
    ]

    assert names_of_actual_specified_parameters == [
        "NestedAction.obj",
        "NestedAction.pose.position.x",
        "NestedAction.pose.orientation.w",
    ]
    assert (
        variables["NestedAction.pose.position.x"].domain.simple_sets
        == reals().simple_sets
    )
    assert len(parameters.conditioning_assignments_from_literal_values) == 1

    assert 0.02 == (
        parameters.conditioning_assignments_from_literal_values.get(
            variables["NestedAction.pose.position.x"]
        )
    )


def test_selective_query_multiple_backends(session, database):

    first_pose = KRROODPose(
        position=KRROODPosition(x=1, y=0, z=0),
        orientation=KRROODOrientation(x=0, y=0, z=0, w=1),
    )
    second_pose = KRROODPose(
        position=KRROODPosition(x=0, y=1, z=0),
        orientation=KRROODOrientation(x=0, y=0, z=0, w=1),
    )

    python_domain = [first_pose, second_pose]

    daos = [
        to_data_access_object(source_object=first_pose),
        to_data_access_object(source_object=second_pose),
    ]
    session.add_all(daos)
    session.commit()
    session_maker = sessionmaker(session.bind)

    pose_variable = variable(KRROODPose, python_domain)

    query = an(
        entity(pose_variable).where(
            pose_variable.position.x > 0.5,
        )
    )

    result = list(query.evaluate(backend=EntityQueryLanguageBackend()))
    assert len(result) == 1

    result = list(
        query.evaluate(backend=SQLAlchemyBackend(session_maker=session_maker))
    )
    assert len(result) == 1


def test_the_collections_of_objects_the_database_backend_returns_stay_readable(
    session, database
):
    """
    The data access objects that the database backend returns have the collections their
    mapping loads eagerly loaded, though the backend's session is gone once the
    evaluation ends.
    """
    positions = KRROODPositions(
        positions=[KRROODPosition(x=1, y=0, z=0), KRROODPosition(x=0, y=1, z=0)],
        some_strings=["a"],
    )
    session.add(to_data_access_object(source_object=positions))
    session.commit()
    positions_variable = variable(KRROODPositions, domain=None)

    [dao] = an(entity(positions_variable)).evaluate(
        backend=SQLAlchemyBackend(session_maker=sessionmaker(session.bind))
    )
    gc.collect()

    assert len(dao.positions) == len(positions.positions)


def test_probabilistic_backend_with_symbolic_expression():
    query = a(KRROODPosition)(z=variable(int, domain=[1, 2, 3]))
    parameters = UnderspecifiedParameters(statement=query)
    assert parameters.variables["KRROODPosition.z"] == Symbolic(
        name="KRROODPosition.z", domain=Set.from_iterable(iterable=[1, 2, 3])
    )


def test_underspecified_parameters_with_partly_symbolic_expression():
    query = a(KRROODPosition)(z=variable(int, domain=[1, 2, 3]))
    parameters = UnderspecifiedParameters(statement=query)
    variables = parameters.variables
    assert len(variables) == 3
    assert variables["KRROODPosition.x"].domain == reals()
    assert variables["KRROODPosition.x"].is_numeric
    assert variables["KRROODPosition.y"].domain == reals()
    assert variables["KRROODPosition.y"].is_numeric
    assert variables["KRROODPosition.z"].domain == reals()
    assert variables["KRROODPosition.z"].is_numeric
    assert (
        len(parameters.truncation_assignments_from_krrood_variables[0].simple_sets) == 3
    )
    assert (
        len(
            parameters.truncation_assignments_from_krrood_variables[0]
            .simplify()
            .simple_sets
        )
        == 1
    )


def test_underspecified_parameters_with_full_symbolic_expression():
    query = variable(KRROODPosition, domain=[KRROODPosition(x=1, y=2, z=3)])

    with pytest.raises(TypeError):
        UnderspecifiedParameters(statement=query)


def test_underspecified_parameters_with_only_underspecified():
    query = a(KRROODPose)(
        position=a(KRROODPosition),
        orientation=a(KRROODOrientation),
    )
    parameters = UnderspecifiedParameters(statement=query)
    variables = parameters.variables

    assert len(variables) == 7


def test_underspecified_parameters_with_only_literals():
    query = a(KRROODPose)(
        position=KRROODPosition(x=1, y=2, z=3),
        orientation=KRROODOrientation(x=0, y=0, z=0, w=1),
    )
    parameters = UnderspecifiedParameters(statement=query)
    variables = parameters.variables

    assert len(variables) == 7
    assert len(parameters.truncation_assignments_from_krrood_variables) == 0
    assert len(parameters.conditioning_assignments_from_literal_values) == 7


def test_enum_value_as_literal():
    query = an(EnumAction)(
        obj=Body(
            name="x",
        ),
        enum=TestEnum.OPTION_A,
    )
    probabilistic_backend = ProbabilisticBackend(number_of_samples=10)
    values = list(query.evaluate(backend=probabilistic_backend))
    for value in values:
        assert value.enum == TestEnum.OPTION_A


def test_probabilistic_query_backend():
    query = a(KRROODPose)(
        position=a(KRROODPosition),
        orientation=KRROODOrientation(x=0.0, y=0.0, z=0.0, w=1.0),
    )
    query.where(query.position.x > 0.5)

    probabilistic_backend = ProbabilisticBackend(number_of_samples=10)
    values = list(query.evaluate(backend=probabilistic_backend))
    for value in values:
        assert value.position.x > 0.5

    assert probabilistic_backend.number_of_samples == len(
        {sampled_pose.position for sampled_pose in values}
    )


def test_generative_eql_backend():
    """
    The generative backend yields one atom for every pair of a type and a charge the
    condition admits.
    """
    query = an(Atom)(
        type=variable_from([0, 1, 2]),
        charge=variable_from([0.0, 1.0, 2.0]),
        timestamp=datetime.now(),
    )
    # No explicit resolve(): the subject variable is available as soon as the pattern is
    # specified, so where() can reference it directly.
    query.where(query.type > query.charge)
    results = list(query.evaluate(backend=EntityQueryLanguageGenerativeBackend()))
    assert len(results) == 6
    for result in results:
        assert isinstance(result.element, Element)
        assert result.type > result.charge


def test_generative_backend_grounds_a_predicate_over_two_attributes_of_the_match():
    """
    A predicate in a match's where condition can take several attributes of the match,
    each standing for that attribute of the instance being checked.
    """
    values = [0.0, 1.0, 2.0]
    position = a(KRROODPosition)(
        x=variable_from(values), y=variable_from(values), z=0.0
    )
    position.where(IsGreaterThan(value=position.x, bound=position.y))

    results = list(position.evaluate(backend=EntityQueryLanguageGenerativeBackend()))

    assert {(result.x, result.y) for result in results} == {
        (x_coordinate, y_coordinate)
        for x_coordinate in values
        for y_coordinate in values
        if x_coordinate > y_coordinate
    }


def test_generative_backend_grounds_a_predicate_taking_one_attribute_of_the_match_twice():
    """
    An attribute of the match filling two arguments of a predicate stands for that
    attribute of the instance being checked in both of them.
    """
    values = [0.0, 1.0, 2.0]
    position = a(KRROODPosition)(
        x=variable_from(values), y=variable_from(values), z=0.0
    )
    position.where(IsGreaterThan(value=position.x, bound=position.x))

    results = list(position.evaluate(backend=EntityQueryLanguageGenerativeBackend()))

    assert results == []


def test_generative_backend_grounds_a_comparison_of_an_attribute_of_the_match_with_itself():
    """
    An attribute of the match on both sides of a comparison stands for that attribute of
    the instance being checked on both sides.
    """
    values = [0.0, 1.0, 2.0]
    position = a(KRROODPosition)(
        x=variable_from(values), y=variable_from(values), z=0.0
    )
    position.where(position.x > position.x)

    results = list(position.evaluate(backend=EntityQueryLanguageGenerativeBackend()))

    assert results == []


def test_selective_backend_reads_an_unstated_attribute_as_any_value():
    kept = [KRROODPosition(x=0.0, y=1.0, z=2.0), KRROODPosition(x=5.0, y=1.0, z=2.0)]
    domain = [*kept, KRROODPosition(x=0.0, y=3.0, z=2.0)]
    query = a(KRROODPosition)(y=1.0, z=2.0).from_(domain=domain)
    assert list(query.evaluate(backend=EntityQueryLanguageBackend())) == kept


def test_selective_backend_reads_a_nested_unstated_attribute_as_any_value():
    orientation = KRROODOrientation(x=0.0, y=0.0, z=0.0, w=1.0)
    kept = KRROODPose(
        position=KRROODPosition(x=7.0, y=1.0, z=2.0), orientation=orientation
    )
    dropped = KRROODPose(
        position=KRROODPosition(x=7.0, y=3.0, z=2.0), orientation=orientation
    )
    query = a(KRROODPose)(position=a(KRROODPosition)(y=1.0, z=2.0)).from_(
        domain=[kept, dropped]
    )
    assert list(query.evaluate(backend=EntityQueryLanguageBackend())) == [kept]


def test_selective_backend_reads_an_ellipsis_element_as_any_elements_at_its_place():
    def positions(*, strings: list[str]) -> KRROODPositions:
        return KRROODPositions(positions=[], some_strings=strings)

    kept = [
        positions(strings=["a", "c"]),
        positions(strings=["a", "b", "c"]),
        positions(strings=["a", "b", "x", "c"]),
    ]
    domain = [*kept, positions(strings=["b", "c"]), positions(strings=["a", "b"])]
    query = a(KRROODPositions)(some_strings=["a", ..., "c"]).from_(domain=domain)
    assert list(query.evaluate(backend=EntityQueryLanguageBackend())) == kept


def positions_at_x_coordinates(*, x_coordinates: list[float]) -> KRROODPositions:
    """
    :param x_coordinates: The x coordinate of every position, in order.
    :return: Positions with these x coordinates and no strings.
    """
    return KRROODPositions(
        positions=[
            KRROODPosition(x=x_coordinate, y=0.0, z=0.0)
            for x_coordinate in x_coordinates
        ],
        some_strings=[],
    )


def test_selective_backend_reads_an_ellipsis_after_patterns_as_any_later_elements():
    kept = [
        positions_at_x_coordinates(x_coordinates=[1.0]),
        positions_at_x_coordinates(x_coordinates=[1.0, 2.0, 3.0]),
    ]
    domain = [*kept, positions_at_x_coordinates(x_coordinates=[2.0, 1.0])]
    query = a(KRROODPositions)(positions=[a(KRROODPosition)(x=1.0), ...]).from_(
        domain=domain
    )
    assert list(query.evaluate(backend=EntityQueryLanguageBackend())) == kept


def test_selective_backend_reads_an_ellipsis_before_patterns_as_any_earlier_elements():
    kept = [
        positions_at_x_coordinates(x_coordinates=[3.0]),
        positions_at_x_coordinates(x_coordinates=[1.0, 2.0, 3.0]),
    ]
    domain = [*kept, positions_at_x_coordinates(x_coordinates=[3.0, 1.0])]
    query = a(KRROODPositions)(positions=[..., a(KRROODPosition)(x=3.0)]).from_(
        domain=domain
    )
    assert list(query.evaluate(backend=EntityQueryLanguageBackend())) == kept


def test_selective_backend_needs_room_for_the_patterns_around_an_ellipsis():
    kept = positions_at_x_coordinates(x_coordinates=[1.0, 1.0])
    domain = [kept, positions_at_x_coordinates(x_coordinates=[1.0])]
    query = a(KRROODPositions)(
        positions=[
            a(KRROODPosition)(x=1.0),
            ...,
            a(KRROODPosition)(x=1.0),
        ]
    ).from_(domain=domain)
    assert list(query.evaluate(backend=EntityQueryLanguageBackend())) == [kept]


def test_elements_between_two_ellipses_are_rejected():
    query = a(KRROODPositions)(some_strings=[..., "b", ...])
    with pytest.raises(StatedElementsBetweenEllipsesInPattern):
        query.resolve()


def test_selective_backend_accepts_match_without_ellipsis_attribute():
    apple = Apple(name="apple", size=7)
    query = an(Apple)(name="apple", size=7).from_(domain=[apple])
    assert list(query.evaluate(backend=EntityQueryLanguageBackend())) == [apple]


# %% generated instances satisfy the pattern they were generated from


RECTANGLE_SIDES = [(3.0, 4.0), (2.0, 2.0)]
"""
The width and height of every rectangle the rectangle model can sample.
"""


@pytest.fixture
def rectangle_model() -> ProbabilisticCircuit:
    """
    :return: A model over the sides of a rectangle that samples each pair of
        :data:`RECTANGLE_SIDES` with equal probability, and knows nothing about the area
        those sides enclose.
    """
    width = Continuous(name="Rectangle.width")
    height = Continuous(name="Rectangle.height")
    model = ProbabilisticCircuit()
    root = SumUnit(probabilistic_circuit=model)
    for rectangle_width, rectangle_height in RECTANGLE_SIDES:
        sides = ProductUnit(probabilistic_circuit=model)
        sides.add_subcircuit(
            subcircuit=leaf(
                DiracDeltaDistribution(
                    variable=width, location=rectangle_width, density_cap=1.0
                ),
                model,
            )
        )
        sides.add_subcircuit(
            subcircuit=leaf(
                DiracDeltaDistribution(
                    variable=height, location=rectangle_height, density_cap=1.0
                ),
                model,
            )
        )
        root.add_subcircuit(
            subcircuit=sides, log_weight=np.log(1 / len(RECTANGLE_SIDES))
        )
    return model


def test_probabilistic_backend_rejects_samples_contradicting_a_derived_attribute(
    rectangle_model,
):
    first_width, first_height = RECTANGLE_SIDES[0]
    query = a(Rectangle)(area=first_width * first_height)
    backend = ProbabilisticBackend(
        number_of_samples=20,
        model_registry=DictRegistry(models={Rectangle: rectangle_model}),
    )
    rectangles = query.evaluate(backend=backend)
    assert {(rectangle.width, rectangle.height) for rectangle in rectangles} == {
        RECTANGLE_SIDES[0]
    }


def test_enumerating_backend_rejects_instances_contradicting_a_derived_attribute():
    query = a(Rectangle)(
        width=variable(int, [1, 2, 3, 4]), height=variable(int, [3, 4, 6]), area=12
    )
    rectangles = query.evaluate(backend=EntityQueryLanguageGenerativeBackend())
    assert {(rectangle.width, rectangle.height) for rectangle in rectangles} == {
        (2, 6),
        (3, 4),
        (4, 3),
    }


def test_enumerating_backend_keeps_instances_whose_factory_renames_a_stated_value():
    query = a(Rectangle.from_sides)(
        first_side=variable(int, [3, 4]), second_side=RECTANGLE_SIDES[0][1]
    )
    rectangles = query.evaluate(backend=EntityQueryLanguageGenerativeBackend())
    assert {(rectangle.width, rectangle.height) for rectangle in rectangles} == {
        (3, RECTANGLE_SIDES[0][1]),
        (4, RECTANGLE_SIDES[0][1]),
    }


# %% a pattern keyword bound to an expression derived from a variable


UPRIGHT = KRROODOrientation(x=0.0, y=0.0, z=0.0, w=1.0)
"""
The orientation every generated pose takes, so that only its position varies.
"""


def test_generative_backend_grounds_a_keyword_bound_to_a_flattening_of_a_variable() -> (
    None
):
    """
    A keyword bound to the flattened values of a variable's attribute takes each of
    those values in turn, for each value of the variable, in their order.
    """
    holders = [
        KRROODPositions(
            positions=[KRROODPosition(x=1, y=0, z=0), KRROODPosition(x=2, y=0, z=0)],
            some_strings=[],
        ),
        KRROODPositions(positions=[KRROODPosition(x=3, y=0, z=0)], some_strings=[]),
    ]
    holder = variable_from(holders)
    query = a(KRROODPose)(position=flat_variable(holder.positions), orientation=UPRIGHT)

    poses = list(query.evaluate(backend=EntityQueryLanguageGenerativeBackend()))

    assert [pose.position for pose in poses] == [
        position for each_holder in holders for position in each_holder.positions
    ]


def test_generative_backend_grounds_a_keyword_bound_to_an_attribute_of_a_variable() -> (
    None
):
    holders = [
        KRROODPositionsSubclassWithAnotherKRROODPosition(
            positions=[], some_strings=[], positions2=KRROODPosition(x=1, y=0, z=0)
        ),
        KRROODPositionsSubclassWithAnotherKRROODPosition(
            positions=[], some_strings=[], positions2=KRROODPosition(x=2, y=0, z=0)
        ),
    ]
    holder = variable_from(holders)
    query = a(KRROODPose)(position=holder.positions2, orientation=UPRIGHT)

    poses = list(query.evaluate(backend=EntityQueryLanguageGenerativeBackend()))

    assert [pose.position for pose in poses] == [
        each_holder.positions2 for each_holder in holders
    ]


def test_probabilistic_backend_grounds_a_keyword_bound_to_a_flattening_of_a_variable() -> (
    None
):
    """
    A keyword bound to the flattened values of a variable's attribute takes its sampled
    values only from those flattened values.
    """
    holders = [
        KRROODPositions(
            positions=[KRROODPosition(x=1, y=0, z=0), KRROODPosition(x=2, y=0, z=0)],
            some_strings=[],
        ),
        KRROODPositions(positions=[KRROODPosition(x=3, y=0, z=0)], some_strings=[]),
    ]
    holder = variable_from(holders)
    query = a(KRROODPose)(position=flat_variable(holder.positions), orientation=UPRIGHT)

    flattened_positions = [
        position for each_holder in holders for position in each_holder.positions
    ]

    poses = list(query.evaluate(backend=ProbabilisticBackend()))

    assert poses
    assert {pose.position for pose in poses} <= set(flattened_positions)


def test_probabilistic_backend_grounds_a_keyword_bound_to_an_attribute_of_a_variable() -> (
    None
):
    holders = [
        KRROODPositionsSubclassWithAnotherKRROODPosition(
            positions=[], some_strings=[], positions2=KRROODPosition(x=1, y=0, z=0)
        ),
        KRROODPositionsSubclassWithAnotherKRROODPosition(
            positions=[], some_strings=[], positions2=KRROODPosition(x=2, y=0, z=0)
        ),
    ]
    holder = variable_from(holders)
    query = a(KRROODPose)(position=holder.positions2, orientation=UPRIGHT)

    poses = list(query.evaluate(backend=ProbabilisticBackend()))

    assert poses
    assert {pose.position for pose in poses} <= {
        each_holder.positions2 for each_holder in holders
    }


def test_probabilistic_backend_grounds_a_keyword_bound_to_values_created_on_every_evaluation() -> (
    None
):
    """
    A keyword bound to an expression whose values are created anew on every evaluation
    takes values that expression created.
    """
    points_holder = PointsCreatedOnEveryAccess(coordinates=[1.0, 2.0])
    holder = variable_from([points_holder])
    query = a(PlacementOnAPoint)(point=flat_variable(holder.points))

    placements = list(query.evaluate(backend=ProbabilisticBackend()))

    assert placements
    assert {placement.point.coordinate for placement in placements} <= set(
        points_holder.coordinates
    )


# %% generation constructs instances from bindings rather than writing into the pattern


def test_enumerating_backend_leaves_the_pattern_unchanged():
    width = variable(int, [1, 2, 3, 4])
    height = variable(int, [3, 4, 6])
    area = 12
    query = a(Rectangle)(width=width, height=height, area=area)
    list(query.evaluate(backend=EntityQueryLanguageGenerativeBackend()))
    assert query._kwargs_["width"] is width
    assert query._kwargs_["height"] is height
    assert query._kwargs_["area"] == area


def test_probabilistic_backend_leaves_the_pattern_unchanged(rectangle_model):
    first_width, first_height = RECTANGLE_SIDES[0]
    area = first_width * first_height
    query = a(Rectangle)(area=area)
    backend = ProbabilisticBackend(
        number_of_samples=20,
        model_registry=DictRegistry(models={Rectangle: rectangle_model}),
    )
    list(query.evaluate(backend=backend))
    assert query._kwargs_ == {"area": area, "width": ..., "height": ..., "layer": ...}
    assert [
        attribute_match.assigned_variable._value_
        for attribute_match in query._matches_with_variables_
    ] == [
        attribute_match.assigned_value
        for attribute_match in query._matches_with_variables_
    ]


# %% rows of bindings carry their log-likelihood under the model


@pytest.fixture
def rectangle_backend(rectangle_model) -> ProbabilisticBackend:
    """
    :return: A backend that samples rectangles from the rectangle model.
    """
    return ProbabilisticBackend(
        number_of_samples=20,
        model_registry=DictRegistry(models={Rectangle: rectangle_model}),
    )


def test_probabilistic_backend_samples_bindings_with_their_log_likelihood(
    rectangle_backend,
):
    query = a(Rectangle)
    rectangle_backend.state_fields_to_generate(expression=query)
    width = query._find_assigned_variable_(access_path_name="Rectangle.width")
    height = query._find_assigned_variable_(access_path_name="Rectangle.height")
    rows = list(rectangle_backend.sample_bindings(expression=query))
    assert len(rows) == rectangle_backend.number_of_samples
    assert {
        (row.bindings[width._id_], row.bindings[height._id_]) for row in rows
    } <= set(RECTANGLE_SIDES)
    assert [row.log_likelihood for row in rows] == pytest.approx(
        [np.log(1 / len(RECTANGLE_SIDES))] * len(rows)
    )


def test_probabilistic_backend_computes_the_log_likelihood_of_given_bindings(
    rectangle_backend,
):
    query = a(Rectangle)
    rectangle_backend.state_fields_to_generate(expression=query)
    width = query._find_assigned_variable_(access_path_name="Rectangle.width")
    height = query._find_assigned_variable_(access_path_name="Rectangle.height")
    rectangle_width, rectangle_height = RECTANGLE_SIDES[1]
    bindings = {width._id_: rectangle_width, height._id_: rectangle_height}
    row = rectangle_backend.compute_log_likelihood(expression=query, bindings=bindings)
    assert row.bindings == bindings
    assert row.log_likelihood == pytest.approx(np.log(1 / len(RECTANGLE_SIDES)))


def test_bindings_the_model_cannot_produce_have_no_likelihood(rectangle_backend):
    query = a(Rectangle)
    rectangle_backend.state_fields_to_generate(expression=query)
    width = query._find_assigned_variable_(access_path_name="Rectangle.width")
    height = query._find_assigned_variable_(access_path_name="Rectangle.height")
    first_width, _ = RECTANGLE_SIDES[0]
    _, second_height = RECTANGLE_SIDES[1]
    row = rectangle_backend.compute_log_likelihood(
        expression=query, bindings={width._id_: first_width, height._id_: second_height}
    )
    assert row.log_likelihood == -np.inf


def test_a_sampled_row_is_a_role_of_the_operation_result_of_its_bindings(
    rectangle_backend,
):
    query = a(Rectangle)
    row = next(rectangle_backend.sample_bindings(expression=query))
    assert isinstance(row.associated_object, OperationResult)
    assert Role.roles_for(
        role_taker=row.associated_object, role_type=ProbabilisticOperationResult
    ) == [row]


# %% conditions on the parameters


def test_underspecified_parameters_truncate_on_a_parameter_condition_and_the_where():
    query = a(KRROODPosition)()
    query.where(query.x < 3.0)
    condition_query = a(KRROODPosition)()
    condition_query.where(condition_query.y > 1.0)
    parameters = UnderspecifiedParameters(
        statement=query,
        parameter_condition=UnderspecifiedParameters(
            statement=condition_query
        ).truncation_assignments_from_where_conditions,
    )
    both = a(KRROODPosition)()
    both.where(both.x < 3.0, both.y > 1.0)
    assert (
        parameters.truncation_assignments_from_where_conditions
        == UnderspecifiedParameters(
            statement=both
        ).truncation_assignments_from_where_conditions
    )
