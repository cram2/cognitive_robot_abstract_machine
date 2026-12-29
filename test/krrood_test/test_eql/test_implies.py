"""
Implications: what they select, and how a type check that implies a membership in a
literal collection gives the fields of generated parts their domain.
"""

from __future__ import annotations

import pytest

from krrood.code_generation.ast_helpers import ast_unparse_expression
from krrood.entity_query_language.backends import (
    EntityQueryLanguageBackend,
    EntityQueryLanguageGenerativeBackend,
)
from krrood.entity_query_language.exceptions import UnstatedFieldCannotBeGenerated
from krrood.entity_query_language.factories import (
    a,
    an,
    and_,
    contains,
    entity,
    for_all,
    implies,
    in_,
    not_,
    or_,
    variable,
    variable_from,
)
from krrood.entity_query_language.operators.core_logical_operators import Implies
from krrood.entity_query_language.predicate import HasType
from krrood.entity_query_language.query.implied_domain import ImpliedDomain
from krrood.entity_query_language.query.match import Match
from krrood.entity_query_language.source_emission import (
    ConditionEmissionContext,
    ConditionSourceEmitter,
)
from krrood.entity_query_language.verbalization.pipeline import verbalize_expression

from krrood.parametrization.exceptions import (
    WhereExpressionHasNoRandomEventRepresentation,
)
from krrood.parametrization.parameterizer import UnderspecifiedParameters
from krrood.parametrization.probabilistic_backend import ProbabilisticBackend

from ..dataset.workshop_steps import (
    DrillStep,
    InspectionStep,
    SwapStep,
    Tool,
    WaitStep,
    WaitingTime,
    WorkPlan,
    WorkStep,
)

# %% fixtures


@pytest.fixture
def tools() -> list[Tool]:
    """
    A light tool and a heavy one.
    """
    return [Tool(weight=1.0), Tool(weight=5.0)]


@pytest.fixture
def steps(tools) -> list[WorkStep]:
    """
    A drilling with each of the tools, and a step that has no tool.
    """
    return [
        DrillStep(tool=tools[0]),
        DrillStep(tool=tools[1]),
        WaitStep(duration=WaitingTime.SHORT),
    ]


def generated(pattern: Match) -> list:
    """
    :return: The instances generated for the pattern by enumeration.
    """
    return list(pattern.evaluate(backend=EntityQueryLanguageGenerativeBackend()))


def choosing_tools(pattern: Match, tools: list[Tool]) -> Match:
    """
    :return: The pattern of a plan, in which every drilling has one of the tools.
    """
    step = variable_from(pattern.steps)
    return pattern.where(
        for_all(
            step,
            implies(HasType(variable=step, types_=DrillStep), in_(step.tool, tools)),
        )
    )


# %% the operator


@pytest.mark.parametrize("antecedent", [True, False])
@pytest.mark.parametrize("consequent", [True, False])
def test_an_implication_fails_only_where_the_antecedent_alone_holds(
    antecedent, consequent
):
    value = variable(int, [1])
    condition = implies(
        value == (1 if antecedent else 2), value == (1 if consequent else 2)
    )
    assert bool(entity(value).where(condition).tolist()) is (
        not antecedent or consequent
    )


def test_the_consequent_is_evaluated_only_where_the_antecedent_holds(tools, steps):
    step = variable(WorkStep, steps)
    selected = (
        entity(step)
        .where(
            implies(
                HasType(variable=step, types_=DrillStep),
                step.tool.weight > tools[0].weight,
            )
        )
        .tolist()
    )
    assert selected == steps[1:]


def test_the_factory_builds_an_implication(steps):
    step = variable(WorkStep, steps)
    implication = implies(
        HasType(variable=step, types_=DrillStep),
        HasType(variable=step, types_=WaitStep),
    )
    assert isinstance(implication, Implies)
    assert entity(step).where(implication).tolist() == steps[2:]


def test_an_implication_has_no_operator_shortcut():
    value = variable(int, [1])
    with pytest.raises(TypeError):
        (value == 1) >> (value == 1)


def test_a_negated_implication_selects_what_violates_it(tools, steps):
    step = variable(WorkStep, steps)
    implication = implies(
        HasType(variable=step, types_=DrillStep), in_(step.tool, [tools[1]])
    )
    assert entity(step).where(not_(implication)).tolist() == steps[:1]


def test_an_implication_is_emitted_and_verbalized_as_its_disjunction():
    value = variable(int, [])
    antecedent, consequent = value > 1, value > 2
    disjunction = or_(not_(antecedent), consequent)
    context = ConditionEmissionContext(variable_names_by_id={value._id_: "value"})
    implication = implies(antecedent, consequent)
    assert ast_unparse_expression(
        ConditionSourceEmitter.emit_source(subject=implication, context=context)
    ) == ast_unparse_expression(
        ConditionSourceEmitter.emit_source(subject=disjunction, context=context)
    )
    assert verbalize_expression(implication) == verbalize_expression(disjunction)


# %% domains of generated fields


def test_a_part_of_the_type_is_chosen_among_the_collection(tools):
    plans = generated(
        choosing_tools(a(WorkPlan)(steps=[a(DrillStep)(), a(WaitStep)()]), tools)
    )
    assert {id(plan.steps[0].tool) for plan in plans} == {id(tool) for tool in tools}


def test_contains_gives_the_same_domain_as_in(tools):
    plan = a(WorkPlan)(steps=[a(DrillStep)()])
    step = variable_from(plan.steps)
    plan.where(
        for_all(
            step,
            implies(
                HasType(variable=step, types_=DrillStep), contains(tools, step.tool)
            ),
        )
    )
    assert [plan.steps[0].tool for plan in generated(plan)] == tools


def test_parts_choose_independently(tools):
    plans = generated(
        choosing_tools(a(WorkPlan)(steps=[a(DrillStep)(), a(DrillStep)()]), tools)
    )
    assert len(plans) == len(tools) ** 2


def test_a_plan_without_the_type_is_unaffected(tools):
    plans = generated(choosing_tools(a(WorkPlan)(steps=[a(WaitStep)()]), tools))
    assert [plan.steps[0].duration for plan in plans] == list(WaitingTime)


def test_a_part_reached_by_its_index_is_chosen_among_the_collection(tools):
    plan = a(WorkPlan)(steps=[a(DrillStep)()])
    plan.where(
        implies(
            HasType(variable=plan.steps[0], types_=DrillStep),
            in_(plan.steps[0].tool, tools),
        )
    )
    assert [plan.steps[0].tool for plan in generated(plan)] == tools


def test_the_matched_instance_itself_is_chosen_among_the_collections(tools):
    swap = a(SwapStep)()
    is_swap = HasType(variable=swap, types_=SwapStep)
    swap.where(
        and_(
            implies(is_swap, in_(swap.removed_tool, tools)),
            implies(is_swap, in_(swap.inserted_tool, tools)),
        )
    )
    assert len(generated(swap)) == len(tools) ** 2


def test_two_implications_for_one_field_leave_the_values_both_allow(tools):
    plan = choosing_tools(a(WorkPlan)(steps=[a(DrillStep)()]), tools)
    choosing_tools(plan, [tools[1]])
    assert [plan.steps[0].tool for plan in generated(plan)] == [tools[1]]


def test_an_optional_field_is_chosen_among_the_collection(tools):
    inspection = an(InspectionStep)()
    inspection.where(
        implies(
            HasType(variable=inspection, types_=InspectionStep),
            in_(inspection.spare_tool, [None, *tools]),
        )
    )
    assert [inspection.spare_tool for inspection in generated(inspection)] == [
        None,
        *tools,
    ]


def test_a_stated_value_outside_the_collection_is_refused(tools):
    plan = a(WorkPlan)(steps=[a(DrillStep)(tool=tools[0])])
    assert generated(choosing_tools(plan, [tools[1]])) == []


def test_a_disjunction_gives_no_domain(tools):
    plan = a(WorkPlan)(steps=[a(DrillStep)()])
    step = variable_from(plan.steps)
    implication = implies(
        HasType(variable=step, types_=DrillStep), in_(step.tool, tools)
    )
    plan.where(for_all(step, or_(implication, HasType(variable=step, types_=WaitStep))))
    with pytest.raises(UnstatedFieldCannotBeGenerated):
        generated(plan)


def test_any_iterable_is_a_collection_to_choose_among(tools):
    plans = generated(choosing_tools(a(WorkPlan)(steps=[a(DrillStep)()]), tuple(tools)))
    assert [plan.steps[0].tool for plan in plans] == tools


def test_the_where_conditions_of_any_query_imply_the_domain(tools, steps):
    step = variable(WorkStep, steps)
    query = entity(step).where(
        implies(HasType(variable=step, types_=DrillStep), in_(step.tool, tools))
    )
    query.build()
    [domain] = ImpliedDomain.from_conditions(
        conditions=query._where_expression_.conjuncts
    )
    assert domain.checked_variable._id_ == step._id_
    assert domain.checked_types is DrillStep
    assert domain.field_name == "tool"
    assert domain.values is tools


# %% selecting


def test_a_selecting_backend_reads_the_implication_as_a_condition(tools, steps):
    plans = [WorkPlan(steps=[step]) for step in steps]
    pattern = choosing_tools(a(WorkPlan)().from_(domain=plans), [tools[1]])
    assert list(pattern.evaluate(backend=EntityQueryLanguageBackend())) == plans[1:]


# %% the probabilistic backend


def test_an_implied_domain_truncates_the_model_like_a_stated_one():
    magnifications = [2.0, 3.0]
    implied = a(WorkPlan)(steps=[an(InspectionStep)(spare_tool=None)])
    step = variable_from(implied.steps)
    implied.where(
        for_all(
            step,
            implies(
                HasType(variable=step, types_=InspectionStep),
                in_(step.magnification, magnifications),
            ),
        )
    )
    stated = a(WorkPlan)(
        steps=[
            an(InspectionStep)(
                spare_tool=None, magnification=variable(float, magnifications)
            )
        ]
    )
    implied_parameters, stated_parameters = (
        UnderspecifiedParameters(statement=pattern) for pattern in (implied, stated)
    )
    assert list(stated_parameters.variables) != []
    assert implied_parameters.variables == stated_parameters.variables
    assert implied_parameters.truncation_assignments_from_where_conditions is None
    assert stated_parameters.truncation_assignments_from_krrood_variables != []
    assert (
        implied_parameters.truncation_assignments_from_krrood_variables
        == stated_parameters.truncation_assignments_from_krrood_variables
    )


def test_a_domain_that_a_stated_value_violates_is_not_dropped(tools):
    drill = a(DrillStep)(tool=tools[0], depth=1.0)
    drill.where(
        implies(HasType(variable=drill, types_=DrillStep), in_(drill.depth, [2.0, 3.0]))
    )
    with pytest.raises(WhereExpressionHasNoRandomEventRepresentation):
        list(drill.limit(n=1).evaluate(backend=ProbabilisticBackend()))
