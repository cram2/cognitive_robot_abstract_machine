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
from krrood.entity_query_language.query.match import Match
from krrood.entity_query_language.source_emission import (
    ConditionEmissionContext,
    ConditionSourceEmitter,
)
from krrood.entity_query_language.verbalization.pipeline import verbalize_expression

from ..dataset.plan_step_grippers import GripperRack
from ..dataset.plan_steps import (
    GraspStep,
    Gripper,
    Heading,
    LiftHeight,
    LiftStep,
    PlanStep,
    RegraspStep,
    StepPlan,
    TurnSpeed,
    TurnStep,
)

# %% fixtures


@pytest.fixture
def rack() -> GripperRack:
    return GripperRack()


@pytest.fixture
def steps(rack) -> list[PlanStep]:
    """
    A grasp with each gripper of the rack, and a step that has no gripper.
    """
    return [
        GraspStep(gripper=rack.low_gripper),
        GraspStep(gripper=rack.high_gripper),
        LiftStep(lift_height=next(iter(LiftHeight))),
    ]


def generated(pattern: Match) -> list:
    """
    :return: The instances generated for the pattern by enumeration.
    """
    return list(pattern.evaluate(backend=EntityQueryLanguageGenerativeBackend()))


def choosing_grippers(pattern: Match, grippers: list[Gripper]) -> Match:
    """
    :return: The pattern of a plan, in which every grasp has one of the grippers.
    """
    step = variable_from(pattern.steps)
    return pattern.where(
        for_all(
            step,
            HasType(variable=step, types_=GraspStep) >> in_(step.gripper, grippers),
        )
    )


# %% the operator


@pytest.mark.parametrize("antecedent", [True, False])
@pytest.mark.parametrize("consequent", [True, False])
def test_an_implication_fails_only_where_the_antecedent_alone_holds(
    antecedent, consequent
):
    value = variable(int, [1])
    condition = (value == (1 if antecedent else 2)) >> (
        value == (1 if consequent else 2)
    )
    assert bool(entity(value).where(condition).tolist()) is (
        not antecedent or consequent
    )


def test_the_consequent_is_evaluated_only_where_the_antecedent_holds(rack, steps):
    step = variable(PlanStep, steps)
    selected = (
        entity(step)
        .where(
            HasType(variable=step, types_=GraspStep)
            >> (step.gripper.mount_height > rack.low_gripper.mount_height)
        )
        .tolist()
    )
    assert selected == steps[1:]


def test_the_factory_and_the_operator_build_the_same_condition(steps):
    step = variable(PlanStep, steps)
    antecedent = HasType(variable=step, types_=GraspStep)
    consequent = HasType(variable=step, types_=LiftStep)
    for implication in (antecedent >> consequent, implies(antecedent, consequent)):
        assert isinstance(implication, Implies)
        assert entity(step).where(implication).tolist() == steps[2:]


def test_a_negated_implication_selects_what_violates_it(rack, steps):
    step = variable(PlanStep, steps)
    implication = HasType(variable=step, types_=GraspStep) >> in_(
        step.gripper, [rack.high_gripper]
    )
    assert entity(step).where(not_(implication)).tolist() == steps[:1]


def test_an_implication_is_emitted_and_verbalized_as_its_disjunction():
    value = variable(int, [])
    antecedent, consequent = value > 1, value > 2
    disjunction = or_(not_(antecedent), consequent)
    context = ConditionEmissionContext(variable_names_by_id={value._id_: "value"})
    implication = antecedent >> consequent
    assert ast_unparse_expression(
        ConditionSourceEmitter.emit_source(subject=implication, context=context)
    ) == ast_unparse_expression(
        ConditionSourceEmitter.emit_source(subject=disjunction, context=context)
    )
    assert verbalize_expression(implication) == verbalize_expression(disjunction)


# %% domains of generated fields


def test_a_part_of_the_type_is_chosen_among_the_collection(rack):
    plans = generated(
        choosing_grippers(
            a(StepPlan)(steps=[a(GraspStep)(), a(LiftStep)()]), rack.grippers
        )
    )
    assert {id(plan.steps[0].gripper) for plan in plans} == {
        id(gripper) for gripper in rack.grippers
    }


def test_contains_gives_the_same_domain_as_in(rack):
    plan = a(StepPlan)(steps=[a(GraspStep)()])
    step = variable_from(plan.steps)
    plan.where(
        for_all(
            step,
            HasType(variable=step, types_=GraspStep)
            >> contains(rack.grippers, step.gripper),
        )
    )
    assert [plan.steps[0].gripper for plan in generated(plan)] == rack.grippers


def test_parts_choose_independently(rack):
    plans = generated(
        choosing_grippers(
            a(StepPlan)(steps=[a(GraspStep)(), a(GraspStep)()]), rack.grippers
        )
    )
    assert len(plans) == len(rack.grippers) ** 2


def test_a_plan_without_the_type_is_unaffected(rack):
    plans = generated(
        choosing_grippers(a(StepPlan)(steps=[a(LiftStep)()]), rack.grippers)
    )
    assert [plan.steps[0].lift_height for plan in plans] == list(LiftHeight)


def test_a_part_reached_by_its_index_is_chosen_among_the_collection(rack):
    plan = a(StepPlan)(steps=[a(GraspStep)()])
    plan.where(
        HasType(variable=plan.steps[0], types_=GraspStep)
        >> in_(plan.steps[0].gripper, rack.grippers)
    )
    assert [plan.steps[0].gripper for plan in generated(plan)] == rack.grippers


def test_the_matched_instance_itself_is_chosen_among_the_collections(rack):
    regrasp = a(RegraspStep)()
    is_regrasp = HasType(variable=regrasp, types_=RegraspStep)
    regrasp.where(
        and_(
            is_regrasp >> in_(regrasp.releasing_gripper, rack.grippers),
            is_regrasp >> in_(regrasp.taking_gripper, rack.grippers),
        )
    )
    assert len(generated(regrasp)) == len(rack.grippers) ** 2


def test_two_implications_for_one_field_leave_the_values_both_allow(rack):
    plan = choosing_grippers(a(StepPlan)(steps=[a(GraspStep)()]), rack.grippers)
    choosing_grippers(plan, [rack.high_gripper])
    assert [plan.steps[0].gripper for plan in generated(plan)] == [rack.high_gripper]


def test_an_optional_field_is_chosen_among_the_collection(rack):
    turn = a(TurnStep)(heading=Heading(), speed=TurnSpeed.SLOW, signal=None)
    turn.where(
        HasType(variable=turn, types_=TurnStep)
        >> in_(turn.watched_gripper, [None, *rack.grippers])
    )
    assert [turn.watched_gripper for turn in generated(turn)] == [None, *rack.grippers]


def test_a_stated_value_outside_the_collection_is_refused(rack):
    plan = a(StepPlan)(steps=[a(GraspStep)(gripper=rack.low_gripper)])
    assert generated(choosing_grippers(plan, [rack.high_gripper])) == []


def test_a_disjunction_gives_no_domain(rack):
    plan = a(StepPlan)(steps=[a(GraspStep)()])
    step = variable_from(plan.steps)
    implication = HasType(variable=step, types_=GraspStep) >> in_(
        step.gripper, rack.grippers
    )
    plan.where(for_all(step, or_(implication, HasType(variable=step, types_=LiftStep))))
    with pytest.raises(UnstatedFieldCannotBeGenerated):
        generated(plan)


# %% selecting


def test_a_selecting_backend_reads_the_implication_as_a_condition(rack, steps):
    plans = [StepPlan(steps=[step]) for step in steps]
    pattern = choosing_grippers(a(StepPlan)().from_(domain=plans), [rack.high_gripper])
    assert list(pattern.evaluate(backend=EntityQueryLanguageBackend())) == plans[1:]
