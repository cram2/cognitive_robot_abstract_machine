"""
Tests of watching the grasps of a plan for whether they hold their objects, and of
diagnosing a grasp that does not.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field, fields

import numpy as np
import pytest

from coraplex.datastructures.enums import GraspOutcome
from coraplex.plans.executors import (
    KinematicallySimulatedPlanExecutor,
    PhysicallySimulatedPlanExecutor,
    PlanExecutor,
    RealRobotPlanExecutor,
)
from coraplex.plans.failure_diagnosis.causal_graph import (
    DeclaredCausalGraph,
    DeclaredVariable,
)
from coraplex.plans.failure_diagnosis.diagnosis import FailureDiagnoser
from coraplex.plans.failure_diagnosis.exceptions import (
    DeclaredCause,
    MissingCauseValue,
    GraspDidNotHoldObject,
)
from coraplex.plans.failures import ObjectNotHeld
from coraplex.plans.plan_transformation import PlanTransformation
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from coraplex.robot_plans.actions.core.pick_up import GraspingAction
from coraplex.robot_plans.actions.core.robot_body import (
    MoveFingersToWidthAction,
    ParkArmsAction,
)
from coraplex.robot_plans.plan_transformations import (
    CloseFingersToObjectWidth,
    WatchThatTheGraspHoldsItsObject,
)
from cramph.composites import Sequence
from cramph.context import StatechartContext
from cramph.node import StatechartNode
from cramph.nodes_for_testing import ConstTrueNode
from cramph.statechart import Statechart
from giskardpy.motion_statechart.monitors.grasp_monitors import (
    CancelBecauseObjectNotHeld,
    HoldingObject,
    StillGrasping,
)
from giskardpy.motion_statechart.tasks.gripper import MovesGripperToConfiguration
from krrood.parametrization.causal_relation import OutcomeEndpoint
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Pose3Dimensional,
    RotationMatrix,
)
from semantic_digital_twin.adapters.multi_sim import MujocoSim
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.datastructures.robots.gripper_configuration import (
    GripperConfiguration,
)
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.semantic_annotations.qualities.quality import (
    MaterialElasticity,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Milk,
    MilkCarton,
)
from semantic_digital_twin.specifications.connections import (
    Connection6DoFSpecification,
    FixedConnectionSpecification,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.semantic_annotations import (
    SemanticAnnotationWithRootSpecification,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.geometry import Scale
from semantic_digital_twin.world_description.world_entity import Body

from ...plan_running import perform_in_physics, robot_extensions
from ..conftest import physically_simulated_executor
from ...pytest_environment import runs_in_continuous_integration

# %% a plan grasping a carton


@dataclass(kw_only=True)
class ExecutorWatchingGrasps(KinematicallySimulatedPlanExecutor):
    """
    A kinematic executor that watches its grasps hold their objects, as a physically
    simulated or a real robot's executor does, although its fingers close past them.
    """

    plan_adaptations: list[PlanTransformation] = field(
        default_factory=lambda: [WatchThatTheGraspHoldsItsObject()], kw_only=True
    )


@dataclass(eq=False, repr=False, kw_only=True)
class GripperGoalNotMovingTheFingerJoints(ConstTrueNode, MovesGripperToConfiguration):
    """
    Brings a gripper into a configuration without a goal for its finger joints, as a
    gripper driven through an action server is.
    """

    @classmethod
    def create_gripper_goal(
        cls,
        *,
        configuration: GripperConfiguration,
        finger_stall_minimum_time: float | None = None,
        tolerate_finger_stall: bool = False,
    ) -> StatechartNode:
        return cls()


@pytest.fixture
def grasp_of_a_carton() -> tuple[GraspingAction, list]:
    """
    :return: An HSR's grasp of a milk carton from above, and the context extensions of
        its plans.
    """
    world = World()
    with world.modify_world():
        world.add_kinematic_structure_entity(
            kinematic_structure_entity=Body(name=PrefixedName(name="floor"))
        )
    hsrb = RobotSpecification(semantic_annotation_type=HSRB).spawn(world=world)
    milk = SemanticAnnotationWithRootSpecification(
        name="milk",
        semantic_annotation_type=Milk,
        root_specification=BodySpecification.box(
            name="milk",
            scale=Scale(x=0.07, y=0.07, z=0.2),
            parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=0.5, z=0.6
            ),
            connection_specification=Connection6DoFSpecification(),
        ),
    ).spawn(world=world)
    grasp = GraspingAction(
        grasp_candidate=GraspCandidate(
            graspable=milk,
            grasp_pose=Pose3Dimensional(
                orientation=RotationMatrix.from_rpy(pitch=np.pi / 2).quaternion,
                reference_frame=milk.root,
            ),
        ),
        arm=hsrb.all_arms[0],
    )
    return grasp, robot_extensions(hsrb)


def executor_with_grasp(
    executor_type: type[KinematicallySimulatedPlanExecutor],
    grasp: GraspingAction,
    extensions: list,
) -> tuple[KinematicallySimulatedPlanExecutor, Statechart]:
    """
    :return: An executor of ``executor_type`` in the world of ``grasp``, and a
        statechart in its context holding ``grasp``.
    """
    executor = executor_type(
        context=StatechartContext.with_extensions(
            world=grasp.grasp_candidate.graspable.root._world, extensions=extensions
        )
    )
    statechart = Statechart(context=executor.context)
    statechart.add_node(node=grasp)
    return executor, statechart


def prepared_statechart(
    executor_type: type[KinematicallySimulatedPlanExecutor],
    grasp: GraspingAction,
    extensions: list,
) -> Statechart:
    """
    :return: The statechart of ``grasp``, prepared by an executor of
        ``executor_type``.
    """
    executor, statechart = executor_with_grasp(executor_type, grasp, extensions)
    executor.prepare(statechart=statechart)
    return statechart


# %% watching the grasps


def test_a_grasp_is_watched_from_its_closing_step_for_its_objects_width(
    grasp_of_a_carton,
) -> None:
    grasp, extensions = grasp_of_a_carton

    statechart = prepared_statechart(ExecutorWatchingGrasps, grasp, extensions)

    [still_grasping] = [
        node for node in statechart.nodes if isinstance(node, StillGrasping)
    ]
    closing_step = CloseFingersToObjectWidth.closing_step(plan_node=grasp)
    assert (
        still_grasping.two_finger_gripper,
        still_grasping.object_width,
        still_grasping.closing_step,
    ) == (
        grasp.arm.end_effector,
        grasp.grasp_candidate.width_along_closing_axis,
        closing_step,
    )


def test_a_watched_grasp_is_also_watched_for_when_it_first_held(
    grasp_of_a_carton,
) -> None:
    grasp, extensions = grasp_of_a_carton

    statechart = prepared_statechart(ExecutorWatchingGrasps, grasp, extensions)

    [still_grasping] = [
        node for node in statechart.nodes if isinstance(node, StillGrasping)
    ]
    [holding] = [node for node in statechart.nodes if isinstance(node, HoldingObject)]
    assert holding.still_grasping is still_grasping


def test_a_grasp_closed_without_a_finger_joint_goal_is_watched_from_its_closing_step(
    grasp_of_a_carton,
) -> None:
    grasp, extensions = grasp_of_a_carton
    grasp.gripper_goal_type = GripperGoalNotMovingTheFingerJoints

    statechart = prepared_statechart(ExecutorWatchingGrasps, grasp, extensions)

    [still_grasping] = [
        node for node in statechart.nodes if isinstance(node, StillGrasping)
    ]
    assert still_grasping.closing_step is grasp.nodes[-1]


def test_a_grasp_of_an_object_without_collision_is_not_watched(
    grasp_of_a_carton,
) -> None:
    """
    An object without collision shapes has no width to tell holding it from missing it.
    """
    grasp, extensions = grasp_of_a_carton
    root = grasp.grasp_candidate.graspable.root
    root.collision = ShapeCollection(shapes=[], reference_frame=root)

    statechart = prepared_statechart(ExecutorWatchingGrasps, grasp, extensions)

    assert [node for node in statechart.nodes if isinstance(node, StillGrasping)] == []


def test_a_kinematic_executor_watches_no_grasp(grasp_of_a_carton) -> None:
    """
    Kinematically simulated fingers close past what they grasp, so nothing is watched.
    """
    grasp, extensions = grasp_of_a_carton

    statechart = prepared_statechart(
        KinematicallySimulatedPlanExecutor, grasp, extensions
    )

    assert not any(isinstance(node, StillGrasping) for node in statechart.nodes)


@pytest.mark.parametrize(
    "executor_type", [PhysicallySimulatedPlanExecutor, RealRobotPlanExecutor]
)
def test_an_executor_whose_fingers_stop_at_objects_watches_grasps(
    executor_type: type[PlanExecutor],
) -> None:
    [plan_adaptations] = [
        executor_field.default_factory()
        for executor_field in fields(executor_type)
        if executor_field.name == "plan_adaptations"
    ]

    assert [
        adaptation
        for adaptation in plan_adaptations
        if isinstance(adaptation, WatchThatTheGraspHoldsItsObject)
    ] == [WatchThatTheGraspHoldsItsObject()]


def test_an_executor_in_physics_told_not_to_watch_grasps_watches_none(
    grasp_of_a_carton,
) -> None:
    grasp, extensions = grasp_of_a_carton
    executor = physically_simulated_executor(extensions, watches_grasps=False)
    statechart = Statechart(context=executor.context)
    statechart.add_node(node=grasp)

    executor.prepare(statechart=statechart)

    assert not any(isinstance(node, StillGrasping) for node in statechart.nodes)


def test_the_watch_of_a_grasp_is_not_part_of_the_plan(grasp_of_a_carton) -> None:
    """
    The monitors watching a grasp run next to the plan, so the plan ends without them.
    """
    grasp, extensions = grasp_of_a_carton
    executor, statechart = executor_with_grasp(
        ExecutorWatchingGrasps, grasp, extensions
    )

    executor.prepare(statechart=statechart)

    assert executor.plan_nodes == [grasp]


def test_the_watch_of_a_grasp_runs_at_the_top_level_to_outlive_the_grasp(
    grasp_of_a_carton,
) -> None:
    """
    The monitors watching a grasp belong to no node of the plan, so ending the grasp
    does not end them: they still watch while the object is lifted and carried.
    """
    grasp, extensions = grasp_of_a_carton

    statechart = prepared_statechart(ExecutorWatchingGrasps, grasp, extensions)

    watch = [
        node
        for node in statechart.nodes
        if isinstance(node, (StillGrasping, HoldingObject, CancelBecauseObjectNotHeld))
    ]
    assert [node.parent_node for node in watch] == [None, None, None]


# %% what decides whether a grasp holds its object


def test_an_action_declares_no_causal_relations_unless_it_knows_some() -> None:
    assert NavigateAction.causal_relations == []


def test_a_grasp_holds_its_object_depending_on_where_it_closes_and_the_objects_material() -> (
    None
):
    held = OutcomeEndpoint(outcome=GraspOutcome.OBJECT_HELD)

    assert {
        relation.first.name
        for relation in GraspingAction.causal_relations
        if relation.second == held
    } == {
        "GraspingAction.grasp_candidate.grasp_pose",
        "GraspingAction.grasp_candidate.graspable.mass",
        "GraspingAction.grasp_candidate.graspable.material_elasticity",
        "GraspingAction.grasp_candidate.graspable.root.sliding_friction",
        "GraspingAction.max_grasp_closing_velocity",
    }


def declared_causes_of_holding(grasp: GraspingAction) -> list[DeclaredCause]:
    """
    :return: The declared causes of ``grasp`` holding its object, among the relations
        the actions of its statechart declare.
    """
    return DeclaredCause.from_graph(
        graph=DeclaredCausalGraph.from_statechart(statechart=grasp.statechart),
        effect=DeclaredCausalGraph.variable_of(
            action=grasp, endpoint=OutcomeEndpoint(outcome=GraspOutcome.OBJECT_HELD)
        ),
    )


def test_the_mass_density_of_the_grasped_object_acts_on_holding_it_through_its_mass(
    grasp_of_a_carton,
) -> None:
    grasp, extensions = grasp_of_a_carton
    _, statechart = executor_with_grasp(
        KinematicallySimulatedPlanExecutor, grasp, extensions
    )
    graph = DeclaredCausalGraph.from_statechart(statechart=statechart)
    [mass_density] = [
        variable
        for variable in graph.nodes()
        if variable.endpoint.name
        == "GraspingAction.grasp_candidate.graspable.mass_density"
    ]

    assert (
        [successor.endpoint.name for successor in graph.successors(node=mass_density)],
        mass_density
        in graph.causes_of(
            effect=DeclaredVariable(
                action=grasp,
                endpoint=OutcomeEndpoint(outcome=GraspOutcome.OBJECT_HELD),
            )
        ),
    ) == (["GraspingAction.grasp_candidate.graspable.mass"], True)


def test_the_same_variable_of_two_grasps_is_two_variables(grasp_of_a_carton) -> None:
    grasp, extensions = grasp_of_a_carton
    other_grasp = GraspingAction(grasp_candidate=grasp.grasp_candidate, arm=grasp.arm)
    _, statechart = executor_with_grasp(
        KinematicallySimulatedPlanExecutor, grasp, extensions
    )
    statechart.add_node(node=other_grasp)
    graph = DeclaredCausalGraph.from_statechart(statechart=statechart)
    held = OutcomeEndpoint(outcome=GraspOutcome.OBJECT_HELD)

    assert [
        {
            cause.action
            for cause in graph.causes_of(
                effect=DeclaredVariable(action=action, endpoint=held)
            )
        }
        for action in (grasp, other_grasp)
    ] == [{grasp}, {other_grasp}]


def test_the_squeeze_of_closing_the_fingers_acts_on_whether_its_grasp_holds(
    grasp_of_a_carton,
) -> None:
    grasp, extensions = grasp_of_a_carton
    _, statechart = executor_with_grasp(
        KinematicallySimulatedPlanExecutor, grasp, extensions
    )
    CloseFingersToObjectWidth().apply(plan_node=grasp)
    [closing] = [
        node for node in grasp.descendants if isinstance(node, MoveFingersToWidthAction)
    ]
    [squeeze] = MoveFingersToWidthAction.causal_relations
    graph = DeclaredCausalGraph.from_statechart(statechart=statechart)

    assert graph.successors(
        node=DeclaredVariable(action=closing, endpoint=squeeze.first)
    ) == [DeclaredVariable(action=grasp, endpoint=squeeze.second)]


def test_closing_the_fingers_holds_the_object_depending_on_the_squeeze() -> None:
    [relation] = MoveFingersToWidthAction.causal_relations

    assert (relation.first.name, relation.second) == (
        "MoveFingersToWidthAction.squeeze",
        OutcomeEndpoint(outcome=GraspOutcome.OBJECT_HELD),
    )


def test_the_declared_causes_read_the_grasped_objects_values(
    grasp_of_a_carton,
) -> None:
    grasp, extensions = grasp_of_a_carton
    executor_with_grasp(KinematicallySimulatedPlanExecutor, grasp, extensions)
    milk = grasp.grasp_candidate.graspable

    assert {
        cause.endpoint.variable_name: (cause.bearer_name, cause.value)
        for cause in declared_causes_of_holding(grasp)
    } == {
        "grasp_pose": ("GraspCandidate", grasp.grasp_candidate.grasp_pose),
        "mass": (str(milk.name), milk.mass),
        "mass_density": (str(milk.name), milk.mass_density),
        "material_elasticity": (str(milk.name), milk.material_elasticity),
        "sliding_friction": (str(milk.root.name), milk.root.sliding_friction),
        "max_grasp_closing_velocity": (
            str(grasp.name),
            grasp.max_grasp_closing_velocity,
        ),
    }


def test_a_cause_that_is_a_pose_reads_as_its_position_in_its_frame(
    grasp_of_a_carton,
) -> None:
    grasp, _ = grasp_of_a_carton
    milk = grasp.grasp_candidate.graspable
    pose = Pose3Dimensional.from_xyz_rpy(
        x=0.01, y=0.02, z=0.03, reference_frame=milk.root
    )

    assert (
        DeclaredCause.describe_value(value=pose)
        == f"(1.0, 2.0, 3.0) cm from the origin of {milk.root.name}"
    )


def test_a_grasp_of_milk_in_its_carton_is_decided_by_the_elasticity_of_the_carton(
    grasp_of_a_carton,
) -> None:
    grasp, extensions = grasp_of_a_carton
    milk = grasp.grasp_candidate.graspable
    world = milk.root._world
    with world.modify_world():
        carton = MilkCarton(root=milk.root)
        world.add_semantic_annotation(semantic_annotation=carton)
    milk.carton = carton
    grasp.grasp_candidate = milk.grasp_candidates()[0]
    executor_with_grasp(KinematicallySimulatedPlanExecutor, grasp, extensions)
    causes = {
        cause.endpoint.variable_name: cause
        for cause in declared_causes_of_holding(grasp)
    }

    assert causes["material_elasticity"].value == MaterialElasticity.paperboard


def test_a_cause_without_a_value_says_whether_it_is_unset_or_unknown(
    grasp_of_a_carton,
) -> None:
    grasp, extensions = grasp_of_a_carton
    executor_with_grasp(KinematicallySimulatedPlanExecutor, grasp, extensions)
    causes = {
        cause.endpoint.variable_name: cause
        for cause in declared_causes_of_holding(grasp)
    }
    elasticity = causes["material_elasticity"]
    velocity = causes["max_grasp_closing_velocity"]

    assert (
        (elasticity.value, str(elasticity).endswith(str(elasticity.missing_value))),
        (velocity.value, str(velocity).endswith(str(velocity.missing_value))),
        elasticity.missing_value,
        velocity.missing_value,
    ) == (
        (None, True),
        (None, True),
        MissingCauseValue.QUALITY_NOT_DESCRIBED,
        MissingCauseValue.PARAMETER_NOT_SET,
    )


# %% diagnosing an object not held


def diagnosis_of_closing_past(
    grasp: GraspingAction, extensions: list
) -> tuple[ObjectNotHeld, GraspDidNotHoldObject]:
    """
    Kinematic fingers close past the carton they grasp, which an executor whose fingers
    stop at objects reads as them not holding it.

    :return: The failure of the plan and its diagnosis.
    """
    executor, statechart = executor_with_grasp(
        ExecutorWatchingGrasps, grasp, extensions
    )
    executor.compile(statechart=statechart)
    outcome = executor.attempt()
    [diagnosis] = FailureDiagnoser.from_statechart(
        statechart=statechart
    ).diagnose_failure(failure=outcome.failure)
    return outcome.failure, diagnosis


def test_an_object_not_held_is_blamed_on_the_closing_step_with_its_declared_causes(
    grasp_of_a_carton,
) -> None:
    grasp, extensions = grasp_of_a_carton

    failure, diagnosis = diagnosis_of_closing_past(grasp, extensions)

    closing_step = CloseFingersToObjectWidth.closing_step(plan_node=grasp)
    assert (
        type(failure),
        type(diagnosis),
        [root.causing_run.node for root in diagnosis.root_causes],
        diagnosis.grasp,
        [cause.endpoint for cause in diagnosis.declared_causes],
    ) == (
        ObjectNotHeld,
        GraspDidNotHoldObject,
        [closing_step],
        grasp,
        [cause.endpoint for cause in declared_causes_of_holding(grasp)],
    )


def test_fingers_closing_past_the_object_within_the_grasp_never_held_it(
    grasp_of_a_carton,
) -> None:
    grasp, extensions = grasp_of_a_carton

    _, diagnosis = diagnosis_of_closing_past(grasp, extensions)

    assert diagnosis.never_held


def test_a_cause_acting_through_another_is_listed_under_it(grasp_of_a_carton) -> None:
    grasp, extensions = grasp_of_a_carton
    _, diagnosis = diagnosis_of_closing_past(grasp, extensions)
    [mass] = [
        cause
        for cause in diagnosis.declared_causes
        if cause.endpoint.variable_name == "mass"
    ]
    [mass_density] = [
        cause
        for cause in diagnosis.declared_causes
        if cause.endpoint.variable_name == "mass_density"
    ]

    lines = DeclaredCause.describe_causes_of(
        effect=OutcomeEndpoint(outcome=GraspOutcome.OBJECT_HELD),
        causes=diagnosis.declared_causes,
        depth=0,
    )

    assert lines[lines.index(f"- {mass}") + 1] == f"    - {mass_density}"


# %% watching a grasp in physics


@pytest.fixture
def hsrb_before_a_box_on_a_table() -> Iterator[tuple[HSRB, Milk, MujocoSim]]:
    """
    :return: An HSRB in a stepped MuJoCo simulation, before a table with a box 6 cm
        across standing on it, and the simulation, stopped once the test ends.
    """
    world = World()
    with world.modify_world():
        world.add_kinematic_structure_entity(
            kinematic_structure_entity=Body(name=PrefixedName(name="floor"))
        )
    hsrb = RobotSpecification(semantic_annotation_type=HSRB).spawn(world=world)
    BodySpecification.box(
        name="table",
        scale=Scale(x=0.4, y=0.6, z=0.6),
        parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=0.75, z=0.3
        ),
        connection_specification=FixedConnectionSpecification(),
    ).spawn(world=world)
    box = SemanticAnnotationWithRootSpecification(
        name="box",
        semantic_annotation_type=Milk,
        root_specification=BodySpecification.box(
            name="box",
            scale=Scale(x=0.06, y=0.06, z=0.15),
            parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=0.6, z=0.676
            ),
            connection_specification=Connection6DoFSpecification(),
        ),
    ).spawn(world=world)
    simulation = MujocoSim(world=world, headless=True)
    simulation.start_stepped_simulation()
    yield hsrb, box, simulation
    simulation.stop_simulation()


@pytest.mark.skipif(
    not runs_in_continuous_integration(), reason="MuJoCo tests only run in CI"
)
def test_in_physics_the_hsrbs_fingertips_closed_on_a_box_stand_as_far_apart_as_it_is_wide(
    hsrb_before_a_box_on_a_table,
) -> None:
    """
    In MuJoCo, once the HSRB has closed its fingers on a box from the front, the gap the
    watch of the grasp reads between its fingertips is the box's width, less the few
    millimetres MuJoCo lets two touching bodies sink into each other.
    """
    hsrb, box, simulation = hsrb_before_a_box_on_a_table
    [arm] = hsrb.all_arms
    grasp = GraspingAction(
        grasp_candidate=GraspCandidate(
            graspable=box,
            grasp_pose=Pose3Dimensional(
                orientation=RotationMatrix.from_rpy(pitch=np.pi / 2).quaternion,
                reference_frame=box.root,
            ),
        ),
        arm=arm,
    )

    perform_in_physics(
        Sequence(nodes=[ParkArmsAction(arms=hsrb.all_arms), grasp]),
        robot_extensions(hsrb),
        simulation,
    )

    assert arm.end_effector.fingertips.separation == pytest.approx(
        box.root.collision.shapes[0].scale.y, abs=0.006
    )
