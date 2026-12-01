"""
Tests of watching the grasps of a plan for the objects they drop.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from coraplex.datastructures.enums import GraspOutcome
from coraplex.plans.executors import KinematicallySimulatedPlanExecutor
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from coraplex.robot_plans.actions.core.pick_up import GraspingAction
from coraplex.robot_plans.plan_transformations import CloseFingersToObjectWidth
from cramph.context import StatechartContext
from cramph.statechart import Statechart
from giskardpy.motion_statechart.monitors.grasp_monitors import StillGrasping
from krrood.parametrization.causal_relation import OutcomeEndpoint, PropertyEndpoint
from krrood.patterns.classproperty import classproperty
from krrood_spatial_math.spatial_types import Pose, RotationMatrix
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.semantic_annotations.semantic_annotations import Milk
from semantic_digital_twin.specifications.connections import (
    Connection6DoFSpecification,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.semantic_annotations import (
    SemanticAnnotationWithRootSpecification,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import Scale
from semantic_digital_twin.world_description.world_entity import Body

from ...plan_running import robot_extensions

# %% a plan grasping a carton


@dataclass(kw_only=True)
class ExecutorWhoseFingersStopAtObjects(KinematicallySimulatedPlanExecutor):
    """
    A kinematic executor that reads a grasped object as stopping the fingers, as a
    physically simulated or a real robot's executor does.
    """

    @classproperty
    def grasped_objects_stop_fingers(cls) -> bool:
        return True


@pytest.fixture
def grasp_of_a_carton() -> tuple[GraspingAction, list]:
    """
    :return: An HSR's grasp of a milk carton from above, and the context extensions of
        its plans.
    """
    world = World()
    with world.modify_world():
        world.add_kinematic_structure_entity(Body(name=PrefixedName("floor")))
    hsrb = RobotSpecification(HSRB).spawn(world)
    milk = SemanticAnnotationWithRootSpecification(
        name="milk",
        semantic_annotation_type=Milk,
        root_specification=BodySpecification.box(
            "milk",
            Scale(0.07, 0.07, 0.2),
            connection_specification=Connection6DoFSpecification(),
        ),
    ).spawn(world)
    grasp = GraspingAction(
        grasp_candidate=GraspCandidate(
            milk,
            Pose(
                orientation=RotationMatrix.from_rpy(pitch=np.pi / 2).quaternion,
                reference_frame=milk.root,
            ),
        ),
        arm=hsrb.all_arms[0],
    )
    return grasp, robot_extensions(hsrb)


def prepared_statechart(
    executor_type: type[KinematicallySimulatedPlanExecutor],
    grasp: GraspingAction,
    extensions: list,
) -> Statechart:
    """
    :return: The statechart of ``grasp``, prepared by an executor of
        ``executor_type``.
    """
    executor = executor_type(
        context=StatechartContext.with_extensions(
            world=grasp.grasp_candidate.graspable.root._world, extensions=extensions
        )
    )
    statechart = Statechart(context=executor.context)
    statechart.add_node(node=grasp)
    executor.prepare(statechart=statechart)
    return statechart


# %% watching the grasps


def test_a_grasp_is_watched_from_its_closing_step_for_its_objects_width(
    grasp_of_a_carton,
) -> None:
    grasp, extensions = grasp_of_a_carton

    statechart = prepared_statechart(
        ExecutorWhoseFingersStopAtObjects, grasp, extensions
    )

    [still_grasping] = [
        node for node in statechart.nodes if isinstance(node, StillGrasping)
    ]
    closing_step = CloseFingersToObjectWidth.closing_step(plan_node=grasp)
    assert (
        still_grasping.two_finger_gripper,
        still_grasping.object_width,
        still_grasping.start_condition.statechart_node,
        still_grasping.start_condition.predicate,
    ) == (
        grasp.arm.end_effector,
        grasp.grasp_candidate.width_along_closing_axis,
        closing_step,
        closing_step.is_succeeded.predicate,
    )


def test_a_kinematic_executor_watches_no_grasp(grasp_of_a_carton) -> None:
    """
    Kinematically simulated fingers close past what they grasp, so nothing is watched.
    """
    grasp, extensions = grasp_of_a_carton

    statechart = prepared_statechart(
        KinematicallySimulatedPlanExecutor, grasp, extensions
    )

    assert not any(isinstance(node, StillGrasping) for node in statechart.nodes)


# %% what decides whether a grasp keeps its object


def test_an_action_declares_no_causal_relations_unless_it_knows_some() -> None:
    assert NavigateAction.causal_relations == []


def test_a_grasps_object_stays_grasped_depending_on_its_mass_friction_and_the_closing_speed() -> (
    None
):
    assert {
        (relation.first.name, relation.second)
        for relation in GraspingAction.causal_relations
    } == {
        (cause, OutcomeEndpoint(outcome=GraspOutcome.OBJECT_STAYED_GRASPED))
        for cause in (
            "GraspingAction.grasp_candidate.graspable.mass",
            "GraspingAction.grasp_candidate.graspable.root.sliding_friction",
            "GraspingAction.max_grasp_closing_velocity",
        )
    }


def test_the_declared_computed_causes_read_the_grasped_objects_values(
    grasp_of_a_carton,
) -> None:
    grasp, _ = grasp_of_a_carton
    milk = grasp.grasp_candidate.graspable

    assert {
        relation.first.name: relation.first.value_of(instance=grasp)
        for relation in GraspingAction.causal_relations
        if isinstance(relation.first, PropertyEndpoint)
    } == {
        "GraspingAction.grasp_candidate.graspable.mass": milk.mass,
        "GraspingAction.grasp_candidate.graspable.root.sliding_friction": (
            milk.root.sliding_friction
        ),
    }
