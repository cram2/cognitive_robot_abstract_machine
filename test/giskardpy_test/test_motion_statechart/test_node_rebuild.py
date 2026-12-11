"""
Tests of what is kept when nodes are built anew.
"""

from __future__ import annotations

from cramph.context import StatechartContext
from cramph.statechart import Statechart
from krrood_spatial_math.spatial_types import Point3Dimensional, Pose3Dimensional
from semantic_digital_twin.world import World

from giskardpy.motion_statechart.monitors.progress_monitors import (
    NoMonitoredTaskApproachingItsGoal,
)
from giskardpy.motion_statechart.tasks.cartesian_tasks import (
    CartesianPose,
    CartesianPosition,
)

from ...cramph_test.test_statechart.node_rebuild import RebuildLeavingNodesOut
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain

# %% helpers


def _task_moving_the_bot(world: World, name: str) -> CartesianPosition:
    """
    :return: A task moving the cylinder bot to the origin of the world.
    """
    return CartesianPosition(
        name=name,
        kinematic_chain=KinematicChain(
            root=world.root,
            tip=world.get_kinematic_structure_entity_by_name(name="bot"),
        ),
        goal_point=Point3Dimensional(0, 0, 0, reference_frame=world.root),
    )


# %% building a node anew


def test_a_monitor_watching_tasks_watches_those_built_anew_that_are_not_left_out(
    cylinder_bot_world: World,
) -> None:
    kept = _task_moving_the_bot(cylinder_bot_world, "kept")
    left_out = _task_moving_the_bot(cylinder_bot_world, "left_out")
    rebuild = RebuildLeavingNodesOut(left_out=[left_out])

    rebuilt = rebuild.rebuilt(
        node=NoMonitoredTaskApproachingItsGoal(monitored_tasks=[kept, left_out])
    )

    assert rebuilt.monitored_tasks == [rebuild.built[kept]]


def test_a_monitor_watching_only_tasks_left_out_is_left_out(
    cylinder_bot_world: World,
) -> None:
    left_out = _task_moving_the_bot(cylinder_bot_world, "left_out")
    rebuild = RebuildLeavingNodesOut(left_out=[left_out])

    rebuilt = rebuild.rebuilt(
        node=NoMonitoredTaskApproachingItsGoal(monitored_tasks=[left_out])
    )

    assert rebuilt is None


def test_a_pose_goal_built_anew_holds_the_nodes_it_was_handed_built_anew(
    cylinder_bot_world: World,
) -> None:
    """
    A pose goal handed a task to run beside its position and orientation tasks, built
    anew once it joined a statechart, is handed that task built anew; it creates its own
    position and orientation tasks again when it joins a statechart.
    """
    goal = CartesianPose(
        kinematic_chain=KinematicChain(
            root=cylinder_bot_world.root,
            tip=cylinder_bot_world.get_kinematic_structure_entity_by_name(name="bot"),
        ),
        goal_pose=Pose3Dimensional.from_xyz_rpy(
            x=1, reference_frame=cylinder_bot_world.root
        ),
    )
    handed = _task_moving_the_bot(cylinder_bot_world, "handed")
    goal.add_node(node=handed)
    Statechart(context=StatechartContext(world=cylinder_bot_world)).add_node(node=goal)
    rebuild = RebuildLeavingNodesOut()

    rebuilt = rebuild.rebuilt(node=goal)

    assert rebuilt.nodes == [rebuild.built[handed]]
