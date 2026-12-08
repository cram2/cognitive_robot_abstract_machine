"""
Pouring demo: a PR2 pours from a cup held in its right gripper into a bowl on the
apartment kitchen counter.
"""

from experiments.tool_based_actions.simple_demo.demo_world import (
    BASE_POSITION_XYZ,
    BOWL_COLOR,
    CUP_COLOR,
    POUR_MOUNT,
    TARGET_POSITION_XYZ,
    parse_object,
)
from semantic_digital_twin.datastructures.definitions import GripperState, TorsoState
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Bowl,
    PouringCup,
)
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional

from coraplex.robot_plans.actions.composite.tool_based import PouringAction
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from coraplex.robot_plans.actions.core.robot_body import (
    MoveTorsoAction,
    ParkArmsAction,
    SetGripperAction,
)
from coraplex.testing import attach_tool, setup_world, selected_visualizations
from coraplex.plans.context_extensions import RobotAccess
from coraplex.demonstrations import RobotDemonstrationRosSession
from cramph.context import StatechartContext
from coraplex.plans.executors import KinematicallySimulatedPlanExecutor
from cramph.statechart import Statechart
from cramph.composites import Sequence


def main() -> None:
    """
    Build the demo world and run the plan on the simulated robot.
    """
    world = setup_world()

    bowl_world = parse_object("bowl.stl", color=BOWL_COLOR)
    with world.modify_world():
        world.merge_world_at_pose(
            other=bowl_world,
            pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_quaternion(
                pos_x=TARGET_POSITION_XYZ[0],
                pos_y=TARGET_POSITION_XYZ[1],
                pos_z=TARGET_POSITION_XYZ[2],
                reference_frame=world.root,
            ),
        )
    pr2 = PR2.from_world(world=world)

    cup_body = attach_tool(
        world,
        pr2.right_arm,
        parse_object("jeroen_cup.stl", color=CUP_COLOR),
        POUR_MOUNT,
    )
    bowl_body = world.get_body_by_name(name="bowl.stl")

    cup = PouringCup(root=cup_body)
    with world.modify_world():
        world.add_semantic_annotations(semantic_annotations=[Bowl(root=bowl_body), cup])

    plan = Sequence(
        nodes=[
            SetGripperAction(
                gripper_configuration=pr2.right_arm.end_effector.default_configuration(
                    state_type=GripperState.CLOSE
                )
            ),
            ParkArmsAction(arms=pr2.all_arms),
            MoveTorsoAction(torso_state=TorsoState.HIGH),
            NavigateAction(
                planar_goal_pose=Pose2Dimensional.from_xy_yaw(
                    x=BASE_POSITION_XYZ[0],
                    y=BASE_POSITION_XYZ[1],
                    reference_frame=world.root,
                )
            ),
            PouringAction(
                target_container=bowl_body, source_container=cup, arm=pr2.right_arm
            ),
        ]
    )

    with RobotDemonstrationRosSession.start(node_name="pouring_demo") as ros_session:
        executor = KinematicallySimulatedPlanExecutor(
            context=StatechartContext.with_extensions(
                world=world, extensions=[RobotAccess(robot=pr2)]
            ),
            ros_node=ros_session.node,
            extensions=selected_visualizations(ros_session.node),
        )
        statechart = Statechart(context=executor.context)
        statechart.add_node(node=plan)
        executor.compile(statechart=statechart)
        executor.execute()


if __name__ == "__main__":
    main()
