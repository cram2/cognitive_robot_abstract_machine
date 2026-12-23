#!/usr/bin/env python
"""
Tutorial client that runs a joint goal for a Universal Robots arm with Giskard.
"""

from cramph.statechart import Statechart
from semantic_digital_twin.adapters.ros import background_node
from giskardpy.middleware.ros2.giskard_peer_executor import GiskardPeerExecutor
from giskardpy.motion_statechart.graph_node import EndMotion
from giskardpy.motion_statechart.tasks.joint_tasks import JointPositionList, JointState
from semantic_digital_twin.datastructures.definitions import JointName


class UniversalRobotJoint(JointName):
    """
    The joints of a Universal Robots arm, in the order its velocity controller expects
    its commands.
    """

    SHOULDER_PAN = "shoulder_pan_joint"
    SHOULDER_LIFT = "shoulder_lift_joint"
    ELBOW = "elbow_joint"
    WRIST_1 = "wrist_1_joint"
    WRIST_2 = "wrist_2_joint"
    WRIST_3 = "wrist_3_joint"


def main() -> None:
    """
    Move two joints of the arm to a goal and wait until the motion ends.
    """
    background_node.init_node("giskard_client")
    giskard = GiskardPeerExecutor.from_node(node=background_node.get_node())
    goal_positions_in_radians = {
        UniversalRobotJoint.SHOULDER_PAN: 0.5,
        UniversalRobotJoint.ELBOW: 1.0,
    }

    motion_statechart = Statechart(context=giskard.context)
    motion_statechart.add_node(
        node=(
            joint_goal := JointPositionList(
                goal_state=JointState.from_str_dict(
                    mapping=goal_positions_in_radians, world=giskard.context.world
                )
            )
        )
    )
    motion_statechart.add_node(node=EndMotion.when_true(node=joint_goal))
    giskard.compile(statechart=motion_statechart)
    giskard.execute()

    giskard.close()
    background_node.shutdown()


if __name__ == "__main__":
    main()
