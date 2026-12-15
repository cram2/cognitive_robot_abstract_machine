"""
How a deployment reaches its real robot, whichever robot it is: the robot's description
says which topics its arms' and grippers' drivers publish and serve and how many joints
each arm has; the robot profile (``CRAMERA_ROBOT_PROFILE``) names the robot and adds, in
its ``realRobot`` block, the Giskard a run starts, the arms' velocity command topics and
what the site adds, such as its camera's topics and the guide to the robot.

Run as ``cramera-preflight`` (or ``python -m cramera_bridge.real_robot_interface``), the
preflight prints what a real run would miss and ends with a nonzero status when
anything is missing.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from typing_extensions import Mapping, Optional, Sequence, Tuple, Type

from cramera_bridge.exceptions import RealRobotNotDescribed
from cramera_bridge.names import ENUM_NAMES
from cramera_bridge.plans.arms import Arms, RobotArms
from cramera_bridge.plans.workspace import RobotAnnotations
from cramera_bridge.real_robot import (
    ArmCommand,
    ArmHalt,
    GiskardChoice,
    GiskardScript,
    RealRobotPreflight,
    ReportedPosture,
)
from cramera_bridge.robots import RobotParts
from cramera_bridge.ros_node import SpinningNode
from cramera_protocol.plan_builder import RequiredTopic
from cramera_protocol.robot_profile import (
    RealRobotSettings,
    RobotProfile,
    RobotProfileKey,
    RobotProfileVariable,
)
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.robots.robot_parts import (
    AbstractRobot,
    Arm,
    HasGripperActionServers,
)
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.worlds import WorldSpecification


@dataclass(frozen=True)
class RealRobotInterface:
    """
    The topics and the Giskards a real run of one robot reaches it by.
    """

    commanding_giskard: GiskardScript
    """
    The Giskard commanding the real robot.
    """

    simulating_giskard: Optional[GiskardScript]
    """
    The Giskard simulating the robot's arms instead, None when the profile names none.
    """

    arm_commands: Tuple[ArmCommand, ...]
    """
    Each arm's velocity command, which a halt and the arm watchdog send zeros of.
    """

    joint_state_topics: Tuple[str, ...]
    """
    The topics the arms' drivers publish their joint positions on.
    """

    gripper_action_servers: Tuple[str, ...]
    """
    The actions the grippers' drivers serve.
    """

    camera_topics: Tuple[str, ...]
    """
    The topics the perception reads the camera's images from.
    """

    guide: Optional[str]
    """
    Where a person reads how to bring the real robot up, None when the profile names
    none.
    """

    @classmethod
    def configured(cls, environment: Mapping[str, str]) -> RealRobotInterface:
        """
        :param environment: The process environment, naming the robot profile.
        :return: How the profile's robot is reached.
        :raises RealRobotNotDescribed: When no profile is configured, it names no real
            robot, or names an arm its robot lacks.
        """
        path = environment.get(RobotProfileVariable.PROFILE)
        if not path:
            raise RealRobotNotDescribed(
                f"no robot profile is configured ({RobotProfileVariable.PROFILE.value})"
            )
        return interface_of_profile(str(Path(path).expanduser()))

    @classmethod
    def of_robot(
        cls, robot_type: Type[AbstractRobot], settings: RealRobotSettings
    ) -> RealRobotInterface:
        """
        :param robot_type: The robot's annotation class, whose description is read.
        :param settings: What the profile adds.
        :return: How the robot is reached.
        :raises RealRobotNotDescribed: When the settings name an arm the robot lacks.
        """
        world = WorldSpecification().create_world()
        robot = RobotSpecification(
            semantic_annotation_type=robot_type,
            localization_pose=HomogeneousTransformationMatrix3Dimensional(),
        ).spawn(world=world)
        arms = RobotParts(world, robot).arms()
        return cls(
            commanding_giskard=GiskardScript(
                module=settings.commanding_giskard, commands_the_real_robot=True
            ),
            simulating_giskard=(
                None
                if settings.simulating_giskard is None
                else GiskardScript(
                    module=settings.simulating_giskard, commands_the_real_robot=False
                )
            ),
            arm_commands=tuple(
                ArmCommand(
                    topic=command.topic,
                    joints=len(cls.arm_of(robot, command.arm).active_connections),
                )
                for command in settings.velocity_command_topics
            ),
            joint_state_topics=tuple(
                arm.topic_name for arm in arms if arm.topic_name is not None
            ),
            gripper_action_servers=tuple(
                server
                for arm in arms
                if isinstance(arm.end_effector, HasGripperActionServers)
                and (server := arm.end_effector.action_topic_serving(state_type=None))
                is not None
            ),
            camera_topics=tuple(settings.camera_topics),
            guide=settings.guide,
        )

    @staticmethod
    def arm_of(robot: AbstractRobot, side: str) -> Arm:
        """
        :param robot: The robot.
        :param side: An arm by the name a step gives its side, such as ``left``.
        :return: The robot's arm on that side.
        :raises RealRobotNotDescribed: When the robot has no single arm by that name.
        """
        names = {ENUM_NAMES.member_identifier(Arms, member) for member in Arms}
        if side not in names:
            raise RealRobotNotDescribed(f"{side!r} names no arm")
        arms = RobotArms(robot).arms(ENUM_NAMES.member(Arms, side))
        if len(arms) != 1:
            raise RealRobotNotDescribed(f"the robot has no single {side!r} arm")
        return arms[0]

    def giskard(self, choice: GiskardChoice) -> GiskardScript:
        """
        :param choice: Which Giskard a run starts.
        :return: Its script.
        :raises RealRobotNotDescribed: When the profile names no Giskard simulating the
            arms and the choice asks for it.
        """
        if choice is GiskardChoice.COMMANDING:
            return self.commanding_giskard
        if self.simulating_giskard is None:
            raise RealRobotNotDescribed(
                "the robot profile names no Giskard simulating the arms"
            )
        return self.simulating_giskard

    def preflight(
        self,
        choice: GiskardChoice,
        requires_arm_watchdog: bool = False,
        required_topics: Sequence[RequiredTopic] = (),
    ) -> RealRobotPreflight:
        """
        :param choice: Which Giskard the run starts.
        :param requires_arm_watchdog: Whether the arm watchdog has to say that it runs.
        :param required_topics: The topics the steps of the plan to run need published.
        :return: The check of the robot's drivers before a run.
        """
        return RealRobotPreflight(
            giskard_script=self.giskard(choice),
            joint_state_topics=self.joint_state_topics,
            gripper_action_servers=self.gripper_action_servers,
            camera_topics=self.camera_topics,
            requires_arm_watchdog=requires_arm_watchdog,
            required_topics=required_topics,
        )

    def halt(self) -> ArmHalt:
        """
        :return: The halt of every arm.
        """
        return ArmHalt(commands=self.arm_commands)

    def reported_posture(self) -> ReportedPosture:
        """
        :return: Where the real robot stands, as its drivers report it.
        """
        return ReportedPosture(joint_state_topics=self.joint_state_topics)


@cache
def interface_of_profile(path: str) -> RealRobotInterface:
    """
    :param path: A robot profile's file.
    :return: How its robot is reached, read once per process.
    :raises RealRobotNotDescribed: As :meth:`RealRobotInterface.configured` does.
    """
    profile = RobotProfile.from_file(Path(path))
    if profile.real_robot is None:
        raise RealRobotNotDescribed(
            f"the robot profile {path} has no {RobotProfileKey.REAL_ROBOT.value} block"
        )
    return RealRobotInterface.of_robot(
        RobotAnnotations().named(profile.robot), profile.real_robot
    )


# %% command


def main() -> None:
    """
    ``cramera-preflight``: print what a real run would miss of the robot's drivers,
    ending with status 1 when anything is missing; the Giskard the run would start is
    read from the environment.
    """
    interface = RealRobotInterface.configured(os.environ)
    with SpinningNode("cramera_preflight").running() as node:
        report = interface.preflight(GiskardChoice.from_environment(os.environ)).check(
            node
        )
    print(report.to_text(), flush=True)
    sys.exit(0 if report.ready else 1)


if __name__ == "__main__":
    main()
