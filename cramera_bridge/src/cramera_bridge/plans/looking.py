"""
How a plan's steps turn a robot's head. A step that looks where it operates turns the
head towards the step's object while its action runs and reports, once it ended,
whether the camera sees that object; that look is pursued, never required. A LookAt
step ends once its target is pointed at, or once the head turned as far as it goes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import timedelta

from typing_extensions import Dict

from cramera_bridge.plans.run_log import View
from cramera_protocol.live_messages import ConstraintMonitorType, MonitorParameterKey
from cramera_protocol.plan_builder import PlanStep
from coraplex.robot_plans.actions.core.navigation import LookAtAction
from cramph.composites import Parallel, PausedUntilTrue
from cramph.node import StatechartNode
from giskardpy.motion_statechart.monitors.progress_monitors import Stalled
from giskardpy.motion_statechart.tasks.pointing import Pointing
from krrood_spatial_math.spatial_types import Point3Dimensional
from semantic_digital_twin.robots.robot_parts import AbstractRobot, Camera, Neck
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain
from semantic_digital_twin.world_description.world_entity import Body

# %% looking where a step operates


@dataclass(frozen=True, kw_only=True)
class OperationSiteLook:
    """
    The look of a step carrying the constraint "Look where it operates", at the object
    the constraint names.
    """

    robot: AbstractRobot
    """
    The robot performing the step.
    """

    camera: Camera
    """
    The camera that looks: the robot's default camera.
    """

    target: Body
    """
    The object the step operates on, which the camera is to see.
    """

    target_name: str
    """
    How the plan names the object, as the constraint does.
    """

    reached_within: float = math.pi
    """
    The angle, in radians, between the camera's view and the object within which the
    gaze counts as at its goal: every angle, so a gaze the head cannot complete never
    counts as short of its goal, and the motion's stall detection disregards it.
    """

    @classmethod
    def from_step(
        cls, *, step: PlanStep, robot: AbstractRobot, bodies: Dict[str, Body]
    ) -> OperationSiteLook | None:
        """
        :param step: A step of the plan.
        :param robot: The robot performing it.
        :param bodies: The plan's objects by how the plan names them.
        :return: The look of the step's first constraint keeping an object in view, or
            None when it carries none.
        """
        for constraint in step.constraints:
            monitor = constraint.monitor
            if (
                monitor is None
                or monitor.monitor_type is not ConstraintMonitorType.IN_FIELD_OF_VIEW
            ):
                continue
            target_name = monitor.parameters[MonitorParameterKey.TARGET]
            return cls(
                robot=robot,
                camera=robot.get_default_camera(),
                target=bodies[target_name],
                target_name=target_name,
            )
        return None

    def turning_neck(self) -> Neck | None:
        """
        :return: The neck the camera hangs from, which turns it; None for a camera that
            cannot be turned.
        """
        return TurningNeck(robot=self.robot).find_neck_of(camera=self.camera)

    def around(self, action: StatechartNode) -> StatechartNode:
        """
        :param action: The step's action.
        :return: The action beside the gaze turning the camera towards the object for
            as long as the action runs, which ends with the action and never fails it;
            the action alone for a camera that cannot be turned.
        """
        neck = self.turning_neck()
        if neck is None:
            return action
        gaze = Pointing(
            kinematic_chain=KinematicChain(root=neck.root, tip=self.camera.root),
            goal_point=Point3Dimensional(0.0, 0.0, 0.0, reference_frame=self.target),
            pointing_axis=self.camera.viewing_direction,
            threshold=self.reached_within,
        )
        # the gaze counts as at its goal from its first tick, so the action is never held
        return PausedUntilTrue(monitor=gaze, monitored_node=action)

    def view(self) -> View:
        """
        :return: Whether the object's origin lies inside the camera's field of view now,
            as the camera's own field of view and range span it; the camera need not
            point at it.
        """
        seen = self.camera.is_in_field_of_view(
            point=Point3Dimensional(0.0, 0.0, 0.0, reference_frame=self.target)
        )
        return View.IN_VIEW if seen else View.OUT_OF_VIEW


# %% a head turned as far as it goes


@dataclass(frozen=True, kw_only=True)
class TurningNeck:
    """
    The necks of a robot, which turn the cameras hanging from them.
    """

    robot: AbstractRobot
    """
    The robot.
    """

    head_stop_time: timedelta = timedelta(seconds=1)
    """
    How long a LookAt's pointing has to have stopped approaching its target before the
    look ends: shorter than the time after which the motion's own stall detection
    cancels a motion that stopped approaching its goals.
    """

    def find_neck_of(self, *, camera: Camera) -> Neck | None:
        """
        :param camera: A camera of the robot.
        :return: The neck it hangs from; None for a camera no neck turns.
        """
        return next(
            (neck for neck in self.robot.all_necks if camera in neck.sensors), None
        )

    def ending_once_the_head_stops(self, *, action: StatechartNode) -> StatechartNode:
        """
        :param action: A step's action.
        :return: A LookAt with the robot's default camera on a neck, ending once it
            points at its target or once the head stopped turning, at the limits of
            its joints, so a target beyond them ends the look instead of stalling it;
            any other action as it is.
        """
        if not isinstance(action, LookAtAction):
            return action
        neck = self.find_neck_of(camera=action.pointed_camera(robot=self.robot))
        if neck is None:
            return action
        head_stopped = Stalled(monitored_node=action, timeout=self.head_stop_time)
        return Parallel(nodes=[action, head_stopped], minimum_success=1)
