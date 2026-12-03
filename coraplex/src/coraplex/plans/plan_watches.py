"""
What an executor adds next to a plan to watch it while it runs.
"""

from __future__ import annotations

# %% Imports

from abc import ABC, abstractmethod
from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from coraplex.robot_plans.actions.core.pick_up import GraspingAction
from coraplex.robot_plans.plan_transformations import CloseFingersToObjectWidth
from cramph.statechart import Statechart
from giskardpy.motion_statechart.monitors.grasp_monitors import StillGrasping
from semantic_digital_twin.robots.robot_part_mixins import HasTwoFingers

if TYPE_CHECKING:
    from coraplex.plans.executors import PlanExecutor

# %% Watching a plan


@dataclass(kw_only=True)
class PlanWatch(ABC):
    """
    Watches a plan while it runs, through nodes added next to it.
    """

    @abstractmethod
    def add_nodes(self, *, statechart: Statechart, executor: PlanExecutor) -> None:
        """
        Add the nodes that watch the plan :attr:`PlanExecutor.plan_nodes` holds.

        :param statechart: The statechart the plan was added to, which expanded it.
        :param executor: The executor about to run the plan.
        """


@dataclass(kw_only=True)
class GraspWatch(PlanWatch):
    """
    Cancels the plan once a grasp of a two-finger gripper does not hold its object,
    watched by :meth:`StillGrasping.from_closing_step` and its
    :meth:`~StillGrasping.holding` monitor, where grasped objects stop the executor's
    fingers.

    .. note::
        Only the grasps a plan node holds when it is compiled are watched, and only those
        of an object with a width to measure, whose fingers close past it with nothing
        between them.
    """

    def add_nodes(self, *, statechart: Statechart, executor: PlanExecutor) -> None:
        if not executor.grasped_objects_stop_fingers:
            return
        for plan_node in executor.plan_nodes:
            for grasp in [plan_node, *plan_node.descendants]:
                if not (
                    isinstance(grasp, GraspingAction)
                    and isinstance(grasp.arm.end_effector, HasTwoFingers)
                    and grasp.grasp_candidate.graspable.root.has_collision()
                ):
                    continue
                still_grasping = StillGrasping.from_closing_step(
                    two_finger_gripper=grasp.arm.end_effector,
                    object_width=grasp.grasp_candidate.width_along_closing_axis,
                    closing_step=CloseFingersToObjectWidth.closing_step(
                        plan_node=grasp
                    ),
                )
                if not still_grasping.tells_holding_from_missing:
                    continue
                statechart.add_node(node=still_grasping)
                statechart.add_node(node=still_grasping.holding())
                statechart.add_node(node=still_grasping.cancel_motion())
