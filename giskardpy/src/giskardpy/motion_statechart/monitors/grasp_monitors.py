"""
Monitors watching a two-finger gripper keep an object between its fingertips.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import krrood.symbolic_math.symbolic_math as sm
from krrood.symbolic_math.symbolic_math import Scalar

from cramph.node import (
    CancelStatechart,
    EndedByOwner,
    NodeArtifacts,
    StatechartNode,
    SucceedsOnObservingTrue,
)
from giskardpy.motion_statechart.exceptions import ObjectNotHeldError
from giskardpy.motion_statechart.graph_node import MotionStatechartNode
from giskardpy.motion_statechart.mixins import HasTwoFingerGripperParameter
from giskardpy.motion_statechart.tasks.gripper import MoveGripper
from semantic_digital_twin.datastructures.definitions import GripperState
from semantic_digital_twin.robots.robot_part_mixins import HasTwoFingers

# %% watching a grasp


@dataclass(eq=False, repr=False, kw_only=True)
class StillGrasping(
    SucceedsOnObservingTrue,
    EndedByOwner,
    MotionStatechartNode,
    HasTwoFingerGripperParameter,
):
    """
    Watches a two-finger gripper once :attr:`closing_step` closed its fingertips on an
    object: observes ``False`` once they close nearly as far as they do with nothing
    between them, so they do not hold the object, whether they missed it or it slipped
    out, and ``True``, which ends this monitor, once they open wider than it to let it
    go.

    Wire :meth:`cancel_motion` to abort a motion whose gripper does not hold the
    object.
    """

    object_width: float
    """
    How wide the grasped object is between the fingertips, in metres.
    """

    closing_step: StatechartNode
    """
    The node closing the fingers on the object, whose success starts the watch.
    """

    empty_separation: float
    """
    How far apart the fingertips stand once :attr:`closing_step` closed them with
    nothing between them, in metres.
    """

    separation_margin_fraction: float = 0.25
    """
    How close to :attr:`empty_separation` the fingertips must come for the object to
    count as not held, and how far past :attr:`object_width` they must open for it to
    count as let go, as a fraction of the gap between the two.
    """

    @classmethod
    def watching(
        cls,
        *,
        two_finger_gripper: HasTwoFingers,
        object_width: float,
        closing_step: StatechartNode,
    ) -> StillGrasping:
        """
        :return: A monitor of the grasp `closing_step` closes, its fingertips closed on
            nothing standing where the narrowest :class:`MoveGripper` in the step sends
            them, or fully closed if none does, but never narrower than fully closed.
        """
        fully_closed = two_finger_gripper.separation_in(GripperState.CLOSE)
        commanded = min(
            (
                node.width
                for node in [closing_step, *closing_step.descendants]
                if isinstance(node, MoveGripper)
            ),
            default=fully_closed,
        )
        return cls(
            two_finger_gripper=two_finger_gripper,
            object_width=object_width,
            closing_step=closing_step,
            empty_separation=max(commanded, fully_closed),
        )

    @property
    def tells_holding_from_missing(self) -> bool:
        """
        :return: Whether fingertips closed on nothing stop narrower than the object, the
            only way their position can tell holding it from missing it.
        """
        return self.empty_separation < self.object_width

    @property
    def separation_margin(self) -> float:
        """
        :return: :attr:`separation_margin_fraction` of the gap between
            :attr:`empty_separation` and :attr:`object_width`, in metres.
        """
        return self.separation_margin_fraction * (
            self.object_width - self.empty_separation
        )

    def build_artifacts(self) -> NodeArtifacts:
        """
        :return: Artifacts observing, once :attr:`closing_step` succeeded, ``False``
            while the fingertips stand within :attr:`separation_margin` above
            :attr:`empty_separation`, ``True`` while they stand that much wider than
            :attr:`object_width`, and unknown otherwise.
        """
        separation = self.two_finger_gripper.fingertips.separation_expression
        grasp_state = sm.if_less(
            separation,
            self.empty_separation + self.separation_margin,
            Scalar.const_false(),
            sm.if_greater(
                separation,
                self.object_width + self.separation_margin,
                Scalar.const_true(),
                Scalar.const_trinary_unknown(),
            ),
        )
        return NodeArtifacts(
            observation=sm.trinary_if_cases(
                cases=[(self.closing_step.is_succeeded, grasp_state)],
                else_result=Scalar.const_trinary_unknown(),
            )
        )

    def holding(self) -> HoldingObject:
        """
        :return: A monitor that succeeds once the fingertips hold the object, which
            tells a grasp that never held it from one it slipped out of.
        """
        return HoldingObject(still_grasping=self)

    def cancel_motion(self) -> CancelStatechart:
        """
        :return: A node that aborts the motion with an
            :class:`~giskardpy.motion_statechart.exceptions.ObjectNotHeldError` once
            this monitor observes ``False``.
        """
        cancel = CancelBecauseObjectNotHeld(still_grasping=self)
        cancel.start_condition = self.observes_false
        return cancel


@dataclass(eq=False, repr=False, kw_only=True)
class HoldingObject(SucceedsOnObservingTrue, MotionStatechartNode):
    """
    Observes ``True``, which ends it, once the closing step of :attr:`still_grasping`
    succeeded with the fingertips wider than where it counts them as not holding.
    """

    still_grasping: StillGrasping
    """
    The monitor whose grasp this one sees hold.
    """

    def build_artifacts(self) -> NodeArtifacts:
        """
        :return: Artifacts observing ``True`` once the fingertips stand at least
            :attr:`StillGrasping.separation_margin` above
            :attr:`StillGrasping.empty_separation` after the closing step succeeded.
        """
        watch = self.still_grasping
        return NodeArtifacts(
            observation=sm.trinary_if_cases(
                cases=[
                    (
                        watch.closing_step.is_succeeded,
                        sm.if_less(
                            watch.two_finger_gripper.fingertips.separation_expression,
                            watch.empty_separation + watch.separation_margin,
                            Scalar.const_trinary_unknown(),
                            Scalar.const_true(),
                        ),
                    )
                ],
                else_result=Scalar.const_trinary_unknown(),
            )
        )


@dataclass(eq=False, repr=False, kw_only=True)
class CancelBecauseObjectNotHeld(CancelStatechart):
    """
    Cancels the motion by raising an error naming the gripper that does not hold its
    object.
    """

    still_grasping: StillGrasping
    """
    The monitor that saw the fingertips close without the object between them.
    """

    exception: Exception = field(init=False, default=Exception)
    """
    Set to ``init=False``, because this class creates its own exception.
    """

    def create_exception(self) -> ObjectNotHeldError:
        """
        :return: An error naming :attr:`still_grasping` and how far apart the fingertips
            stand now, see :meth:`~cramph.node.CancelStatechart.create_exception`.
        """
        return ObjectNotHeldError(
            still_grasping=self.still_grasping,
            fingertip_separation=self.still_grasping.two_finger_gripper.fingertips.separation,
        )
