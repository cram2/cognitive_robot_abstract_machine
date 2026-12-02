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
from semantic_digital_twin.datastructures.definitions import GripperState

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

    separation_margin_fraction: float = 0.25
    """
    How close to :attr:`empty_separation` the fingertips must come for the object to
    count as not held, and how far past :attr:`object_width` they must open for it to
    count as let go, as a fraction of the gap between the two.
    """

    @property
    def empty_separation(self) -> float:
        """
        :return: How wide the fingertips stand once closed without the object: as far
            past it as the gripper squeezes, but never narrower than fully closed.
        """
        gripper = self.two_finger_gripper
        return max(
            self.object_width - 2 * gripper.squeeze,
            gripper.separation_in(GripperState.CLOSE),
        )

    def build_artifacts(self) -> NodeArtifacts:
        """
        :return: Artifacts observing, once :attr:`closing_step` succeeded, ``False``
            while the fingertips stand within :attr:`separation_margin_fraction` of the gap
            above :attr:`empty_separation`, ``True`` while they stand that much wider
            than :attr:`object_width`, and unknown otherwise.
        """
        separation = self.two_finger_gripper.fingertips.separation_expression
        margin = self.separation_margin_fraction * (
            self.object_width - self.empty_separation
        )
        grasp_state = sm.if_less(
            separation,
            self.empty_separation + margin,
            Scalar.const_false(),
            sm.if_greater(
                separation,
                self.object_width + margin,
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

    def cancel_motion(self) -> CancelStatechart:
        """
        :return: A node that aborts the motion with an
            :class:`~giskardpy.motion_statechart.exceptions.ObjectNotHeldError` once
            this monitor observes ``False``.
        """
        cancel = _CancelBecauseObjectNotHeld(still_grasping=self)
        cancel.start_condition = self.observes_false
        return cancel


@dataclass(eq=False, repr=False, kw_only=True)
class _CancelBecauseObjectNotHeld(CancelStatechart):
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
