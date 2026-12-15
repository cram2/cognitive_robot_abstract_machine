"""
The motion a validation shows while it runs: while a step is tried in the copy of the
twin, the robot's joints, where it stands and where the plan's objects lie are sampled at
a few moments, and each grounded step's motion is handed on at once, such as into the
order's motion file a page plays back while it waits for the report. Sampling only
reads the copy, so no verdict changes with it.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from typing_extensions import Callable, Dict, Iterator, List, Optional, Tuple

from cramera_bridge.geometry import NumericPose
from cramera_bridge.robots import RobotRoster
from cramera_protocol.validation import MotionFrame, StepMotion
from semantic_digital_twin.callbacks.callback import StateChangeCallback
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.world_description.connections import ActiveConnection1DOF
from semantic_digital_twin.world_description.world_entity import Body

MOTION_FRAMES = 12
"""
How many moments of a step's motion are handed on at most, its first and last included.
"""

MOTION_PRECISION = 4
"""
Decimal places kept of each joint position and pose coordinate.
"""

MOVED = 1e-3
"""
How far, in metres or rotation matrix entries, an object has to move during a step for
its pose to be handed on.
"""


# %% sampling


@dataclass(frozen=True)
class SampledMoment:
    """
    The robot and the plan's objects at one moment of a step.
    """

    tick: int
    """
    How many state changes of the step came before it.
    """

    pose: np.ndarray
    """
    Where the frame the robot's description starts at stands, as a 4x4 transform;
    turned into a pose only for the moments handed on, as that costs more than reading
    it.
    """

    positions: Tuple[float, ...]
    """
    The robot's joint positions, in the order of the recorder's joints.
    """

    objects: Dict[str, np.ndarray]
    """
    Where each of the plan's objects lies, by its identity, as a 4x4 transform.
    """


@dataclass(eq=False)
class StepMotionRecorder(StateChangeCallback):
    """
    Samples the copy while a step is tried in it: every state change is counted, and
    every so many is sampled, the interval doubling whenever twice
    :attr:`frame_limit` moments are held, so a long motion costs no more samples than
    a short one. Paused between steps.
    """

    robot: AbstractRobot = field(kw_only=True)
    """
    The performing robot in the copy.
    """

    bodies: Dict[str, Body] = field(kw_only=True)
    """
    The plan's objects in the copy by their identity, as the grounding keeps them up to
    date.
    """

    identities: List[str] = field(kw_only=True)
    """
    The identities of the plan's objects, whose poses are sampled.
    """

    frame_limit: int = field(kw_only=True, default=MOTION_FRAMES)
    """
    How many moments a step's motion is handed on with at most.
    """

    joints: List[ActiveConnection1DOF] = field(init=False, default_factory=list)
    """
    The robot's movable joints, the same for every step.
    """

    moments: List[SampledMoment] = field(init=False, default_factory=list)
    """
    The moments of the step sampled so far.
    """

    ticks: int = field(init=False, default=0)
    """
    How many state changes the step made so far.
    """

    stride: int = field(init=False, default=1)
    """
    Every how many state changes a moment is sampled.
    """

    def __post_init__(self) -> None:
        self.joints = [
            body.parent_connection
            for body in self.robot.bodies
            if isinstance(body.parent_connection, ActiveConnection1DOF)
        ]
        super().__post_init__()
        self.pause()

    def on_state_change(self, **kwargs) -> None:
        self.ticks += 1
        if self.ticks % self.stride:
            return
        self.moments.append(self.sample())
        if len(self.moments) >= 2 * self.frame_limit:
            # the kept moments lie every two strides, as the next one will
            self.moments = self.moments[::2]
            self.stride *= 2

    @contextmanager
    def recording(self) -> Iterator[StepMotionRecorder]:
        """
        Sample the copy from now until the block ends, starting with where it stands
        now and ending with where it stands then.

        :return: This recorder, whose :meth:`motion` gives what it sampled.
        """
        self.moments = []
        self.ticks = 0
        self.stride = 1
        self.moments.append(self.sample())
        self.resume()
        try:
            yield self
        finally:
            self.pause()
        if self.moments[-1].tick != self.ticks:
            self.moments.append(self.sample())

    def still(self) -> StepMotionRecorder:
        """
        Sample where the copy stands now as a motion of one moment, for a step that
        failed before it moved.

        :return: This recorder, whose :meth:`motion` gives the one moment.
        """
        self.ticks = 0
        self.moments = [self.sample()]
        return self

    def sample(self) -> SampledMoment:
        """
        :return: The robot and the plan's objects as the copy holds them now.
        """
        world = self._world
        root = world.root
        return SampledMoment(
            tick=self.ticks,
            pose=world.compute_forward_kinematics_np(
                root=root, tip=RobotRoster(world).description_root(self.robot)
            ).copy(),
            positions=tuple(float(joint.position) for joint in self.joints),
            objects={
                identity: world.compute_forward_kinematics_np(
                    root=root, tip=self.bodies[identity]
                ).copy()
                for identity in self.identities
                if identity in self.bodies
            },
        )

    def motion(self, step: str, number: int, robot: str, failed: bool) -> StepMotion:
        """
        :param step: The identity of the step sampled.
        :param number: Its number among the robot's steps.
        :param robot: The identity of the plan's robot performing it.
        :param failed: Whether it failed.
        :return: The sampled motion, at most :attr:`frame_limit` moments spread evenly
            over it, its first and last included, naming only the objects it moved.
        """
        chosen = np.unique(
            np.round(
                np.linspace(0, len(self.moments) - 1, min(len(self.moments), self.frame_limit))
            ).astype(int)
        )
        moments = [self.moments[index] for index in chosen]
        moved = [
            identity
            for identity in moments[0].objects
            if any(
                identity not in moment.objects
                or not np.allclose(
                    moment.objects[identity], moments[0].objects[identity], atol=MOVED
                )
                for moment in moments
            )
        ]
        return StepMotion(
            step=step,
            number=number,
            robot=robot,
            failed=failed,
            joints=[str(joint.name) for joint in self.joints],
            frames=[
                MotionFrame(
                    pose=pose_of(moment.pose),
                    positions=rounded(moment.positions),
                    objects={
                        identity: pose_of(moment.objects[identity])
                        for identity in moved
                        if identity in moment.objects
                    }
                    or None,
                )
                for moment in moments
            ],
        )


def rounded(values: Tuple[float, ...]) -> List[float]:
    """
    :param values: Joint positions or pose coordinates.
    :return: Them, to :data:`MOTION_PRECISION` decimal places.
    """
    return [round(float(value), MOTION_PRECISION) for value in values]


def pose_of(transform: np.ndarray) -> List[float]:
    """
    :param transform: A 4x4 transform.
    :return: Its pose, as x, y, z and the quaternion x, y, z, w, rounded.
    """
    return rounded(NumericPose.of_matrix(transform).coordinates())


# %% handing on


@dataclass(frozen=True)
class MotionFile:
    """
    The file a validation appends each grounded step's motion to, one line of JSON
    each, written out at once so another process reads it while the validation runs.
    """

    path: Path
    """
    The file.
    """

    def append(self, motion: StepMotion) -> None:
        """
        :param motion: A grounded step's motion.
        """
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(motion.to_json(), separators=(",", ":")) + "\n")


@dataclass(frozen=True)
class MotionPreview:
    """
    Where a grounding hands each grounded step's motion on to.
    """

    robot: str
    """
    The identity of the plan's robot performing the steps.
    """

    hand_on: Callable[[StepMotion], None]
    """
    Takes each grounded step's motion, as soon as the step is grounded.
    """

    frame_limit: int = MOTION_FRAMES
    """
    How many moments each step's motion is handed on with at most.
    """

    @classmethod
    def into_file(cls, robot: str, path: Optional[str]) -> Optional[MotionPreview]:
        """
        :param robot: The identity of the plan's robot performing the steps.
        :param path: The file the motions are appended to, None for none.
        :return: The preview appending to the file, None without one.
        """
        if path is None:
            return None
        return cls(robot=robot, hand_on=MotionFile(Path(path)).append)
