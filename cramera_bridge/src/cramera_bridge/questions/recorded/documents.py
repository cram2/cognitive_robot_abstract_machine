"""The parts of a recorded bundle's files the question engine reads.

Each class reads the keys of the file it stands for and leaves every
other key alone, so a bundle written by a newer recorder is read as long
as the keys read here stay.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from typing_extensions import Any, Mapping, Self

from krrood_spatial_math.spatial_types import Point3Dimensional

from cramera_bridge.questions.exceptions import MalformedQuestionDocument

# %% names in a bundle


class BundleFileName(StrEnum):
    """The files of a bundle the engine reads or writes."""

    SCENE = "scene.json"
    TRAJECTORY = "trajectory.json"
    STATECHARTS = "statecharts.json"
    RECORDED_ANSWERS = "recorded_answers.json"


class SceneKey(StrEnum):
    """The keys of the scene description the engine reads."""

    NAME = "name"
    FRAMES_PER_SECOND = "framesPerSecond"
    LEGACY_FRAMES_PER_SECOND = "fps"
    TRAJECTORY = "trajectory"
    STATECHARTS = "statecharts"
    MODELS = "models"
    ROBOT = "robot"
    OBJECTS = "objects"
    SEGMENTS = "segments"
    PLAN_TREES = "planTrees"
    DETECTED_EVENTS = "detectedEvents"


class ModelKey(StrEnum):
    """The keys of a model of the scene."""

    NAME = "name"
    URDF = "urdf"
    ROBOT = "robot"
    IDENTIFIER = "identifier"


class RobotKey(StrEnum):
    """The keys of the described robot."""

    NAME = "name"
    PARTS = "parts"
    PART_ANNOTATIONS = "partAnnotations"
    IDENTIFIER = "identifier"
    LABEL = "label"


class PartKey(StrEnum):
    """The keys of a part of the robot."""

    NAME = "name"
    ROLE = "role"
    SIDE = "side"
    LINKS = "links"
    ATTACHED_TO = "attachedTo"


class ObjectKey(StrEnum):
    """The keys of a free object."""

    IDENTIFIER = "id"
    KEY = "key"
    SPAWN = "spawn"
    HEIGHT = "height"


class SegmentKey(StrEnum):
    """The keys of a step of the run."""

    STEP = "step"
    START = "start"
    END = "end"
    ACTION = "action"
    ARM = "arm"
    PICKS = "picks"


class PlanNodeKey(StrEnum):
    """The keys of a node of an executed plan."""

    KIND = "kind"
    LABEL = "label"
    STATUS = "status"
    CHILDREN = "children"
    TARGET = "target"
    ARM = "arm"
    IDENTIFIER = "id"
    PARENT = "parent"


class DetectedEventKey(StrEnum):
    """The keys of an event a detector saw."""

    NAME = "name"
    EVENT_TYPE = "eventType"
    TIMESTAMP = "timestamp"
    TRACKED_OBJECT = "trackedObject"
    WITH_OBJECT = "withObject"


class TrajectoryKey(StrEnum):
    """The keys of the trajectory the engine reads."""

    FRAMES = "frames"
    FRAME_TIMES = "at"


class PartRole(StrEnum):
    """What a part of the robot is."""

    ARM = "arm"
    END_EFFECTOR = "end_effector"


class PartSide(StrEnum):
    """The side of the robot a part sits on."""

    LEFT = "left"
    RIGHT = "right"


class PlanNodeKind(StrEnum):
    """What a node of an executed plan is."""

    ACTION = "action"
    MOTION = "motion"
    CONDITION = "condition"
    SEQUENCE = "sequence"
    PARALLEL = "parallel"
    MONITOR = "monitor"
    CODE = "code"
    ATTACHMENT = "attachment"
    UNDERSPECIFIED = "underspecified"
    OTHER = "other"

    @classmethod
    def of_recorded(cls, *, kind: str) -> PlanNodeKind:
        """
        :param kind: A kind as a recording names it: a member's value, or the class name
            earlier recordings stored.
        :return: The kind; a class name that is no :class:`LegacyPlanNodeKind` is
            :attr:`OTHER`.
        """
        if kind in {member.value for member in cls}:
            return cls(kind)
        if kind in {member.value for member in LegacyPlanNodeKind}:
            return cls[LegacyPlanNodeKind(kind).name]
        return cls.OTHER


class LegacyPlanNodeKind(StrEnum):
    """The planner's class names earlier recordings stored as plan node kinds,
    each member named like the :class:`PlanNodeKind` it stands for."""

    ACTION = "ActionNode"
    MOTION = "MotionNode"
    CONDITION = "ConditionNode"
    SEQUENCE = "SequentialNode"
    PARALLEL = "ParallelNode"
    ATTACHMENT = "ReAttachNode"


# %% reading


class DocumentReader(dict[str, Any]):
    """Reads the keys of one JSON object of a bundle: a key the object must
    have is read with ``reader[key]``, one it may lack with ``reader.get(key,
    default)``."""

    document: str
    """What the object stands for, as an error names it."""

    def __init__(self, *, data: Any, document: str) -> None:
        """
        :param data: The decoded JSON value that should be an object.
        :param document: What the object stands for.
        :raises MalformedQuestionDocument: When the value is no object.
        """
        if not isinstance(data, Mapping):
            raise MalformedQuestionDocument(document=document, missing="a JSON object")
        super().__init__(data)
        self.document = document

    def __missing__(self, key: str) -> Any:
        """
        :raises MalformedQuestionDocument: Always, as the object lacks the key.
        """
        raise MalformedQuestionDocument(document=self.document, missing=str(key))


# %% the robot


@dataclass(frozen=True, kw_only=True)
class RobotPart:
    """An arm or an end effector of the recorded robot."""

    name: str
    """The part's name."""

    role: PartRole
    """Whether it is an arm or an end effector."""

    side: PartSide | None = None
    """The side it sits on, where it has one."""

    links: list[str] = field(default_factory=list)
    """The links of the robot model that belong to it."""

    attached_to: str | None = None
    """The part it is attached to: the arm of an end effector."""

    @classmethod
    def from_json(cls, *, data: Any) -> Self:
        """
        :param data: The decoded JSON object of a part.
        :return: The part.
        """
        reader = DocumentReader(data=data, document="robot part")
        side = reader.get(PartKey.SIDE)
        return cls(
            name=reader[PartKey.NAME],
            role=PartRole(reader[PartKey.ROLE]),
            side=None if side is None else PartSide(side),
            links=list(reader.get(PartKey.LINKS, [])),
            attached_to=reader.get(PartKey.ATTACHED_TO),
        )


@dataclass(frozen=True, kw_only=True)
class RobotDescription:
    """The robot a scene recorded."""

    name: str
    """The robot's name."""

    parts: dict[str, list[str]] = field(default_factory=dict)
    """The links of each part, by the part's name, as the earliest recordings
    wrote them."""

    part_annotations: list[RobotPart] = field(default_factory=list)
    """The robot's parts with their roles."""

    identifier: str | None = None
    """The identifier of the robot's model."""

    label: str | None = None
    """What people call the robot."""

    @classmethod
    def from_json(cls, *, data: Any) -> Self:
        """
        :param data: The decoded JSON object of a robot.
        :return: The robot.
        """
        reader = DocumentReader(data=data, document="robot")
        return cls(
            name=reader[RobotKey.NAME],
            parts={
                name: list(links)
                for name, links in reader.get(RobotKey.PARTS, {}).items()
            },
            part_annotations=[
                RobotPart.from_json(data=part)
                for part in reader.get(RobotKey.PART_ANNOTATIONS, [])
            ],
            identifier=reader.get(RobotKey.IDENTIFIER),
            label=reader.get(RobotKey.LABEL),
        )


@dataclass(frozen=True, kw_only=True)
class ModelDescription:
    """A model the scene loads."""

    name: str
    """The model's name."""

    urdf: str
    """The model's URDF file, relative to the bundle."""

    robot: bool
    """Whether the model is a robot."""

    identifier: str | None = None
    """The identifier of the robot the model describes."""

    @classmethod
    def from_json(cls, *, data: Any) -> Self:
        """
        :param data: The decoded JSON object of a model.
        :return: The model.
        """
        reader = DocumentReader(data=data, document="model")
        return cls(
            name=reader[ModelKey.NAME],
            urdf=reader[ModelKey.URDF],
            robot=reader[ModelKey.ROBOT],
            identifier=reader.get(ModelKey.IDENTIFIER),
        )


# %% what happened


@dataclass(frozen=True, kw_only=True)
class ObjectDescription:
    """A free object of the scene."""

    identifier: str
    """The object's identifier."""

    key: str
    """The key the viewer shows it under."""

    spawn: Point3Dimensional
    """Where it was placed."""

    height: float | None = None
    """How tall it is, in metres."""

    @classmethod
    def from_json(cls, *, data: Any) -> Self:
        """
        :param data: The decoded JSON object of an object.
        :return: The object.
        :raises MalformedQuestionDocument: When its spawn pose holds fewer than three
            numbers.
        """
        reader = DocumentReader(data=data, document="object")
        pose = reader[ObjectKey.SPAWN]
        if not isinstance(pose, list) or len(pose) < 3:
            raise MalformedQuestionDocument(document="object", missing="spawn x, y, z")
        return cls(
            identifier=reader[ObjectKey.IDENTIFIER],
            key=reader[ObjectKey.KEY],
            spawn=Point3Dimensional.from_iterable(data=pose[:3]),
            height=reader.get(ObjectKey.HEIGHT),
        )


@dataclass(frozen=True, kw_only=True)
class Segment:
    """A step of the run and the frames it covers."""

    step: str
    """The step's name."""

    start: int
    """The first frame of the step."""

    end: int
    """The last frame of the step."""

    action: str | None = None
    """The action the step performs."""

    arm: str | None = None
    """The arm that performs it."""

    picks: str | None = None
    """The object it picks up."""

    @classmethod
    def from_json(cls, *, data: Any) -> Self:
        """
        :param data: The decoded JSON object of a step.
        :return: The step.
        """
        reader = DocumentReader(data=data, document="step")
        return cls(
            step=reader[SegmentKey.STEP],
            start=reader[SegmentKey.START],
            end=reader[SegmentKey.END],
            action=reader.get(SegmentKey.ACTION),
            arm=reader.get(SegmentKey.ARM),
            picks=reader.get(SegmentKey.PICKS),
        )


@dataclass(frozen=True, kw_only=True)
class DetectedEvent:
    """An event a detector saw while the scene ran."""

    name: str
    """The event's name."""

    event_type: str
    """What kind of event it is."""

    timestamp: str
    """When it happened, as an ISO 8601 date and time."""

    tracked_object: str | None = None
    """The object the detector followed."""

    with_object: str | None = None
    """The object it met."""

    @classmethod
    def from_json(cls, *, data: Any) -> Self:
        """
        :param data: The decoded JSON object of an event.
        :return: The event.
        """
        reader = DocumentReader(data=data, document="detected event")
        return cls(
            name=reader[DetectedEventKey.NAME],
            event_type=reader[DetectedEventKey.EVENT_TYPE],
            timestamp=reader[DetectedEventKey.TIMESTAMP],
            tracked_object=reader.get(DetectedEventKey.TRACKED_OBJECT),
            with_object=reader.get(DetectedEventKey.WITH_OBJECT),
        )


@dataclass(frozen=True, kw_only=True)
class PlanNode:
    """A node of an executed plan."""

    kind: PlanNodeKind
    """What the node is."""

    label: str
    """What the node shows."""

    status: str
    """How its execution ended."""

    children: list[PlanNode] = field(default_factory=list)
    """The nodes below it."""

    target: str | None = None
    """What it acts on."""

    arm: str | None = None
    """The arm it uses."""

    identifier: str | None = None
    """The node's identifier."""

    parent: str | None = None
    """The identifier of the node above it."""

    @classmethod
    def from_json(cls, *, data: Any) -> Self:
        """
        :param data: The decoded JSON object of a node.
        :return: The node with everything below it.
        """
        reader = DocumentReader(data=data, document="plan node")
        return cls(
            kind=PlanNodeKind.of_recorded(kind=reader[PlanNodeKey.KIND]),
            label=reader[PlanNodeKey.LABEL],
            status=reader[PlanNodeKey.STATUS],
            children=[
                cls.from_json(data=child)
                for child in reader.get(PlanNodeKey.CHILDREN, [])
            ],
            target=reader.get(PlanNodeKey.TARGET),
            arm=reader.get(PlanNodeKey.ARM),
            identifier=reader.get(PlanNodeKey.IDENTIFIER),
            parent=reader.get(PlanNodeKey.PARENT),
        )


# %% the files


@dataclass(frozen=True, kw_only=True)
class SceneDescription:
    """What the scene file says about the recorded run."""

    name: str
    """The scene's name."""

    frames_per_second: float | None = None
    """How many frames of the trajectory make a second."""

    trajectory: str | None = None
    """The trajectory file, relative to the bundle."""

    statecharts: str | None = None
    """The statecharts file, relative to the bundle."""

    models: list[ModelDescription] = field(default_factory=list)
    """The models the scene loads."""

    robot: RobotDescription | None = None
    """The recorded robot."""

    objects: list[ObjectDescription] = field(default_factory=list)
    """The free objects."""

    segments: list[Segment] = field(default_factory=list)
    """The steps of the run."""

    plan_trees: list[PlanNode] = field(default_factory=list)
    """The executed plans."""

    detected_events: list[DetectedEvent] = field(default_factory=list)
    """What detectors saw."""

    @classmethod
    def from_json(cls, *, data: Any) -> Self:
        """
        :param data: The decoded JSON object of a scene file.
        :return: The scene description.
        :raises MalformedQuestionDocument: When the file lacks a key the engine needs.
        """
        reader = DocumentReader(data=data, document="scene")
        robot = reader.get(SceneKey.ROBOT)
        frames_per_second = reader.get(
            SceneKey.FRAMES_PER_SECOND, reader.get(SceneKey.LEGACY_FRAMES_PER_SECOND)
        )
        return cls(
            name=reader[SceneKey.NAME],
            frames_per_second=frames_per_second,
            trajectory=reader.get(SceneKey.TRAJECTORY),
            statecharts=reader.get(SceneKey.STATECHARTS),
            models=[
                ModelDescription.from_json(data=model)
                for model in reader.get(SceneKey.MODELS, [])
            ],
            robot=None if robot is None else RobotDescription.from_json(data=robot),
            objects=[
                ObjectDescription.from_json(data=entry)
                for entry in reader.get(SceneKey.OBJECTS, [])
            ],
            segments=[
                Segment.from_json(data=segment)
                for segment in reader.get(SceneKey.SEGMENTS, [])
            ],
            plan_trees=[
                PlanNode.from_json(data=tree)
                for tree in reader.get(SceneKey.PLAN_TREES, [])
            ],
            detected_events=[
                DetectedEvent.from_json(data=event)
                for event in reader.get(SceneKey.DETECTED_EVENTS, [])
            ],
        )


@dataclass(frozen=True, kw_only=True)
class JointFrame:
    """The joint values of one recorded frame."""

    joint_positions: dict[str, float]
    """The value of each joint, by its name."""

    recorded_at: float | None = None
    """When the frame was recorded, in seconds since the epoch, where the
    recording stamped it."""

@dataclass(frozen=True, kw_only=True)
class Trajectory:
    """The frames of a recorded run."""

    frames: list[JointFrame]
    """The recorded frames, in recording order."""

    def frame_count(self) -> int:
        """
        :return: How many frames the trajectory holds.
        """
        return len(self.frames)

    def frame_times(self) -> tuple[float, ...]:
        """
        :return: When each frame that was stamped was recorded, in recording order.
        """
        return tuple(
            frame.recorded_at for frame in self.frames if frame.recorded_at is not None
        )

    @classmethod
    def from_json(cls, *, data: Any) -> Self:
        """
        :param data: The decoded JSON object of a trajectory file.
        :return: The trajectory.
        """
        reader = DocumentReader(data=data, document="trajectory")
        times = list(reader.get(TrajectoryKey.FRAME_TIMES, []))
        return cls(
            frames=[
                JointFrame(
                    joint_positions=dict(positions),
                    recorded_at=times[index] if index < len(times) else None,
                )
                for index, positions in enumerate(reader[TrajectoryKey.FRAMES])
            ]
        )
