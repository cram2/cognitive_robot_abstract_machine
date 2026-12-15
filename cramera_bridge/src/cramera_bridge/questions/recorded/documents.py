"""The parts of a recorded bundle's files the question engine reads.

Each class reads the keys of the file it stands for and leaves every
other key alone, so a bundle written by a newer recorder is read as long
as the keys read here stay.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from typing_extensions import Any, Mapping, Self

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


@dataclass(frozen=True, kw_only=True)
class DocumentReader:
    """Reads the keys of one JSON object of a bundle."""

    data: Any
    """The decoded JSON value that should be an object."""

    document: str
    """What the object stands for, as an error names it."""

    def required(self, *, key: StrEnum) -> Any:
        """
        :param key: A key the object must have.
        :return: Its value.
        :raises MalformedQuestionDocument: When the value is no object or lacks the key.
        """
        if not isinstance(self.data, Mapping) or key.value not in self.data:
            raise MalformedQuestionDocument(document=self.document, missing=key.value)
        return self.data[key.value]

    def optional(self, *, key: StrEnum, default: Any = None) -> Any:
        """
        :param key: A key the object may have.
        :param default: What to return without it.
        :return: Its value, or the default.
        :raises MalformedQuestionDocument: When the value is no object.
        """
        if not isinstance(self.data, Mapping):
            raise MalformedQuestionDocument(document=self.document, missing=key.value)
        return self.data.get(key.value, default)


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
        side = reader.optional(key=PartKey.SIDE)
        return cls(
            name=reader.required(key=PartKey.NAME),
            role=PartRole(reader.required(key=PartKey.ROLE)),
            side=None if side is None else PartSide(side),
            links=list(reader.optional(key=PartKey.LINKS, default=[])),
            attached_to=reader.optional(key=PartKey.ATTACHED_TO),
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
            name=reader.required(key=RobotKey.NAME),
            parts={
                name: list(links)
                for name, links in reader.optional(
                    key=RobotKey.PARTS, default={}
                ).items()
            },
            part_annotations=[
                RobotPart.from_json(data=part)
                for part in reader.optional(key=RobotKey.PART_ANNOTATIONS, default=[])
            ],
            identifier=reader.optional(key=RobotKey.IDENTIFIER),
            label=reader.optional(key=RobotKey.LABEL),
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
            name=reader.required(key=ModelKey.NAME),
            urdf=reader.required(key=ModelKey.URDF),
            robot=reader.required(key=ModelKey.ROBOT),
            identifier=reader.optional(key=ModelKey.IDENTIFIER),
        )


# %% what happened


@dataclass(frozen=True, kw_only=True)
class SpawnPosition:
    """Where a free object was placed."""

    x: float
    """The x coordinate."""

    y: float
    """The y coordinate."""

    z: float
    """The z coordinate."""

    @classmethod
    def from_json(cls, *, data: Any) -> Self:
        """
        :param data: The decoded JSON pose ``[x, y, z, qx, qy, qz, qw]``.
        :return: Its position.
        :raises MalformedQuestionDocument: When it holds fewer than three numbers.
        """
        if not isinstance(data, list) or len(data) < 3:
            raise MalformedQuestionDocument(document="spawn pose", missing="x, y, z")
        return cls(x=data[0], y=data[1], z=data[2])


@dataclass(frozen=True, kw_only=True)
class ObjectDescription:
    """A free object of the scene."""

    identifier: str
    """The object's identifier."""

    key: str
    """The key the viewer shows it under."""

    spawn: SpawnPosition
    """Where it was placed."""

    height: float | None = None
    """How tall it is, in metres."""

    @classmethod
    def from_json(cls, *, data: Any) -> Self:
        """
        :param data: The decoded JSON object of an object.
        :return: The object.
        """
        reader = DocumentReader(data=data, document="object")
        return cls(
            identifier=reader.required(key=ObjectKey.IDENTIFIER),
            key=reader.required(key=ObjectKey.KEY),
            spawn=SpawnPosition.from_json(data=reader.required(key=ObjectKey.SPAWN)),
            height=reader.optional(key=ObjectKey.HEIGHT),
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
            step=reader.required(key=SegmentKey.STEP),
            start=reader.required(key=SegmentKey.START),
            end=reader.required(key=SegmentKey.END),
            action=reader.optional(key=SegmentKey.ACTION),
            arm=reader.optional(key=SegmentKey.ARM),
            picks=reader.optional(key=SegmentKey.PICKS),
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
            name=reader.required(key=DetectedEventKey.NAME),
            event_type=reader.required(key=DetectedEventKey.EVENT_TYPE),
            timestamp=reader.required(key=DetectedEventKey.TIMESTAMP),
            tracked_object=reader.optional(key=DetectedEventKey.TRACKED_OBJECT),
            with_object=reader.optional(key=DetectedEventKey.WITH_OBJECT),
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
            kind=PlanNodeKind.of_recorded(kind=reader.required(key=PlanNodeKey.KIND)),
            label=reader.required(key=PlanNodeKey.LABEL),
            status=reader.required(key=PlanNodeKey.STATUS),
            children=[
                cls.from_json(data=child)
                for child in reader.optional(key=PlanNodeKey.CHILDREN, default=[])
            ],
            target=reader.optional(key=PlanNodeKey.TARGET),
            arm=reader.optional(key=PlanNodeKey.ARM),
            identifier=reader.optional(key=PlanNodeKey.IDENTIFIER),
            parent=reader.optional(key=PlanNodeKey.PARENT),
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
        robot = reader.optional(key=SceneKey.ROBOT)
        frames_per_second = reader.optional(
            key=SceneKey.FRAMES_PER_SECOND,
            default=reader.optional(key=SceneKey.LEGACY_FRAMES_PER_SECOND),
        )
        return cls(
            name=reader.required(key=SceneKey.NAME),
            frames_per_second=frames_per_second,
            trajectory=reader.optional(key=SceneKey.TRAJECTORY),
            statecharts=reader.optional(key=SceneKey.STATECHARTS),
            models=[
                ModelDescription.from_json(data=model)
                for model in reader.optional(key=SceneKey.MODELS, default=[])
            ],
            robot=None if robot is None else RobotDescription.from_json(data=robot),
            objects=[
                ObjectDescription.from_json(data=entry)
                for entry in reader.optional(key=SceneKey.OBJECTS, default=[])
            ],
            segments=[
                Segment.from_json(data=segment)
                for segment in reader.optional(key=SceneKey.SEGMENTS, default=[])
            ],
            plan_trees=[
                PlanNode.from_json(data=tree)
                for tree in reader.optional(key=SceneKey.PLAN_TREES, default=[])
            ],
            detected_events=[
                DetectedEvent.from_json(data=event)
                for event in reader.optional(key=SceneKey.DETECTED_EVENTS, default=[])
            ],
        )


@dataclass(frozen=True, kw_only=True)
class Trajectory:
    """The joint values of every recorded frame."""

    frames: list[dict[str, float]]
    """The value of each joint, by name, in every frame."""

    frame_times: list[float] = field(default_factory=list)
    """When each frame was recorded, in seconds."""

    def frame_count(self) -> int:
        """
        :return: How many frames the trajectory holds.
        """
        return len(self.frames)

    @classmethod
    def from_json(cls, *, data: Any) -> Self:
        """
        :param data: The decoded JSON object of a trajectory file.
        :return: The trajectory.
        """
        reader = DocumentReader(data=data, document="trajectory")
        return cls(
            frames=[dict(frame) for frame in reader.required(key=TrajectoryKey.FRAMES)],
            frame_times=list(
                reader.optional(key=TrajectoryKey.FRAME_TIMES, default=[])
            ),
        )
