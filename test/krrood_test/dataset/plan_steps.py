"""
Plans whose steps get their parameters from parameter mixins, in the shape of robot
plans: a step class inherits its kind of step first and every parameter mixin next to
it, so the fields a mixin adds are stored apart from the step's own.
"""

from __future__ import annotations

import enum
import math
from abc import ABC
from dataclasses import dataclass, field

import numpy as np

from typing_extensions import Self

from krrood.entity_query_language.core.mapped_variable import Attribute
from krrood.ormatic.data_access_objects.alternative_mappings import AlternativeMapping
from krrood.parametrization.feature_extraction.feature_definition import (
    FeatureDefinition,
)
from krrood.patterns.mixin import ParameterMixin

# %% what an inspection looks for


@dataclass(kw_only=True)
class InspectedItem(ABC):
    """
    Something an inspection looks for, named only by its class.
    """


@dataclass(kw_only=True)
class Cup(InspectedItem):
    """
    A cup to look for.
    """


@dataclass(kw_only=True)
class Bowl(InspectedItem):
    """
    A bowl to look for.
    """


# %% where a drive goes


@dataclass(kw_only=True)
class FloorGoal:
    """
    A spot on the floor, which computes its distance from the origin from its
    coordinates, as a pose computes its transform.
    """

    x: float
    """
    The coordinate along the first axis, in metres.
    """

    y: float
    """
    The coordinate along the second axis, in metres.
    """

    distance: float = field(init=False)
    """
    The distance of the spot from the origin, in metres.
    """

    def __post_init__(self) -> None:
        self.distance = math.hypot(self.x, self.y)


# %% where a turn faces


@dataclass(eq=False, init=False, kw_only=True)
class Heading:
    """
    The direction a turn faces, stored as a vector of its components, as a pose stores
    its coordinates; only its mapping names the components.
    """

    components: tuple[float, float]
    """
    The components along the first and the second axis.
    """

    reference: Gripper | None
    """
    The gripper the heading is given relative to; ``None`` for a heading in the world.
    """

    def __init__(
        self,
        components: tuple[float, float] = (0.0, 0.0),
        reference: Gripper | None = None,
    ) -> None:
        """
        :param components: The components along the first and the second axis.
        :param reference: The gripper the heading is given relative to.
        """
        self.components = components
        self.reference = reference

    @property
    def x(self) -> float:
        """
        The component along the first axis.
        """
        return self.components[0]

    @property
    def y(self) -> float:
        """
        The component along the second axis.
        """
        return self.components[1]


@dataclass(kw_only=True, eq=False)
class HeadingMapping(AlternativeMapping[Heading]):
    """
    A stored heading, by its components.
    """

    x: float
    """
    The component along the first axis.
    """

    y: float
    """
    The component along the second axis.
    """

    reference: Gripper | None = None
    """
    The gripper the heading is given relative to.
    """

    @classmethod
    def from_domain_object(cls, *, obj: Heading) -> Self:
        return cls(x=obj.x, y=obj.y, reference=obj.reference)

    def to_domain_object(self) -> Heading:
        return Heading(components=(self.x, self.y), reference=self.reference)


class TurnSignal(enum.Enum):
    """
    The side a turn is signalled to.
    """

    LEFT = enum.auto()
    RIGHT = enum.auto()


class TurnSpeed(enum.IntEnum):
    """
    How fast a turn is taken, as the level a controller numbers it by.
    """

    SLOW = 1
    FAST = 2


# %% what a grasp is made with


@dataclass(kw_only=True, eq=False)
class Finger:
    """
    A finger of a gripper.
    """

    length: float
    """
    How long the finger is, in metres.
    """


@dataclass(kw_only=True, eq=False)
class Mounted(ABC):
    """
    Something mounted on the robot, which a step may refer to whatever it is.
    """


@dataclass(kw_only=True, eq=False)
class Gripper(Mounted):
    """
    A gripper of the robot: an object of the robot's world that a plan refers to rather
    than builds.
    """

    mount_height: float
    """
    How high the gripper is mounted, in metres.
    """

    serial_number: int
    """
    The number the maker gave the gripper, which says nothing about how it grasps.
    """

    fingers: list[Finger] = field(default_factory=list)
    """
    The fingers of the gripper.
    """


@dataclass(kw_only=True, eq=False)
class GripperFeatures(FeatureDefinition[Gripper]):
    """
    A gripper is told apart by how it is mounted, not by what only identifies it.
    """

    is_mounted_high: bool
    """
    Whether the gripper is mounted above the height of a table.
    """

    @classmethod
    def from_instance(cls, *, instance: Gripper) -> Self:
        return cls(
            associated_object=instance, is_mounted_high=instance.mount_height > 1
        )

    @classmethod
    def excluded_features(cls) -> list[Attribute]:
        return [cls.symbolic_object.serial_number, cls.symbolic_object.fingers]


# %% the parameters steps share


class LiftHeight(enum.Enum):
    """
    The heights a lift brings the robot's torso to.
    """

    LOW = enum.auto()
    HIGH = enum.auto()


@dataclass(kw_only=True, eq=False)
class HasLiftHeightParameter(ParameterMixin):
    """
    Mixin for steps that bring the torso to a height.
    """

    lift_height: LiftHeight
    """
    The height the step brings the torso to.
    """


@dataclass(kw_only=True, eq=False)
class HasDriveSpeedParameter(ParameterMixin):
    """
    Mixin for steps that drive the robot's base.
    """

    drive_speed: float
    """
    How fast the base drives, in metres per second.
    """


@dataclass(kw_only=True, eq=False)
class HasFloorGoalParameter(ParameterMixin):
    """
    Mixin for steps that drive the robot's base to a spot on the floor.
    """

    floor_goal: FloorGoal
    """
    Where the base ends up.
    """


@dataclass(kw_only=True, eq=False)
class HasGripperParameter(ParameterMixin):
    """
    Mixin for steps that grasp with a gripper.
    """

    gripper: Gripper
    """
    The gripper the step grasps with.
    """


# %% the steps


@dataclass(kw_only=True, eq=False)
class PlanStep(ABC):
    """
    A step of a plan, of which only its concrete kinds are ever taken.
    """


@dataclass(kw_only=True, eq=False)
class LiftStep(PlanStep, HasLiftHeightParameter):
    """
    Brings the torso to a height.
    """


@dataclass(kw_only=True, eq=False)
class DriveStep(PlanStep, HasDriveSpeedParameter, HasFloorGoalParameter):
    """
    Drives the base to a spot on the floor.
    """


@dataclass(kw_only=True, eq=False)
class InspectStep(PlanStep):
    """
    Looks for an item of a class.
    """

    looked_for: type[InspectedItem]
    """
    The class of the item looked for.
    """


@dataclass(kw_only=True, eq=False)
class RecheckStep(PlanStep):
    """
    Looks again, for an item of a class or for anything.
    """

    looked_for: type[InspectedItem] | None = None
    """
    The class of the item looked for; ``None`` to look for anything.
    """


@dataclass(kw_only=True, eq=False)
class GraspStep(PlanStep, HasGripperParameter):
    """
    Grasps with a gripper.
    """


@dataclass(kw_only=True, eq=False)
class Stopover:
    """
    A place a step pauses at.
    """

    distance: float
    """
    How far along the step the place is, in metres.
    """


@dataclass(kw_only=True, eq=False)
class TurnStep(PlanStep):
    """
    Turns to face a heading.
    """

    heading: Heading
    """
    The heading the turn faces.
    """

    speed: TurnSpeed
    """
    How fast the turn is taken.
    """

    signal: TurnSignal | None = None
    """
    The side the turn is signalled to; ``None`` for a turn that is not signalled.
    """

    watched_gripper: Gripper | None = None
    """
    The gripper the turn keeps in view; ``None`` for a turn that watches none.
    """

    stopover: Stopover | None = None
    """
    Where the turn pauses on its way, if anywhere.
    """


@dataclass(kw_only=True, eq=False)
class RegraspStep(PlanStep):
    """
    Lets go of an object with one gripper and takes it again with another, which may be
    the same gripper.
    """

    releasing_gripper: Gripper
    """
    The gripper that lets go.
    """

    taking_gripper: Gripper
    """
    The gripper that takes the object again.
    """


@dataclass(kw_only=True, eq=False)
class InspectionRound(PlanStep):
    """
    Inspects for items one after the other.
    """

    inspections: list[InspectStep]
    """
    The inspections, in the order they are taken.
    """


@dataclass(kw_only=True, eq=False)
class ParkStep(PlanStep):
    """
    Moves grippers to where they rest.
    """

    parked_grippers: list[Gripper]
    """
    The grippers that are moved.
    """


@dataclass(kw_only=True, eq=False)
class RouteStep(PlanStep):
    """
    Drives along headings one after the other.
    """

    headings: list[Heading]
    """
    The headings, in the order they are driven.
    """


@dataclass(kw_only=True, eq=False)
class InspectMountStep(PlanStep):
    """
    Inspects how something on the robot is mounted.
    """

    inspected_mount: Mounted
    """
    The thing whose mount is inspected.
    """


@dataclass(kw_only=True, eq=False)
class PatrolStep(PlanStep):
    """
    Walks a route and inspects for items on the way.
    """

    pace: float
    """
    How fast the patrol walks, in metres per second.
    """

    inspection_round: InspectionRound
    """
    The inspections taken on the way.
    """


class GripPreset(enum.Enum):
    """
    The presets a grip is taken with.
    """

    GENTLE = enum.auto()
    FIRM = enum.auto()


@dataclass(kw_only=True, eq=False)
class FingerTargets:
    """
    Where the fingers of a gripper are driven to.
    """

    fingers: list[Finger]
    """
    The fingers as they stand at their targets.
    """


@dataclass(kw_only=True, eq=False)
class Grip(ABC):
    """
    A grip a gripper is commanded into, by the targets of its fingers.
    """

    gripper: Gripper
    """
    The gripper that grips.
    """

    targets: FingerTargets
    """
    The targets the fingers are driven to.
    """


@dataclass(kw_only=True, eq=False)
class PresetGrip(Grip):
    """
    A grip whose finger targets follow from a preset.
    """

    @classmethod
    def from_preset(cls, *, gripper: Gripper, preset: GripPreset) -> Self:
        """
        :param gripper: The gripper that grips.
        :param preset: The preset of the grip.
        :return: The grip with the finger targets of the preset.
        """
        length = 0.1 if preset is GripPreset.GENTLE else 0.05
        return cls(
            gripper=gripper,
            targets=FingerTargets(fingers=[Finger(length=length) for _ in range(2)]),
        )

    @property
    def preset(self) -> GripPreset:
        """
        The preset the finger targets follow from.
        """
        if self.targets.fingers[0].length == 0.1:
            return GripPreset.GENTLE
        return GripPreset.FIRM


@dataclass(kw_only=True, eq=False)
class PresetGripMapping(AlternativeMapping[PresetGrip]):
    """
    A stored preset grip, by its gripper and its preset.
    """

    gripper: Gripper
    """
    The gripper that grips.
    """

    preset: GripPreset
    """
    The preset of the grip.
    """

    @classmethod
    def from_domain_object(cls, *, obj: PresetGrip) -> Self:
        return cls(gripper=obj.gripper, preset=obj.preset)

    def to_domain_object(self) -> PresetGrip:
        return PresetGrip.from_preset(gripper=self.gripper, preset=self.preset)


@dataclass(kw_only=True, eq=False)
class Search:
    """
    A search for an item, which holds a made up item of the class searched for.
    """

    target: InspectedItem
    """
    An item of the class searched for.
    """

    @property
    def target_class(self) -> type[InspectedItem]:
        """
        The class of the item searched for.
        """
        return type(self.target)


@dataclass(kw_only=True, eq=False)
class SearchMapping(AlternativeMapping[Search]):
    """
    A stored search, by the class of its target alone.
    """

    target_class: type[InspectedItem]
    """
    The class of the item searched for.
    """

    @classmethod
    def from_domain_object(cls, *, obj: Search) -> Self:
        return cls(target_class=type(obj.target))

    def to_domain_object(self) -> Search:
        return Search(target=self.target_class())


@dataclass(kw_only=True, eq=False)
class GripStep(PlanStep):
    """
    Commands a gripper into a grip.
    """

    grip: Grip
    """
    The grip, of any kind.
    """


@dataclass(kw_only=True, eq=False)
class StepPlan:
    """
    A plan that takes its steps in order.
    """

    steps: list[PlanStep]
    """
    The steps, in the order they are taken.
    """


# %% plans to learn from


@dataclass(kw_only=True)
class StepPlanWriter:
    """
    Writes plans of four shapes: a high lift alone, a low lift followed by a drive to a
    near spot, a drive to a far spot followed by an inspection for a cup, and a grasp
    with a gripper mounted high.
    """

    def plans(self, *, count: int, seed: int) -> list[StepPlan]:
        """
        :param count: The number of plans.
        :param seed: The seed of the random draws.
        :return: Plans cycling through the four shapes.
        """
        generator = np.random.default_rng(seed)
        shapes = [
            lambda: [LiftStep(lift_height=LiftHeight.HIGH)],
            lambda: [
                LiftStep(lift_height=LiftHeight.LOW),
                self.drive(near=True, generator=generator),
            ],
            lambda: [
                self.drive(near=False, generator=generator),
                InspectStep(looked_for=Cup),
            ],
            lambda: [
                GraspStep(
                    gripper=Gripper(
                        mount_height=float(generator.uniform(1.4, 1.6)),
                        serial_number=int(generator.integers(0, 1000)),
                    )
                )
            ],
        ]
        return [StepPlan(steps=shapes[index % len(shapes)]()) for index in range(count)]

    @staticmethod
    def drive(*, near: bool, generator: np.random.Generator) -> DriveStep:
        """
        :param near: Whether the spot is near the origin or far from it.
        :param generator: The random generator.
        :return: A drive to a spot, slow to a near spot and fast to a far one.
        """
        low, high = (1.0, 2.0) if near else (5.0, 6.0)
        return DriveStep(
            drive_speed=float(
                generator.uniform(0.2, 0.4) if near else generator.uniform(0.8, 1.0)
            ),
            floor_goal=FloorGoal(
                x=float(generator.uniform(low, high)),
                y=float(generator.uniform(0.0, 1.0)),
            ),
        )


@dataclass(kw_only=True)
class TurnPlanWriter:
    """
    Writes plans of one slow unsignalled turn, to a heading whose first component lies
    between 2 and 3 and whose second lies between -1 and -0.5, relative to a gripper
    mounted high.
    """

    def plans(self, *, count: int, seed: int) -> list[StepPlan]:
        """
        :param count: The number of plans.
        :param seed: The seed of the random draws.
        :return: The plans.
        """
        generator = np.random.default_rng(seed)
        return [
            StepPlan(
                steps=[
                    TurnStep(
                        speed=TurnSpeed.SLOW,
                        heading=Heading(
                            components=(
                                float(generator.uniform(2.0, 3.0)),
                                float(generator.uniform(-1.0, -0.5)),
                            ),
                            reference=Gripper(
                                mount_height=float(generator.uniform(1.4, 1.6)),
                                serial_number=int(generator.integers(0, 1000)),
                            ),
                        ),
                    )
                ]
            )
            for _ in range(count)
        ]


@dataclass(kw_only=True)
class RegraspPlanWriter:
    """
    Writes plans of one regrasp that lets go of an object and takes it again with the
    same gripper, mounted high.
    """

    lowest_mount_height: float = 1.4
    """
    The lowest height a gripper of the plans is mounted at, in metres.
    """

    highest_mount_height: float = 1.6
    """
    The highest height a gripper of the plans is mounted at, in metres.
    """

    def plans(self, *, count: int, seed: int) -> list[StepPlan]:
        """
        :param count: The number of plans.
        :param seed: The seed of the random draws.
        :return: The plans.
        """
        generator = np.random.default_rng(seed)
        plans = []
        for _ in range(count):
            gripper = Gripper(
                mount_height=float(
                    generator.uniform(
                        self.lowest_mount_height, self.highest_mount_height
                    )
                ),
                serial_number=int(generator.integers(0, 1000)),
            )
            plans.append(
                StepPlan(
                    steps=[
                        RegraspStep(releasing_gripper=gripper, taking_gripper=gripper)
                    ]
                )
            )
        return plans


@dataclass(kw_only=True)
class InspectionRoundPlanWriter:
    """
    Writes plans of one round of two inspections for a cup.
    """

    def plans(self, *, count: int) -> list[StepPlan]:
        """
        :param count: The number of plans.
        :return: The plans.
        """
        return [
            StepPlan(
                steps=[
                    InspectionRound(
                        inspections=[
                            InspectStep(looked_for=Cup),
                            InspectStep(looked_for=Cup),
                        ]
                    )
                ]
            )
            for _ in range(count)
        ]


@dataclass(kw_only=True)
class ParkPlanWriter:
    """
    Writes plans of one step that parks one gripper, mounted high, with two fingers.
    """

    def plans(self, *, count: int, seed: int) -> list[StepPlan]:
        """
        :param count: The number of plans.
        :param seed: The seed of the random draws.
        :return: The plans.
        """
        generator = np.random.default_rng(seed)
        return [
            StepPlan(
                steps=[
                    ParkStep(
                        parked_grippers=[
                            Gripper(
                                mount_height=float(generator.uniform(1.4, 1.6)),
                                serial_number=int(generator.integers(0, 1000)),
                                fingers=[Finger(length=0.1), Finger(length=0.1)],
                            )
                        ]
                    )
                ]
            )
            for _ in range(count)
        ]


@dataclass(kw_only=True)
class RoutePlanWriter:
    """
    Writes plans of one route along two headings, each pointing ahead and to the right.
    """

    def plans(self, *, count: int, seed: int) -> list[StepPlan]:
        """
        :param count: The number of plans.
        :param seed: The seed of the random draws.
        :return: The plans.
        """
        generator = np.random.default_rng(seed)
        return [
            StepPlan(
                steps=[
                    RouteStep(
                        headings=[
                            Heading(
                                components=(
                                    float(generator.uniform(2.0, 3.0)),
                                    float(generator.uniform(-1.0, -0.5)),
                                )
                            )
                            for _ in range(2)
                        ]
                    )
                ]
            )
            for _ in range(count)
        ]


@dataclass(kw_only=True)
class InspectMountPlanWriter:
    """
    Writes plans of one step that inspects the mount of a gripper mounted high.
    """

    def plans(self, *, count: int, seed: int) -> list[StepPlan]:
        """
        :param count: The number of plans.
        :param seed: The seed of the random draws.
        :return: The plans.
        """
        generator = np.random.default_rng(seed)
        return [
            StepPlan(
                steps=[
                    InspectMountStep(
                        inspected_mount=Gripper(
                            mount_height=float(generator.uniform(1.4, 1.6)),
                            serial_number=int(generator.integers(0, 1000)),
                        )
                    )
                ]
            )
            for _ in range(count)
        ]


@dataclass(kw_only=True)
class GripperUsePlanWriter:
    """
    Writes plans of one step: a grasp, mostly with a gripper mounted high, an inspection
    of a mount, mostly that of a gripper mounted low, or a lift, which uses no gripper.
    """

    low_mount_height: float = 0.5
    """
    The height of the grippers mounted low, in metres.
    """

    high_mount_height: float = 1.5
    """
    The height of the grippers mounted high, in metres.
    """

    def plans(self, *, repetitions: int) -> list[StepPlan]:
        """
        :param repetitions: How many times to write the ten plans.
        :return: For every repetition, three grasps with a gripper mounted high and one
            with a low one, three inspections of a low mount and one of a high one, and
            two lifts.
        """
        low, high = (
            Gripper(mount_height=mount_height, serial_number=serial_number)
            for serial_number, mount_height in enumerate(
                [self.low_mount_height, self.high_mount_height]
            )
        )
        return [
            StepPlan(steps=[step])
            for _ in range(repetitions)
            for step in [
                *(GraspStep(gripper=gripper) for gripper in [high, high, high, low]),
                *(
                    InspectMountStep(inspected_mount=gripper)
                    for gripper in [low, low, low, high]
                ),
                *(LiftStep(lift_height=LiftHeight.HIGH) for _ in range(2)),
            ]
        ]


@dataclass(kw_only=True)
class PatrolPlanWriter:
    """
    Writes plans of one patrol at a slow pace with a round of two inspections for a cup.
    """

    def plans(self, *, count: int, seed: int) -> list[StepPlan]:
        """
        :param count: The number of plans.
        :param seed: The seed of the random draws.
        :return: The plans.
        """
        generator = np.random.default_rng(seed)
        return [
            StepPlan(
                steps=[
                    PatrolStep(
                        pace=float(generator.uniform(0.4, 0.6)),
                        inspection_round=InspectionRound(
                            inspections=[
                                InspectStep(looked_for=Cup),
                                InspectStep(looked_for=Cup),
                            ]
                        ),
                    )
                ]
            )
            for _ in range(count)
        ]


@dataclass(kw_only=True)
class GripPlanWriter:
    """
    Writes plans of one firm preset grip of a gripper mounted high.
    """

    def plans(self, *, count: int, seed: int) -> list[StepPlan]:
        """
        :param count: The number of plans.
        :param seed: The seed of the random draws.
        :return: The plans.
        """
        generator = np.random.default_rng(seed)
        return [
            StepPlan(
                steps=[
                    GripStep(
                        grip=PresetGrip.from_preset(
                            gripper=Gripper(
                                mount_height=float(generator.uniform(1.4, 1.6)),
                                serial_number=int(generator.integers(0, 1000)),
                            ),
                            preset=GripPreset.FIRM,
                        )
                    )
                ]
            )
            for _ in range(count)
        ]


@dataclass(kw_only=True)
class DetourPlanWriter:
    """
    Writes plans of one slow turn that pauses on its way, one to two metres along.
    """

    def plans(self, *, count: int, seed: int) -> list[StepPlan]:
        """
        :param count: The number of plans.
        :param seed: The seed of the random draws.
        :return: The plans.
        """
        generator = np.random.default_rng(seed)
        return [
            StepPlan(
                steps=[
                    TurnStep(
                        speed=TurnSpeed.SLOW,
                        heading=Heading(components=(1.0, 0.0)),
                        stopover=Stopover(distance=float(generator.uniform(1.0, 2.0))),
                    )
                ]
            )
            for _ in range(count)
        ]
