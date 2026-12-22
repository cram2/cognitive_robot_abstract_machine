"""
Motion statechart tasks that drive a Griplink gripper through its ROS 2 action servers,
one task per griplink action.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from collections.abc import Mapping
from enum import IntEnum

from griplink_interfaces.action import Flexgrip, Flexrelease, Grip, Release
from rclpy.task import Future

from cramph.node import StatechartNode
from giskardpy.motion_statechart.exceptions import (
    GriplinkParameterOutOfRangeError,
    NoGriplinkEndpoint,
)
from giskardpy.motion_statechart.tasks.gripper import (
    MoveFingers,
    MovesGripperToConfiguration,
)
from krrood.patterns.classproperty import classproperty
from semantic_digital_twin.datastructures.robots.gripper_configuration import (
    GripperConfiguration,
)
from semantic_digital_twin.robots.griplink_gripper import (
    GriplinkCommand,
    GriplinkEndpoint,
    GriplinkFlexConfiguration,
    GriplinkGripperConfiguration,
    GriplinkGripPreset,
    GriplinkPresetConfiguration,
)
from giskardpy.motion_statechart.ros2_nodes.action_servers import (
    Action,
    ActionResult,
    ActionServerTask,
)

logger = logging.getLogger(__name__)


class GriplinkStatus(IntEnum):
    """
    The status values a griplink action server reports in its result.
    """

    SUCCESS = 0
    OVERRUN = 1
    RANGE_ERROR = 2
    NOT_AVAILABLE = 3
    NOT_INITIALIZED = 4
    TIMEOUT = 5
    INSUFFICIENT_RESOURCES = 6
    CHECKSUM_ERROR = 7
    ACCESS_DENIED = 8
    INVALID_HANDLE = 9
    INVALID_PARAMETER = 10
    INDEX_OUT_OF_BOUNDS = 11
    IO_ERROR = 12
    READ_ERROR = 13
    WRITE_ERROR = 14
    NOT_FOUND = 15
    NOT_OPEN = 16
    EXISTS = 17
    NO_COMM = 18
    STATE_CONFLICT = 19
    NOT_SUPPORTED = 20
    INCONSISTENT_DATA = 21
    CMD_SYNTAX = 22
    CMD_UNKNOWN = 23
    CMD_ABORTED = 24
    CMD_FAILED = 25
    AXIS_BLOCKED = 26
    PENDING = 27


# %% griplink action server tasks


@dataclass(eq=False, repr=False, kw_only=True)
class GriplinkActionServerTask(
    ActionServerTask[Action],
    MovesGripperToConfiguration,
    ABC,
):
    """
    Base class for tasks calling a griplink action server.

    Observes the gripper status the server reports in its result; subclasses build the
    goal for their griplink action.
    """

    @classproperty
    def task_types(cls) -> Mapping[GriplinkCommand, type[GriplinkActionServerTask]]:
        """
        The task each griplink command is executed with.
        """
        return {
            GriplinkCommand.GRIP: GriplinkGripActionServerTask,
            GriplinkCommand.RELEASE: GriplinkReleaseActionServerTask,
            GriplinkCommand.FLEXGRIP: GriplinkFlexgripActionServerTask,
            GriplinkCommand.FLEXRELEASE: GriplinkFlexreleaseActionServerTask,
        }

    @classproperty
    def commanded_actions(cls) -> frozenset[GriplinkCommand]:
        """
        The griplink commands this task is executed with: those calling the action it
        binds, or, if it binds none, those executed by one of its subclasses.
        """
        if cls.binds_generic_parameter(parameter=Action):
            return frozenset(
                command
                for command, task_type in cls.task_types.items()
                if task_type.message_type is cls.message_type
            )
        return frozenset(
            command
            for command, task_type in cls.task_types.items()
            if issubclass(task_type, cls)
        )

    @classmethod
    def task_type_executing(
        cls, *, command: GriplinkCommand
    ) -> type[GriplinkActionServerTask]:
        """
        :param command: One of :attr:`commanded_actions`.
        :return: This class if it binds an action, otherwise the task in
            :attr:`task_types` that executes `command`.
        """
        if cls.binds_generic_parameter(parameter=Action):
            return cls
        return cls.task_types[command]

    @classmethod
    def create_gripper_goal(
        cls,
        *,
        configuration: GripperConfiguration,
        finger_stall_minimum_time: float | None = None,
        tolerate_finger_stall: bool = False,
    ) -> StatechartNode:
        """
        Differs from :meth:`MovesGripperToConfiguration.create_gripper_goal` in driving a
        griplink gripper through the griplink action server serving the state of
        `configuration`; any other configuration is reached as
        :meth:`MoveFingers.create_gripper_goal` reaches it, which alone reads
        `finger_stall_minimum_time` and `tolerate_finger_stall`.

        :raises NoGriplinkEndpoint: If the gripper declares no endpoint for the state of
            a griplink configuration that executes it.
        """
        match configuration:
            case GriplinkPresetConfiguration():
                return GriplinkPresetActionServerTask.from_configuration(
                    configuration=configuration
                )
            case GriplinkFlexConfiguration():
                return GriplinkFlexActionServerTask.from_configuration(
                    configuration=configuration
                )
        return MoveFingers.create_gripper_goal(
            configuration=configuration,
            finger_stall_minimum_time=finger_stall_minimum_time,
            tolerate_finger_stall=tolerate_finger_stall,
        )

    @classmethod
    @abstractmethod
    def from_configuration(
        cls, *, configuration: GriplinkGripperConfiguration
    ) -> GriplinkActionServerTask:
        """
        :param configuration: The configuration to bring the gripper into.
        :return: A new task of this class or one of its subclasses, bringing the gripper
            into `configuration` through the endpoint serving its state.
        :raises NoGriplinkEndpoint: If the gripper declares no endpoint for that state
            that executes one of :attr:`commanded_actions`.
        """

    @classmethod
    def endpoint_serving(
        cls, *, configuration: GriplinkGripperConfiguration
    ) -> GriplinkEndpoint:
        """
        :param configuration: The configuration to bring the gripper into.
        :return: The endpoint the gripper of `configuration` declares for its state.
        :raises NoGriplinkEndpoint: If the gripper declares none, or one executing an
            action other than :attr:`commanded_actions`.
        """
        state_type = configuration.joint_state.state_type
        endpoint = configuration.end_effector.griplink_endpoint(state_type=state_type)
        if endpoint is None or endpoint.command not in cls.commanded_actions:
            raise NoGriplinkEndpoint(
                end_effector=configuration.end_effector, state_type=state_type
            )
        return endpoint

    def result_callback(self, *, future: Future) -> None:
        """
        Differs from :meth:`ActionServerTask.result_callback` in logging the gripper
        status the server reports.
        """
        super().result_callback(future=future)
        logger.info(f"Gripper status: {GriplinkStatus(self._result.result.status)}")

    def is_goal_reached(self, *, result: ActionResult) -> bool:
        return result.status == GriplinkStatus.SUCCESS


# %% stored grip presets


@dataclass(eq=False, repr=False, kw_only=True)
class GriplinkPresetActionServerTask(GriplinkActionServerTask[Action], ABC):
    """
    Calls the griplink action server of a griplink gripper with a stored grip preset.
    """

    grip_preset: GriplinkGripPreset = GriplinkGripPreset.PRESET_0
    """
    Grip preset the server executes.
    """

    @classmethod
    def from_configuration(
        cls, *, configuration: GriplinkPresetConfiguration
    ) -> GriplinkPresetActionServerTask:
        endpoint = cls.endpoint_serving(configuration=configuration)
        return cls.task_type_executing(command=endpoint.command)(
            action_topic=endpoint.action_topic,
            grip_preset=configuration.grip_preset,
        )

    def build_action_goal(self) -> None:
        self._action_goal = self.message_type.Goal(
            port=0,
            index=self.grip_preset.value,
        )


@dataclass(eq=False, repr=False, kw_only=True)
class GriplinkGripActionServerTask(GriplinkPresetActionServerTask[Grip]):
    """
    Closes a griplink gripper with a stored grip preset (``Grip``).
    """


@dataclass(eq=False, repr=False, kw_only=True)
class GriplinkReleaseActionServerTask(GriplinkPresetActionServerTask[Release]):
    """
    Opens a griplink gripper with a stored grip preset (``Release``).
    """


# %% flex grip to an opening width


@dataclass(eq=False, repr=False, kw_only=True)
class GriplinkFlexActionServerTask(GriplinkActionServerTask[Action], ABC):
    """
    Calls the griplink action server of a griplink gripper to move to a commanded
    opening width; parameters left unset take the defaults of the commanded action.
    """

    grip_position: float | None = None
    """
    Opening width of the gripper in m [-0.005..0.12].

    Converted to µm when building the goal message.
    """

    grip_force: float | None = None
    """
    Force the gripper applies to the object in N [30..300], rounded to one decimal.

    Converted to mN when building the Flexgrip goal message; ``Flexrelease`` has no
    force goal.
    """

    grip_velocity: float | None = None
    """
    Motion velocity of the gripper in m/s [0.005..0.35].

    Converted to µm/s when building the goal message.
    """

    grip_acceleration: float | None = None
    """
    Motion acceleration of the gripper in m/s² [0.1..4].

    Converted to µm/s² when building the goal message.
    """

    @classproperty
    @abstractmethod
    def default_grip_position(cls) -> float:
        """
        The opening width in m the gripper moves to unless :attr:`grip_position` is set.
        """

    @classproperty
    def default_grip_force(cls) -> float:
        """
        The force in N the gripper applies unless :attr:`grip_force` is set.
        """
        return 90.0

    @classproperty
    @abstractmethod
    def default_grip_velocity(cls) -> float:
        """
        The velocity in m/s the gripper moves with unless :attr:`grip_velocity` is set.
        """

    @classproperty
    @abstractmethod
    def default_grip_acceleration(cls) -> float:
        """
        The acceleration in m/s² the gripper moves with unless :attr:`grip_acceleration`
        is set.
        """

    @classmethod
    def from_configuration(
        cls, *, configuration: GriplinkFlexConfiguration
    ) -> GriplinkFlexActionServerTask:
        endpoint = cls.endpoint_serving(configuration=configuration)
        return cls.task_type_executing(command=endpoint.command)(
            action_topic=endpoint.action_topic,
            grip_position=configuration.grip_position,
            grip_force=configuration.grip_force,
            grip_velocity=configuration.grip_velocity,
            grip_acceleration=configuration.grip_acceleration,
        )

    def __post_init__(self) -> None:
        """
        Fills the parameters left unset with the defaults of the commanded action.

        :raises GriplinkParameterOutOfRangeError: If a parameter lies outside its
            documented interval.
        """
        super().__post_init__()
        if self.grip_position is None:
            self.grip_position = self.default_grip_position
        if self.grip_force is None:
            self.grip_force = self.default_grip_force
        if self.grip_velocity is None:
            self.grip_velocity = self.default_grip_velocity
        if self.grip_acceleration is None:
            self.grip_acceleration = self.default_grip_acceleration
        self._check_within(
            value=self.grip_position,
            parameter_name="grip_position",
            lower_bound=-0.005,
            upper_bound=0.12,
        )
        self._check_within(
            value=self.grip_force,
            parameter_name="grip_force",
            lower_bound=30.0,
            upper_bound=300.0,
        )
        self._check_within(
            value=self.grip_velocity,
            parameter_name="grip_velocity",
            lower_bound=0.005,
            upper_bound=0.35,
        )
        self._check_within(
            value=self.grip_acceleration,
            parameter_name="grip_acceleration",
            lower_bound=0.1,
            upper_bound=4.0,
        )

    @staticmethod
    def _check_within(
        *, value: float, parameter_name: str, lower_bound: float, upper_bound: float
    ) -> None:
        """
        :param value: The parameter value to check.
        :param parameter_name: The name of the parameter, for the error.
        :param lower_bound: The smallest accepted value.
        :param upper_bound: The largest accepted value.
        :raises GriplinkParameterOutOfRangeError: If the value is outside the interval.
        """
        if not lower_bound <= value <= upper_bound:
            raise GriplinkParameterOutOfRangeError(
                parameter_name=parameter_name,
                value=value,
                lower_bound=lower_bound,
                upper_bound=upper_bound,
            )

    def build_action_goal(self) -> None:
        self._action_goal = self.message_type.Goal(
            port=0,
            position=self._to_micrometres(value=self.grip_position),
            speed=self._to_micrometres(value=self.grip_velocity),
            acceleration=self._to_micrometres(value=self.grip_acceleration),
        )

    @staticmethod
    def _to_micrometres(*, value: float) -> int:
        """
        :param value: A length in metres or its per-second derivations.
        :return: The value the griplink controller expects, in the matching µm-scaled
            integer unit.
        """
        return round(value * 1_000_000)

    @staticmethod
    def _to_millinewtons(*, value: float) -> int:
        """
        :param value: A force in newtons.
        :return: The force the griplink controller expects, in integer millinewtons.
        """
        return round(value * 1000)


@dataclass(eq=False, repr=False, kw_only=True)
class GriplinkFlexgripActionServerTask(GriplinkFlexActionServerTask[Flexgrip]):
    """
    Flex grips a griplink gripper to the commanded opening width with the commanded
    force (``Flexgrip``).
    """

    @classproperty
    def default_grip_position(cls) -> float:
        return 0.0

    @classproperty
    def default_grip_velocity(cls) -> float:
        return 0.15

    @classproperty
    def default_grip_acceleration(cls) -> float:
        return 0.6

    def build_action_goal(self) -> None:
        """
        Differs from :meth:`GriplinkFlexActionServerTask.build_action_goal` in setting
        the commanded force.
        """
        super().build_action_goal()
        self._action_goal.force = self._to_millinewtons(value=self.grip_force)


@dataclass(eq=False, repr=False, kw_only=True)
class GriplinkFlexreleaseActionServerTask(GriplinkFlexActionServerTask[Flexrelease]):
    """
    Flex releases a griplink gripper to the commanded opening width (``Flexrelease``).
    """

    @classproperty
    def default_grip_position(cls) -> float:
        return 0.12

    @classproperty
    def default_grip_velocity(cls) -> float:
        return 0.25

    @classproperty
    def default_grip_acceleration(cls) -> float:
        return 2.0
