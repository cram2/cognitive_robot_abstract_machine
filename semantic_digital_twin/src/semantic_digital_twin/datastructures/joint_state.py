"""
Joint states: target positions of a set of connections, such as the park position of a
robot's arm.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing_extensions import TYPE_CHECKING, Any, Type, Self

import numpy as np

from krrood.adapters.json_serializer import (
    DataclassJSONSerializer,
    from_json,
    SubclassJSONSerializer,
    to_json,
)
from semantic_digital_twin.adapters.world_entity_kwargs_tracker import (
    WorldEntityWithIDKwargsTracker,
)
from semantic_digital_twin.datastructures.definitions import JointStateType
from semantic_digital_twin.datastructures.exceptions import (
    ConnectionNotInJointStateError,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName

if TYPE_CHECKING:
    from semantic_digital_twin.robots.robot_parts import AbstractRobot
    from semantic_digital_twin.world import World
    from semantic_digital_twin.world_description.connections import ActiveConnection1DOF


@dataclass(kw_only=True)
class JointState(SubclassJSONSerializer):
    """
    Represents a specific joint state by mapping a set of connections to target values.
    """

    connections: list[ActiveConnection1DOF] = field(default_factory=list)
    """
    All connections in this state.
    """

    target_values: list[float] = field(default_factory=list)
    """
    All target values in this state, order has to correspond to the order of
    connections.
    """

    state_type: JointStateType | None = field(default=None)
    """
    A type to better describe this state.
    """

    name: PrefixedName = field(default=PrefixedName(name="JointState"))
    """
    A Name for this JointState.
    """

    _robot: AbstractRobot = field(init=False, default=None)

    def __len__(self):
        return len(self.connections)

    def __hash__(self):
        """
        Returns the hash of the joint state, which is based on the joint state name.

        This allows for proper comparison and storage in sets or dictionaries.
        """
        return hash((self.connections, self.target_values))

    def assign_to_robot(self, *, robot: AbstractRobot) -> None:
        """
        Assigns the joint state to the given robot.

        This method ensures that the joint state is only assigned to one robot at a
        time, and raises an error if it is already assigned to another robot.
        """
        if self._robot is not None and self._robot != robot:
            raise ValueError(
                f"Joint State {self.name} is already assigned to another robot: {self._robot.name}."
            )
        if self._robot is not None:
            return
        self._robot = robot

    def items(self):
        return zip(self.connections, self.target_values)

    def target_value(self, *, connection: ActiveConnection1DOF) -> float:
        """
        :param connection: One of :attr:`connections`.
        :raises ConnectionNotInJointStateError: If this state sets no target value for
            `connection`.
        :return: The position this state brings `connection` to, in its own units.
        """
        for state_connection, target_value in self.items():
            if state_connection == connection:
                return target_value
        raise ConnectionNotInJointStateError(joint_state=self, connection=connection)

    def is_achieved(self) -> bool:
        """
        Checks if the defined joint state is achieved.

        :return: True if all connections are in the specified target value, False
            otherwise
        """
        return all(
            [
                np.allclose(connection.position, target_value, atol=1e-2)
                for connection, target_value in zip(
                    self.connections, self.target_values
                )
            ]
        )

    def apply_to(self, *, world: World) -> None:
        """
        Write the target values of this joint state into the world.

        The whole state is announced as a single change.
        """
        with world.batch_state_changes():
            for connection, target_value in self.items():
                connection.position = target_value

    @classmethod
    def from_str_dict(cls, *, mapping: dict[str, float], world: World) -> Self:
        """
        :return: A joint state that moves the connections of ``world`` named by the keys
            of ``mapping`` to their values.
        """
        connections = [
            world.get_connection_by_name(name=name) for name in mapping.keys()
        ]
        return cls(connections=connections, target_values=list(mapping.values()))

    @classmethod
    def from_mapping(
        cls,
        *,
        mapping: dict[ActiveConnection1DOF, float],
        state_type: JointStateType = None,
        name: PrefixedName = PrefixedName(name="JointState"),
    ) -> Self:
        """
        :return: A joint state that moves the connections in ``mapping`` to their values.
        """
        return cls(
            state_type=state_type,
            name=name,
            connections=list(mapping.keys()),
            target_values=list(mapping.values()),
        )

    @classmethod
    def from_lists(
        cls, *, connections: list[ActiveConnection1DOF], targets: list[float]
    ) -> Self:
        """
        :return: A joint state that moves ``connections`` to ``targets``, in order.
        """
        return cls(connections=connections, target_values=targets)

    def to_json(self, **kwargs) -> dict[str, Any]:
        return {
            **super().to_json(**kwargs),
            "child_ids": [
                to_json(connection.child.id, **kwargs)
                for connection in self.connections
            ],
            "child_names": [
                to_json(connection.child.name, **kwargs)
                for connection in self.connections
            ],
            "target_values": self.target_values,
            "joint_state_type": to_json(self.state_type, **kwargs),
            "name": to_json(self.name, **kwargs),
        }

    @classmethod
    def _from_json(cls, *, data: dict[str, Any], **kwargs) -> Self:
        """
        Rebuild a joint state from :meth:`to_json`'s output, finding each connection
        through the child entity it connects.
        """
        # A connection carries no identifier of its own, so it is referenced the way
        # Connection itself is serialized: through the entities it joins. Names would
        # not do, since two instances of the same robot description name their joints
        # identically.
        tracker = WorldEntityWithIDKwargsTracker.from_kwargs(from_json_kwargs=kwargs)
        child_names = data.get("child_names") or [None] * len(data["child_ids"])
        connections = [
            tracker.get(
                key=from_json(child_id), name=from_json(child_name)
            ).parent_connection
            for child_id, child_name in zip(data["child_ids"], child_names)
        ]
        target_values = from_json(data["target_values"])
        state_type = from_json(data["joint_state_type"])
        name = from_json(data["name"])
        return cls(
            connections=connections,
            target_values=target_values,
            state_type=state_type,
            name=name,
        )

    def copy_for_world(self, *, world: World) -> JointState:
        """
        Creates a copy of this JointState for the given world.

        This is necessary when copying a robot to another world, as the connections in
        the new world will be different objects.
        """
        return JointState(
            connections=[c.copy_for_world(world=world) for c in self.connections],
            target_values=self.target_values.copy(),
            state_type=self.state_type,
            name=self.name,
        )


GripperState = JointState
ArmState = JointState
TorsoState = JointState
