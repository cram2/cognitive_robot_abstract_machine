"""
Changes to the structure of a world, recorded so they can be replayed, reverted and
synchronized between worlds.
"""

from __future__ import annotations

from copy import deepcopy
from functools import wraps

import numpy as np
import numpy.typing as npt
from typing_extensions import Any, Self, TYPE_CHECKING

from krrood.class_diagrams.collection_kind import CollectionKind
from krrood.adapters.json_serializer import (
    DataclassJSONSerializer,
    SubclassJSONSerializer,
    shallow_diff_json,
    JSONAttributeDiff,
    JSONData,
    to_json,
    from_json,
)
from semantic_digital_twin.mixin import SimulatorAdditionalProperty
from semantic_digital_twin.exceptions import (
    MissingWorldModificationContextError,
    MismatchingIDsInWorldModification,
)
from abc import abstractmethod, ABC
from dataclasses import dataclass, field, replace
from uuid import UUID

from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.adapters.world_entity_kwargs_tracker import (
    WorldEntityWithIDKwargsTracker,
)

if TYPE_CHECKING:
    from semantic_digital_twin.world import World
    from semantic_digital_twin.world_description.degree_of_freedom import (
        DegreeOfFreedom,
    )

    from semantic_digital_twin.world_description.world_entity import (
        KinematicStructureEntity,
        Connection,
        Actuator,
        WorldEntityWithID,
        SemanticAnnotation,
    )


@dataclass(kw_only=True)
class WorldModification(ABC):
    """
    An abstract base class representing a modification to the world which may be
    synchronized.
    """

    @abstractmethod
    def apply(self, *, world: World) -> None:
        """
        Apply this change to the given world.

        :param world: The world to modify.
        """

    @abstractmethod
    def revert(self, *, world: World) -> None:
        """
        Apply the inverse of this change to the given world, restoring it to the state
        it was in before this modification was applied.

        Like :meth:`apply`, reverting a modification is itself recorded in the world's
        modification history, so the history retains a full account of what happened.

        :param world: The world to modify.
        """

    @classmethod
    @abstractmethod
    def from_kwargs(cls, *, kwargs: dict[str, Any]) -> Self:
        """
        Factory to construct this change from the kwargs of its corresponding method in World decorated with
        `atomic_world_modification(modification=cls)`.

        :param kwargs: The kwargs of the function call.
        :return: A new instance.
        """
        raise NotImplementedError


@dataclass(kw_only=True)
class WorldModificationWithWorldEntityReference(WorldModification, ABC):
    """
    An abstract base class representing a modification to the world which may be
    synchronized, and which contains a reference to an entity in the world, as those
    cases may sometimes be treated differently (see World.__deepcopy__).
    """

    @abstractmethod
    def update_reference_for_world(self, *, world: World) -> Self:
        """
        Update the reference to the entity in the world to point to the corresponding
        entity in the given world.

        This is used when applying modifications to a copied world, to ensure that the
        references in the modifications point to the entities in the copied world rather
        than the original world.

        :param world: The world to update the reference for.
        """


@dataclass(kw_only=True)
class AddKinematicStructureEntityModification(
    WorldModificationWithWorldEntityReference
):
    """
    Addition of a body to the world.
    """

    kinematic_structure_entity: KinematicStructureEntity
    """
    The body that was added.
    """

    original_kinematic_structure_entity_id: UUID | None = field(default=None)
    """
    The ID of the body when this block was created.

    This is used to ensure the KinematicStructureEntity sent is the same as the one that
    was originally added. This should always be the case, but if for some reason its not
    it will be annoying to debug, and this check should be cheap anyways.
    """

    def __post_init__(self):
        self.original_kinematic_structure_entity_id = self.kinematic_structure_entity.id

    @classmethod
    def from_kwargs(cls, *, kwargs: dict[str, Any]) -> Self:
        return cls(kinematic_structure_entity=kwargs["kinematic_structure_entity"])

    def apply(self, *, world: World) -> None:
        if (
            not self.original_kinematic_structure_entity_id
            == self.kinematic_structure_entity.id
        ):
            raise MismatchingIDsInWorldModification(
                modification_type=self.__class__,
                original_uuids=[self.original_kinematic_structure_entity_id],
                actual_uuids=[self.kinematic_structure_entity.id],
            )
        world.add_kinematic_structure_entity(
            kinematic_structure_entity=self.kinematic_structure_entity
        )

    def revert(self, *, world: World) -> None:
        world.remove_kinematic_structure_entity(
            kinematic_structure_entity=self.kinematic_structure_entity
        )

    def update_reference_for_world(self, *, world: World) -> Self:
        return self.__class__(
            kinematic_structure_entity=self.kinematic_structure_entity.copy_for_world(
                world=world
            )
        )


@dataclass(kw_only=True)
class RemoveKinematicStructureEntityModification(WorldModification):
    """
    Removal of a body from the world.
    """

    kinematic_structure_id: UUID
    """
    The UUID of the body that was removed.
    """

    kinematic_structure_entity: KinematicStructureEntity | None = field(
        default=None, repr=False
    )
    """
    The body that was removed, kept so this modification can be reverted.
    """

    @classmethod
    def from_kwargs(cls, *, kwargs: dict[str, Any]) -> Self:
        kinematic_structure_entity = kwargs["kinematic_structure_entity"]
        return cls(
            kinematic_structure_id=kinematic_structure_entity.id,
            kinematic_structure_entity=kinematic_structure_entity,
        )

    def apply(self, *, world: World) -> None:
        world.remove_kinematic_structure_entity(
            kinematic_structure_entity=world.get_kinematic_structure_entity_by_id(
                entity_id=self.kinematic_structure_id
            )
        )

    def revert(self, *, world: World) -> None:
        world.add_kinematic_structure_entity(
            kinematic_structure_entity=self.kinematic_structure_entity
        )


class PlacesConnection(ABC):
    """
    A modification after which the world holds a connection at a new place, so whoever
    mirrors the world, such as a simulator, has to place it there too.
    """

    @abstractmethod
    def current_connection(self, *, world: World) -> Connection:
        """
        :param world: A world this modification was applied to.
        :return: The connection of ``world`` this modification placed, wherever it has
            moved since.
        """


@dataclass(kw_only=True)
class AddConnectionModification(
    WorldModificationWithWorldEntityReference, PlacesConnection, SubclassJSONSerializer
):
    """
    Addition of a connection to the world.

    It replays, copies and serializes the connection where it was added, with every
    other change made to the connection since.
    """

    connection: Connection
    """
    The connection that was added, which may have moved under another parent since.
    """

    original_child_id: UUID | None = field(default=None)
    """
    The id of the child the connection was added with.
    """

    original_parent: KinematicStructureEntity | None = field(default=None)
    """
    The entity the connection was added under.
    """

    original_parent_T_connection: HomogeneousTransformationMatrix3Dimensional | None = (
        field(default=None)
    )
    """
    The pose of the connection relative to :attr:`original_parent` when it was added.
    """

    def __post_init__(self):
        if self.original_parent is not None:
            return
        self.original_child_id = self.connection.child.id
        self.original_parent = self.connection.parent
        self.original_parent_T_connection = HomogeneousTransformationMatrix3Dimensional(
            data=self.connection.parent_T_connection_expression.to_np()
        )

    @classmethod
    def from_kwargs(cls, *, kwargs: dict[str, Any]) -> Self:
        return cls(connection=kwargs["connection"])

    def apply(self, *, world: World) -> None:
        if self.connection.child.id != self.original_child_id:
            raise MismatchingIDsInWorldModification(
                modification_type=self.__class__,
                original_uuids=[self.original_child_id],
                actual_uuids=[self.connection.child.id],
            )
        world.add_connection(
            connection=self.connection_as_added().copy_for_world(world=world)
        )

    def revert(self, *, world: World) -> None:
        world.remove_connection(connection=self.current_connection(world=world))

    def update_reference_for_world(self, *, world: World) -> Self:
        return self.__class__(
            connection=self.connection_as_added().copy_for_world(world=world)
        )

    def current_connection(self, *, world: World) -> Connection:
        return world.get_parent_connection_by_child_id(child_id=self.original_child_id)

    def connection_as_added(self) -> Connection:
        """
        :return: :attr:`connection` under :attr:`original_parent` at
            :attr:`original_parent_T_connection`, with every other change made to it
            since; the connection itself if it was never moved away.
        """
        if self.connection.parent.id == self.original_parent.id:
            return self.connection
        return self.connection.copy_with_new_parent(
            new_parent=self.original_parent,
            parent_T_connection_expression=self.original_parent_T_connection,
        )

    def to_json(self, **kwargs) -> dict[str, Any]:
        """
        Differs from :meth:`SubclassJSONSerializer.to_json` in writing
        :meth:`connection_as_added`, so a reader replaying the history in order finds
        every entity it refers to.
        """
        return DataclassJSONSerializer.to_json(
            instance=replace(self, connection=self.connection_as_added()), **kwargs
        )

    @classmethod
    def _from_json(cls, *, data: dict[str, Any], **kwargs) -> Self:
        return DataclassJSONSerializer.from_json(data=data, clazz=cls, **kwargs)


@dataclass(kw_only=True)
class RemoveConnectionModification(WorldModification):
    """
    Removal of a connection from the world.
    """

    parent_id: UUID
    """
    The UUID of the parent body of the removed connection.
    """

    child_id: UUID
    """
    The UUIDs of the entities connected by the removed connection.
    """

    connection: Connection | None = field(default=None, repr=False)
    """
    The connection that was removed, kept so this modification can be reverted.
    """

    @classmethod
    def from_kwargs(cls, *, kwargs: dict[str, Any]) -> Self:
        connection = kwargs["connection"]
        return cls(
            parent_id=connection.parent.id,
            child_id=connection.child.id,
            connection=connection,
        )

    def apply(self, *, world: World) -> None:
        parent = world.get_kinematic_structure_entity_by_id(entity_id=self.parent_id)
        child = world.get_kinematic_structure_entity_by_id(entity_id=self.child_id)
        world.remove_connection(
            connection=world.get_connection(parent=parent, child=child)
        )

    def revert(self, *, world: World) -> None:
        world.add_connection(connection=self.connection)


@dataclass(kw_only=True)
class MoveBranchModification(WorldModification, PlacesConnection):
    """
    Moving the connection above a branch, and the branch with it, under another parent.

    The connection itself stays in the world; only its parent, its pose relative to that
    parent and its id, which follows from parent and child, change.
    """

    child_id: UUID
    """
    The id of the root of the moved branch, the child of the moved connection.
    """

    new_parent_id: UUID
    """
    The id of the entity the connection was moved under.
    """

    new_parent_T_connection: HomogeneousTransformationMatrix3Dimensional
    """
    The pose of the connection relative to its new parent.
    """

    old_parent_id: UUID
    """
    The id of the entity the connection was attached to before.
    """

    old_parent_T_connection: HomogeneousTransformationMatrix3Dimensional
    """
    The pose of the connection relative to its old parent, kept so this modification can
    be reverted.
    """

    @classmethod
    def from_kwargs(cls, *, kwargs: dict[str, Any]) -> Self:
        connection = kwargs["connection"]
        return cls(
            child_id=connection.child.id,
            new_parent_id=kwargs["new_parent"].id,
            new_parent_T_connection=HomogeneousTransformationMatrix3Dimensional(
                data=kwargs["parent_T_connection"].to_np()
            ),
            old_parent_id=connection.parent.id,
            old_parent_T_connection=HomogeneousTransformationMatrix3Dimensional(
                data=connection.parent_T_connection_expression.to_np()
            ),
        )

    def apply(self, *, world: World) -> None:
        self._move_connection(
            world=world,
            parent_id=self.new_parent_id,
            parent_T_connection=self.new_parent_T_connection,
        )

    def revert(self, *, world: World) -> None:
        self._move_connection(
            world=world,
            parent_id=self.old_parent_id,
            parent_T_connection=self.old_parent_T_connection,
        )

    def current_connection(self, *, world: World) -> Connection:
        return world.get_parent_connection_by_child_id(child_id=self.child_id)

    def _move_connection(
        self,
        *,
        world: World,
        parent_id: UUID,
        parent_T_connection: HomogeneousTransformationMatrix3Dimensional,
    ) -> None:
        """
        Move the connection above the branch in ``world`` under the parent with
        ``parent_id``.

        :param world: The world to modify.
        :param parent_id: The id of the entity the connection is moved under.
        :param parent_T_connection: The pose of the connection relative to that entity.
        """
        world._move_connection(
            connection=self.current_connection(world=world),
            new_parent=world.get_kinematic_structure_entity_by_id(entity_id=parent_id),
            parent_T_connection=parent_T_connection,
        )


@dataclass(kw_only=True)
class AddDegreeOfFreedomModification(WorldModificationWithWorldEntityReference):
    """
    Addition of a degree of freedom to the world.
    """

    degree_of_freedom: DegreeOfFreedom
    """
    The degree of freedom that was added.
    """

    original_degree_of_freedom_id: UUID | None = field(default=None)

    def __post_init__(self):
        self.original_degree_of_freedom_id = self.degree_of_freedom.id

    @classmethod
    def from_kwargs(cls, *, kwargs: dict[str, Any]) -> Self:
        return cls(degree_of_freedom=kwargs["dof"])

    def apply(self, *, world: World) -> None:
        if not self.original_degree_of_freedom_id == self.degree_of_freedom.id:
            raise MismatchingIDsInWorldModification(
                modification_type=self.__class__,
                original_uuids=[self.original_degree_of_freedom_id],
                actual_uuids=[self.degree_of_freedom.id],
            )
        world.add_degree_of_freedom(dof=self.degree_of_freedom)

    def revert(self, *, world: World) -> None:
        world.remove_degree_of_freedom(dof=self.degree_of_freedom)

    def update_reference_for_world(self, *, world: World) -> Self:
        return self.__class__(
            degree_of_freedom=self.degree_of_freedom.copy_for_world(world=world)
        )


@dataclass(kw_only=True)
class RemoveDegreeOfFreedomModification(WorldModification):
    """
    Removal of a degree of freedom from the world.
    """

    degree_of_freedom_id: UUID
    """
    The UUID of the degree of freedom that was removed.
    """

    degree_of_freedom: DegreeOfFreedom | None = field(default=None, repr=False)
    """
    The degree of freedom that was removed, kept so this modification can be reverted.
    """

    state_before_removal: npt.NDArray[np.float64] | None = field(
        default=None, repr=False
    )
    """
    The position and derivatives the degree of freedom had when it was removed, given
    back to it when this modification is reverted.
    """

    @classmethod
    def from_kwargs(cls, *, kwargs: dict[str, Any]) -> Self:
        dof = kwargs["dof"]
        return cls(
            degree_of_freedom_id=dof.id,
            degree_of_freedom=dof,
            state_before_removal=dof._world.state[dof.id].data.copy(),
        )

    def apply(self, *, world: World) -> None:
        world.remove_degree_of_freedom(
            dof=world.get_degree_of_freedom_by_id(entity_id=self.degree_of_freedom_id)
        )

    def revert(self, *, world: World) -> None:
        world.add_degree_of_freedom(dof=self.degree_of_freedom)
        if self.state_before_removal is not None:
            world.state[self.degree_of_freedom_id] = self.state_before_removal


@dataclass(kw_only=True)
class AddSemanticAnnotationModification(WorldModification, SubclassJSONSerializer):
    """
    Addition of a semantic annotation, held as its JSON so that it can be rebuilt in
    another world.
    """

    semantic_annotation_json: JSONData

    semantic_annotation_id: UUID | None = field(default=None)
    """
    The ID of the semantic annotation that was added, kept so this modification can be
    reverted.
    """

    @classmethod
    def from_kwargs(cls, *, kwargs: dict[str, Any]) -> Self:
        semantic_annotation = kwargs["semantic_annotation"]
        return cls(
            semantic_annotation_json=to_json(semantic_annotation),
            semantic_annotation_id=semantic_annotation.id,
        )

    @classmethod
    def from_domain_object(cls, *, domain_object: SemanticAnnotation) -> Self:
        """
        :return: The modification that adds ``domain_object`` to a world.
        """
        return cls(
            semantic_annotation_json=to_json(domain_object),
            semantic_annotation_id=domain_object.id,
        )

    def apply(self, *, world: World) -> None:
        tracker = WorldEntityWithIDKwargsTracker.from_world(world=world)
        kwargs = tracker.create_kwargs()
        world.add_semantic_annotation(
            semantic_annotation=from_json(self.semantic_annotation_json, **kwargs)
        )

    def revert(self, *, world: World) -> None:
        world.remove_semantic_annotation(
            semantic_annotation=world.get_semantic_annotation_by_id(
                entity_id=self.semantic_annotation_id
            )
        )

    # Written by hand rather than from the fields: the annotation stays json until
    # :meth:`apply` builds it against the world it is applied to, which the generic
    # serialization would rob it of by building it while reading the modification.
    def to_json(self, **kwargs) -> dict[str, Any]:
        return {
            **super().to_json(**kwargs),
            "semantic_annotation_json": self.semantic_annotation_json,
            "semantic_annotation_id": to_json(self.semantic_annotation_id, **kwargs),
        }

    @classmethod
    def _from_json(cls, *, data: dict[str, Any], **kwargs) -> Self:
        return cls(
            semantic_annotation_json=data["semantic_annotation_json"],
            semantic_annotation_id=from_json(data["semantic_annotation_id"], **kwargs),
        )


@dataclass(kw_only=True)
class RemoveSemanticAnnotationModification(WorldModification, SubclassJSONSerializer):
    """
    Removal of a semantic annotation.
    """

    semantic_annotation_id: UUID

    semantic_annotation_json: JSONData | None = field(default=None)
    """
    The semantic annotation that was removed, kept so this modification can be reverted.
    """

    @classmethod
    def from_kwargs(cls, *, kwargs: dict[str, Any]) -> Self:
        semantic_annotation = kwargs["semantic_annotation"]
        return cls(
            semantic_annotation_id=semantic_annotation.id,
            semantic_annotation_json=to_json(semantic_annotation),
        )

    def apply(self, *, world: World) -> None:
        world.remove_semantic_annotation(
            semantic_annotation=world.get_semantic_annotation_by_id(
                entity_id=self.semantic_annotation_id
            )
        )

    def revert(self, *, world: World) -> None:
        tracker = WorldEntityWithIDKwargsTracker.from_world(world=world)
        kwargs = tracker.create_kwargs()
        world.add_semantic_annotation(
            semantic_annotation=from_json(self.semantic_annotation_json, **kwargs)
        )

    def to_json(self, **kwargs) -> dict[str, Any]:
        return {
            **super().to_json(**kwargs),
            "semantic_annotation_id": to_json(self.semantic_annotation_id, **kwargs),
            "semantic_annotation_json": self.semantic_annotation_json,
        }

    @classmethod
    def _from_json(cls, *, data: dict[str, Any], **kwargs) -> Self:
        return cls(
            semantic_annotation_id=from_json(data["semantic_annotation_id"], **kwargs),
            semantic_annotation_json=data["semantic_annotation_json"],
        )


@dataclass(kw_only=True)
class AddWorldSimulatorPropertyModification(WorldModification):
    """
    Addition of a simulator property to the world itself, such as a MuJoCo tendon.
    """

    simulator_property: SimulatorAdditionalProperty
    """
    The property that was added.
    """

    @classmethod
    def from_kwargs(cls, *, kwargs: dict[str, Any]) -> Self:
        return cls(simulator_property=kwargs["simulator_property"])

    def apply(self, *, world: World) -> None:
        world.add_simulator_property(
            simulator_property=deepcopy(self.simulator_property)
        )

    def revert(self, *, world: World) -> None:
        world.remove_simulator_property(simulator_property=self.simulator_property)


@dataclass(kw_only=True)
class RemoveWorldSimulatorPropertyModification(WorldModification):
    """
    Removal of a simulator property from the world itself.
    """

    simulator_property: SimulatorAdditionalProperty
    """
    The property that was removed.
    """

    @classmethod
    def from_kwargs(cls, *, kwargs: dict[str, Any]) -> Self:
        return cls(simulator_property=kwargs["simulator_property"])

    def apply(self, *, world: World) -> None:
        world.remove_simulator_property(simulator_property=self.simulator_property)

    def revert(self, *, world: World) -> None:
        world.add_simulator_property(
            simulator_property=deepcopy(self.simulator_property)
        )


@dataclass(kw_only=True)
class AddActuatorModification(WorldModificationWithWorldEntityReference):
    """
    Addition of an actuator, together with the degrees of freedom it drives.
    """

    actuator: Actuator
    """
    The actuator that was added.
    """

    original_actuator_id: UUID | None = field(default=None)
    """
    The id the actuator had when it was added, checked again when this modification is
    applied.
    """

    degree_of_freedom_ids: list[UUID] = field(default_factory=list)
    """
    The ids of the degrees of freedom the actuator drives, attached to an actuator that
    drives none when this modification is applied.
    """

    def __post_init__(self) -> None:
        """
        Record the id of the actuator and, unless given, the ids of the degrees of
        freedom it drives now.
        """
        self.original_actuator_id = self.actuator.id
        if not self.degree_of_freedom_ids:
            self.degree_of_freedom_ids = [
                degree_of_freedom.id for degree_of_freedom in self.actuator.dofs
            ]

    @classmethod
    def from_kwargs(cls, *, kwargs: dict[str, Any]) -> Self:
        return cls(actuator=kwargs["actuator"])

    def apply(self, *, world: World) -> None:
        if not self.original_actuator_id == self.actuator.id:
            raise MismatchingIDsInWorldModification(
                modification_type=self.__class__,
                original_uuids=[self.original_actuator_id],
                actual_uuids=[self.actuator.id],
            )
        if not self.actuator.dofs:
            for degree_of_freedom_id in self.degree_of_freedom_ids:
                self.actuator.add_dof(
                    dof=world.get_degree_of_freedom_by_id(
                        entity_id=degree_of_freedom_id
                    )
                )
        world.add_actuator(actuator=self.actuator)

    def revert(self, *, world: World) -> None:
        world.remove_actuator(actuator=self.actuator)

    def update_reference_for_world(self, *, world: World) -> Self:
        return self.__class__(actuator=self.actuator.copy_for_world(world=world))


@dataclass(kw_only=True)
class RemoveActuatorModification(WorldModification):
    """
    Removal of an actuator.
    """

    actuator_id: UUID

    actuator: Actuator | None = field(default=None, repr=False)
    """
    The actuator that was removed, kept so this modification can be reverted.
    """

    @classmethod
    def from_kwargs(cls, *, kwargs: dict[str, Any]) -> Self:
        actuator = kwargs["actuator"]
        return cls(actuator_id=actuator.id, actuator=actuator)

    def apply(self, *, world: World) -> None:
        world.remove_actuator(
            actuator=world.get_actuator_by_id(entity_id=self.actuator_id)
        )

    def revert(self, *, world: World) -> None:
        world.add_actuator(actuator=self.actuator)


@dataclass(kw_only=True)
class WorldModelModificationBlock:
    """
    A sequence of WorldModelModifications that were applied to the world within one
    `with world.modify_world()` context.
    """

    modifications: list[WorldModification] = field(default_factory=list)
    """
    The list of modifications to apply to the world.
    """

    def apply(self, *, world: World) -> None:
        """
        Apply all modifications in this block, in the order they were made.

        :param world: The world to modify.
        """
        for modification in self.modifications:
            modification.apply(world=world)

    def revert(self, *, world: World) -> None:
        """
        Revert all modifications in this block, most recently applied first, restoring
        the world to the state it was in before this block was applied.

        :param world: The world to modify.
        """
        for modification in reversed(self.modifications):
            modification.revert(world=world)

    def update_references_for_world_and_apply(self, *, world: World) -> None:
        """
        Update the references in the modifications to point to the corresponding
        entities in the given world, and then apply the modifications to the world. This
        is used when applying modifications to a copied world, to ensure that the
        references in the modifications point to the entities in the copied world rather
        than the original world.

        :param world: The world to update the references for.
        """
        for modification in self.modifications:
            modification_in_world = modification
            if isinstance(modification, WorldModificationWithWorldEntityReference):
                modification_in_world = modification.update_reference_for_world(
                    world=world
                )

            modification_in_world.apply(world=world)

    def __iter__(self):
        return iter(self.modifications)

    def __getitem__(self, item):
        return self.modifications[item]

    def __len__(self):
        return len(self.modifications)

    def append(self, *, modification: WorldModification) -> None:
        """
        Append a modification to the end of this block.
        """
        self.modifications.append(modification)


@dataclass(kw_only=True)
class DegreeOfFreedomHardwareInterfaceValue:
    """
    The ``has_hardware_interface`` flag one degree of freedom had at some point in time.
    """

    degree_of_freedom_id: UUID
    """
    The UUID of the degree of freedom.
    """

    has_hardware_interface: bool
    """
    Whether the degree of freedom had a hardware interface.
    """


@dataclass(kw_only=True)
class SetDofHasHardwareInterface(WorldModification):
    """
    Change of whether degrees of freedom have a hardware interface.
    """

    degree_of_freedom_ids: list[UUID]
    value: bool

    previous_values: list[DegreeOfFreedomHardwareInterfaceValue] = field(
        default_factory=list
    )
    """
    The ``has_hardware_interface`` value of every affected degree of freedom before this
    modification was applied, kept so this modification can be reverted.
    """

    def apply(self, *, world: World) -> None:
        world.set_dofs_has_hardware_interface(
            dofs=[
                world.get_degree_of_freedom_by_id(entity_id=dof_id)
                for dof_id in self.degree_of_freedom_ids
            ],
            value=self.value,
        )

    def revert(self, *, world: World) -> None:
        dofs_by_previous_value: dict[bool, list[DegreeOfFreedom]] = {}
        for previous_value in self.previous_values:
            dof = world.get_degree_of_freedom_by_id(
                entity_id=previous_value.degree_of_freedom_id
            )
            dofs_by_previous_value.setdefault(
                previous_value.has_hardware_interface, []
            ).append(dof)
        for value, dofs in dofs_by_previous_value.items():
            world.set_dofs_has_hardware_interface(dofs=dofs, value=value)

    @classmethod
    def from_kwargs(cls, *, kwargs: dict[str, Any]) -> Self:
        dofs = list(kwargs["dofs"])
        return cls(
            degree_of_freedom_ids=[dof.id for dof in dofs],
            value=kwargs["value"],
            previous_values=[
                DegreeOfFreedomHardwareInterfaceValue(
                    degree_of_freedom_id=dof.id,
                    has_hardware_interface=dof.has_hardware_interface,
                )
                for dof in dofs
            ],
        )

    def to_json(self, **kwargs) -> dict[str, Any]:
        return {
            **super().to_json(**kwargs),
            "degree_of_freedom_ids": [
                to_json(dof_id, **kwargs) for dof_id in self.degree_of_freedom_ids
            ],
            "value": self.value,
            "previous_values": to_json(self.previous_values, **kwargs),
        }

    @classmethod
    def _from_json(cls, *, data: dict[str, Any], **kwargs: Any) -> Self:
        """
        Rebuild the modification from :meth:`to_json`'s output.
        """
        return cls(
            degree_of_freedom_ids=[
                from_json(_id) for _id in data["degree_of_freedom_ids"]
            ],
            value=data["value"],
            previous_values=from_json(data["previous_values"], **kwargs),
        )


@dataclass(kw_only=True)
class AttributeUpdateModification(WorldModification, SubclassJSONSerializer):
    """
    An update to one or more attributes of an entity in the world.

    This is used when decorating a method with  @synchronized_attribute_modification
    """

    entity_id: UUID
    """
    The UUID of the entity that was updated.
    """

    updated_kwargs_json_list: list[JSONAttributeDiff]
    """
    The list of attribute names and their new values.
    """

    @classmethod
    def from_kwargs(cls, *, kwargs: dict[str, Any]) -> Self:
        return cls(
            entity_id=from_json(kwargs["entity_id"], **kwargs),
            updated_kwargs_json_list=from_json(kwargs["updated_kwargs"], **kwargs),
        )

    def apply(self, *, world: World) -> None:
        tracker = WorldEntityWithIDKwargsTracker.from_world(world=world)
        kwargs = tracker.create_kwargs()
        entity = world.get_world_entity_with_id_by_id(entity_id=self.entity_id)
        for diff in self.updated_kwargs_json_list:
            current_value = getattr(entity, diff.attribute_name)
            if isinstance(current_value, CollectionKind.ELEMENT_SEQUENCE.value):
                self._apply_to_list(
                    world=world, current_value=current_value, diff=diff, **kwargs
                )
            else:
                obj = self._resolve_item(
                    world=world, item=from_json(diff.added_values[0], **kwargs)
                )
                setattr(entity, diff.attribute_name, obj)
        world._model_manager.current_model_modification_block.append(modification=self)

    def revert(self, *, world: World) -> None:
        """
        Apply :meth:`inverse`, so that the inverse is what the history records and what
        a synchronized world receives, as for every other modification.
        """
        self.inverse().apply(world=world)

    def inverse(self) -> AttributeUpdateModification:
        """
        :return: The update that gives the attributes back the values this one replaced.
        """
        return AttributeUpdateModification(
            entity_id=self.entity_id,
            updated_kwargs_json_list=[
                JSONAttributeDiff(
                    attribute_name=diff.attribute_name,
                    added_values=diff.removed_values,
                    removed_values=diff.added_values,
                )
                for diff in self.updated_kwargs_json_list
            ],
        )

    def _apply_to_list(
        self,
        *,
        world: World,
        current_value: list[Any],
        diff: JSONAttributeDiff,
        **kwargs: Any,
    ) -> None:
        """
        Apply ``diff`` to the list ``current_value`` in place, with the items it adds
        and removes resolved in ``world``.
        """
        diff.apply_to_list(
            items=current_value,
            removed_items=[
                self._resolve_item(world=world, item=from_json(raw_json, **kwargs))
                for raw_json in diff.removed_values
            ],
            added_items=[
                self._resolve_item(world=world, item=from_json(raw_json, **kwargs))
                for raw_json in diff.added_values
            ],
        )

    def _resolve_item(self, *, world: World, item: Any) -> Any:
        """
        :return: The world entity of ``world`` with the id ``item``, if ``item`` is an id;
            ``item`` itself otherwise.
        """
        if isinstance(item, UUID):
            return world.get_world_entity_with_id_by_id(entity_id=item)
        return item

    # Written by hand rather than from the fields: the values an attribute gained and
    # lost stay json until :meth:`apply` builds them against the world it is applied to,
    # which the generic serialization would rob them of.
    def to_json(self, **kwargs) -> dict[str, Any]:
        return {
            **super().to_json(**kwargs),
            "entity_id": to_json(self.entity_id, **kwargs),
            "updated_kwargs_json_list": to_json(
                self.updated_kwargs_json_list, **kwargs
            ),
        }

    @classmethod
    def _from_json(cls, *, data: dict[str, Any], **kwargs) -> Self:
        return cls(
            entity_id=from_json(data["entity_id"], **kwargs),
            updated_kwargs_json_list=from_json(
                data["updated_kwargs_json_list"], **kwargs
            ),
        )


def synchronized_attribute_modification(func):
    """
    Decorator to synchronize attribute modifications.

    Ensures that any modifications to the attributes of an instance of WorldEntityWithID are properly recorded and any
    resultant changes are appended to the current model modification block in the world model manager. Keeps track of
    the pre- and post-modification states of the object to compute the differences and maintain a log of updates.

    ..warning::
        This only works for WorldEntityWithID which are also completely JSONSerializable without any many-to-many/one objects
        out side of other WorldEntityWithID
    """

    @wraps(func)
    def wrapper(self: WorldEntityWithID, *args: Any, **kwargs: Any) -> Any:
        """
        Call ``func`` and record the attributes it changed as an
        :class:`AttributeUpdateModification` of the entity's world.
        """
        if not self._world._model_manager.has_open_modification:
            raise MissingWorldModificationContextError(function=func)

        object_before_change = to_json(self)
        result = func(self, *args, **kwargs)
        object_after_change = to_json(self)

        tracker = WorldEntityWithIDKwargsTracker.from_world(world=self._world)
        tracker_kwargs = tracker.create_kwargs()

        diff = shallow_diff_json(
            object_before_change, object_after_change, **tracker_kwargs
        )

        current_model_modification_block = (
            self._world.get_world_model_manager().current_model_modification_block
        )
        current_model_modification_block.append(
            modification=AttributeUpdateModification.from_kwargs(
                kwargs={
                    "entity_id": to_json(self.id),
                    "updated_kwargs": to_json(diff),
                    **tracker_kwargs,
                }
            )
        )
        return result

    return wrapper
