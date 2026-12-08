"""
The laboratory as a CRAM world: the bench's environment with its joints, the vessels and
the stopper as free bodies with their collision shapes, the closed cabinet panels the
environment leaves without collision, and the handles annotated for grasping.

Loading builds a planning world; it starts no motion and no simulation. Robots are
added through the usual :class:`~semantic_digital_twin.specifications.robots.RobotSpecification`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from typing_extensions import List

from semantic_digital_twin.adapters.package_resolver import (
    CompositePathResolver,
    FileUriResolver,
    PackageUriResolver,
)
from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.collision_checking.collision_rules import (
    AllowCollisionBetweenGroups,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import Handle
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Pose3Dimensional,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

from cramera_bridge.scenes.bundle_world import BundleEnvironment, PoseText
from cramera_protocol.laboratory.cabinet import CabinetStructure
from cramera_protocol.bundle.scene import ObjectDescription
from cramera_protocol.laboratory.layout import (
    BenchLayout,
    LaboratorySceneKey,
    LaboratorySemanticsKey,
    VesselDimensions,
)

# %% names


class LaboratoryHandle(StrEnum):
    """
    The frames on the laboratory's handle bars.
    """

    DRAWER = "laboratory_drawer_handle"
    """
    The bench drawer's handle.
    """

    RACK = "laboratory_rack_handle"
    """
    The carrying handle of the rack.
    """

    CABINET_LOWER = "laboratory_cabinet_lower_handle"
    """
    The handle of the lower cabinet door.
    """

    CABINET_MIDDLE = "laboratory_cabinet_middle_handle"
    """
    The handle of the middle cabinet door.
    """

    CABINET_RIGHT = "laboratory_cabinet_right_handle"
    """
    The handle of the right cabinet door.
    """

    CENTRIFUGE_LID = "laboratory_centrifuge_lid_handle"
    """
    The handle of the centrifuge's lid.
    """

    REFRIGERATOR_DOOR = "laboratory_refrigerator_door_handle"
    """
    The handle of the refrigerator's door.
    """


class LaboratoryLink(StrEnum):
    """
    The environment links the world refers to.
    """

    RACK = "laboratory_rack"
    """
    The rack, which the vessels rest in.
    """


# %% environment


@dataclass
class LaboratoryEnvironment(BundleEnvironment):
    """
    Builds CRAM worlds holding a laboratory bundle.
    """

    allow_support_contacts: bool = field(default=False, kw_only=True)
    """
    Whether collision checks leave out the contacts between the vessels and what they
    rest in: the rack, the centrifuge's rotor and the refrigerator; nothing else is left
    out.
    """

    @property
    def bench(self) -> BenchLayout:
        """
        The bench the bundle describes.
        """
        return BenchLayout.from_json(
            self.contents.scene.extensions[LaboratorySceneKey.LABORATORY]
        )

    @property
    def vessels(self) -> VesselDimensions:
        """
        The dimensions every vessel shares, from the bundle's semantics.
        """
        return VesselDimensions.from_json(
            self.contents.semantics.extensions[LaboratorySemanticsKey.VESSEL]
        )

    def populate(self, world: World) -> None:
        """
        Add the environment, the free objects with their collision shapes, the cabinet
        panels and the handle annotations.

        :param world: The world receiving the laboratory.
        """
        super().populate(world)
        self.annotate_handles(world)
        self.add_cabinet(world)
        if self.allow_support_contacts:
            self.allow_supports(world)

    def add_object(self, world: World, description: ObjectDescription) -> Body:
        """
        Add a free object from its own URDF, with its collision shapes and inertia, at
        its spawn pose; an object without a URDF is drawn from its mesh.

        :param world: The world receiving the object.
        :param description: The object's description.
        :return: The object's body.
        """
        if description.urdf is None:
            return super().add_object(world, description)
        path = self.directory / description.urdf
        model = URDFParser.from_file(
            file_path=str(path),
            prefix="",
            path_resolver=CompositePathResolver(
                resolvers=[
                    FileUriResolver(base_directory=str(path.parent)),
                    PackageUriResolver(),
                ]
            ),
        ).create_world()
        root = model.root.id
        world.merge_world_at_pose(
            other=model, pose=PoseText(description.spawn).native(world.root)
        )
        return world.get_kinematic_structure_entity_by_id(entity_id=root)

    def annotate_handles(self, world: World) -> None:
        """
        :param world: The world holding the laboratory.
        """
        with world.modify_world():
            for body in world.bodies:
                if body.name.name in LaboratoryHandle:
                    world.add_semantic_annotation(semantic_annotation=Handle(root=body))

    def add_cabinet(self, world: World) -> None:
        """
        :param world: The world holding the laboratory.
        """
        cabinet = CabinetStructure()
        BodySpecification(
            name=cabinet.name,
            shapes=ShapeCollection(
                shapes=[
                    Box(
                        origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                            x=panel.center[0], y=panel.center[1], z=panel.center[2]
                        ),
                        scale=Scale(x=panel.size[0], y=panel.size[1], z=panel.size[2]),
                    )
                    for panel in cabinet.panels()
                ]
            ),
            visual_shapes=ShapeCollection(),
        ).spawn(world=world)

    def supports(self, world: World) -> List[Body]:
        """
        :param world: The world holding the laboratory.
        :return: What the vessels rest in: the rack, and the centrifuge's rotor and the
            refrigerator where the bench has them.
        """
        bench = self.bench
        names = [LaboratoryLink.RACK.value]
        if bench.centrifuge is not None:
            names.append(bench.centrifuge.rotor_body)
        if bench.refrigerator is not None:
            names.append(bench.refrigerator.body)
        return [world.get_body_by_name(name=name) for name in names]

    def allow_supports(self, world: World) -> None:
        """
        :param world: The world holding the laboratory.
        """
        with world.modify_world():
            world.collision_manager.add_ignore_collision_rule(
                rule=AllowCollisionBetweenGroups(
                    body_group_a=[
                        world.get_body_by_name(name=placement.key)
                        for placement in self.bench.tubes
                    ],
                    body_group_b=self.supports(world),
                )
            )

    def centrifuge_holder_pose(self, identifier: str, world: World) -> Pose3Dimensional:
        """
        :param identifier: A holder of the centrifuge's rotor.
        :param world: A world holding the laboratory.
        :return: Where a seated vessel's bottom rests, in the rotor's frame.
        """
        centrifuge = self.bench.centrifuge
        position = {holder.identifier: holder.position for holder in centrifuge.slots}[
            identifier
        ]
        return Pose3Dimensional.from_xyz_rpy(
            x=position.x,
            y=position.y,
            z=position.z,
            reference_frame=world.get_body_by_name(name=centrifuge.rotor_body),
        )

    def refrigerator_holder_pose(
        self, identifier: str, world: World
    ) -> Pose3Dimensional:
        """
        :param identifier: A holder on a shelf of the refrigerator.
        :param world: A world holding the laboratory.
        :return: Where a stored vessel's bottom rests, in the refrigerator's frame.
        """
        refrigerator = self.bench.refrigerator
        position = {
            holder.identifier: holder.local_position for holder in refrigerator.slots
        }[identifier]
        return Pose3Dimensional.from_xyz_rpy(
            x=position.x,
            y=position.y,
            z=position.z,
            reference_frame=world.get_body_by_name(name=refrigerator.body),
        )

    def slot_pose(self, identifier: str, world: World) -> Pose3Dimensional:
        """
        :param identifier: A rack slot.
        :param world: A world holding the laboratory.
        :return: Where a vessel's bottom stands in the slot, in the world's root frame.
        """
        pose = self.bench.slot(identifier).pose
        return Pose3Dimensional.from_xyz_quaternion(
            pos_x=pose.x,
            pos_y=pose.y,
            pos_z=pose.z,
            quat_x=pose.qx,
            quat_y=pose.qy,
            quat_z=pose.qz,
            quat_w=pose.qw,
            reference_frame=world.root,
        )
