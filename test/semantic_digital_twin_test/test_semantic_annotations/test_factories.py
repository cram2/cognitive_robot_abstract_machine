"""
Tests for creating semantic annotations together with their bodies and connections.
"""

import unittest
from dataclasses import dataclass, field

import numpy as np
import pytest

from krrood.random_events.product_algebra import Event
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.exceptions import (
    NoFieldAcceptsEntity,
    SeveralFieldsAcceptEntity,
    UnknownSemanticRelationshipField,
)
from semantic_digital_twin.exceptions import (
    InvalidPlaneDimensions,
    InvalidHingeActiveAxis,
    InvalidConnectionLimits,
    MissingMovableJointError,
    MissingSemanticAnnotationError,
    MismatchingWorld,
)
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.semantic_annotations.part_whole.exceptions import (
    PartNotInWhole,
)
from semantic_digital_twin.semantic_annotations.part_whole.relationship import (
    HasParts,
)
from semantic_digital_twin.semantic_annotations.mixins import (
    HasCaseAsRootBody,
)
from semantic_digital_twin.semantic_annotations.part_whole.relationship_marker import (
    IsPartWholeRelationship,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    DoubleDoor,
    Elevator,
    Floor,
    GroundFloor,
    Cup,
    Cabinet,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Handle,
    Door,
    Drawer,
    Wall,
    Fridge,
    Bottle,
    BottleCap,
    DoorWithType,
    Aperture,
    Table,
    Milk,
    Cereal,
    Microwave,
    Hood,
    Toaster,
    CoffeeMachine,
)
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
)
from krrood_spatial_math.spatial_types import Vector3Dimensional
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    Connection6DoF,
    FixedConnection,
)
from semantic_digital_twin.world_description.connections import ScrewAxisConnection
from semantic_digital_twin.world_description.degree_of_freedom import (
    DegreeOfFreedomLimits,
)
from semantic_digital_twin.world_description.geometry import (
    Box,
    VolumetricBoundingBox,
    Scale,
)
from semantic_digital_twin.world_description.shape_collection import (
    BoundingBoxCollection,
    ShapeCollection,
)
from semantic_digital_twin.world_description.world_entity import Body
from semantic_digital_twin.specifications.connections import (
    ScrewAxisConnectionSpecification,
)
from semantic_digital_twin.specifications.semantic_annotations import (
    SemanticAnnotationWithRootSpecification,
)


class TestFactories(unittest.TestCase):
    """
    Creating each kind of annotation together with its bodies and connections.
    """

    def test_handle_factory(self):
        world = World.create_with_root_body(root_body_name="root")
        with world.modify_world():
            returned_handle = Handle.get_annotation_specification(
                name="handle",
                root_specification=Handle.get_default_root_kinematic_structure_entity_specification(
                    scale=Scale(x=0.1, y=0.03, z=0.2), thickness=0.03
                ),
            ).spawn(world=world)
        semantic_handle_annotations = world.get_semantic_annotations_by_type(
            semantic_annotation_type=Handle
        )
        self.assertEqual(len(semantic_handle_annotations), 1)
        self.assertTrue(
            isinstance(
                semantic_handle_annotations[0].root.parent_connection, FixedConnection
            )
        )

        queried_handle: Handle = semantic_handle_annotations[0]
        self.assertEqual(returned_handle, queried_handle)
        self.assertEqual(
            world.root, queried_handle.root.parent_kinematic_structure_entity
        )

    def test_active_has_body_factory(self):
        world = World.create_with_root_body(root_body_name="root")
        with world.modify_world():
            returned_door = Door.create_with_new_body_in_world(
                name="door",
                world=world,
                parent_connection_specification=ScrewAxisConnectionSpecification(
                    screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                        axis=Vector3Dimensional.Z()
                    ),
                ),
            )
            returned_drawer = Drawer.create_with_new_body_in_world(
                name="drawer",
                world=world,
                parent_connection_specification=ScrewAxisConnectionSpecification(
                    screw_axis=ScrewAxisConnection.create_prismatic_screw_axis(
                        axis=Vector3Dimensional.X()
                    ),
                ),
            )
        [queried_door] = world.get_semantic_annotations_by_type(
            semantic_annotation_type=Door
        )
        self.assertEqual(returned_door, queried_door)
        self.assertEqual(world.root, queried_door.movable_joint.parent)
        assert queried_door.movable_joint.behaves_like_a_revolute_connection
        [queried_drawer] = world.get_semantic_annotations_by_type(
            semantic_annotation_type=Drawer
        )
        self.assertEqual(returned_drawer, queried_drawer)
        self.assertEqual(world.root, queried_drawer.movable_joint.parent)
        assert queried_drawer.movable_joint.behaves_like_a_prismatic_connection

    def test_door_factory(self):
        world = World.create_with_root_body(root_body_name="root")
        with world.modify_world():
            returned_door = Door.create_with_new_body_in_world(
                name="door", scale=Scale(x=0.03, y=1, z=2), world=world
            )
        semantic_door_annotations = world.get_semantic_annotations_by_type(
            semantic_annotation_type=Door
        )
        self.assertEqual(len(semantic_door_annotations), 1)
        self.assertTrue(
            isinstance(
                semantic_door_annotations[0].root.parent_connection, FixedConnection
            )
        )

        queried_door: Door = semantic_door_annotations[0]
        self.assertEqual(returned_door, queried_door)
        self.assertEqual(
            world.root, queried_door.root.parent_kinematic_structure_entity
        )

    def test_door_fixed_to_its_parent_has_no_joint(self):
        world = World.create_with_root_body(root_body_name="root")
        with world.modify_world():
            door = Door.create_with_new_body_in_world(
                name="door", scale=Scale(x=0.03, y=1, z=2), world=world
            )
        assert isinstance(door.root.parent_connection, FixedConnection)
        assert door.movable_joint is None

    def test_door_factory_invalid(self):
        world = World.create_with_root_body(root_body_name="root")
        with world.modify_world():
            with pytest.raises(InvalidPlaneDimensions):
                Door.create_with_new_body_in_world(
                    name="door",
                    scale=Scale(x=1, y=1, z=2),
                    world=world,
                )

            with pytest.raises(InvalidPlaneDimensions):
                Door.create_with_new_body_in_world(
                    name="door",
                    scale=Scale(x=1, y=2, z=1),
                    world=world,
                )

    def test_door_on_hinge_factory(self):
        world = World.create_with_root_body(root_body_name="root")
        with world.modify_world():
            door = Door.create_with_new_body_in_world(
                name="door",
                scale=Scale(x=0.03, y=1, z=2),
                world=world,
                parent_connection_specification=ScrewAxisConnectionSpecification(
                    screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                        axis=Vector3Dimensional.Z()
                    ),
                ),
            )
        assert set(world.kinematic_structure_entities) == {
            world.root,
            door.root,
            door.entry_way.root,
        }
        assert door.movable_joint.behaves_like_a_revolute_connection
        assert door.movable_joint.parent == world.root

    def test_bottle_cap_on_screw_factory(self):
        world = World.create_with_root_body(root_body_name="root")
        screw_pitch = 0.005
        with world.modify_world():
            bottle_cap = BottleCap.create_with_new_body_in_world(
                name="bottle_cap",
                world=world,
                scale=Scale(x=0.03, y=0.03, z=0.02),
                parent_connection_specification=ScrewAxisConnectionSpecification(
                    screw_axis=ScrewAxisConnection.create_helical_screw_axis(
                        axis=Vector3Dimensional.Z(), pitch=screw_pitch
                    ),
                ),
            )
        assert bottle_cap.movable_joint.behaves_like_a_helical_connection
        assert np.allclose(
            bottle_cap.movable_joint.screw_axis.translation_per_unit_position,
            bottle_cap.movable_joint.screw_axis.rotation_per_unit_position
            * (screw_pitch / (2 * np.pi)),
        )
        assert bottle_cap.movable_joint.parent == world.root

    def test_has_handle_factory(self):
        world = World.create_with_root_body(root_body_name="root")
        root = world.root
        with world.modify_world():
            door = Door.create_with_new_body_in_world(
                name="door",
                scale=Scale(x=0.03, y=1, z=2),
                world=world,
            )

            handle = Handle.create_with_new_body_in_world(
                name="handle",
                world=world,
            )
        assert len(world.kinematic_structure_entities) == 4

        assert root == handle.root.parent_kinematic_structure_entity
        with world.modify_world():
            door.add(part=handle)

        assert door.root == handle.root.parent_kinematic_structure_entity
        assert door.handle == handle

    def test_case_factory(self):
        world = World.create_with_root_body(root_body_name="root")
        with world.modify_world():
            fridge = Fridge.create_with_new_body_in_world(
                name="case",
                world=world,
                scale=Scale(x=1, y=1, z=2.0),
            )

        assert isinstance(fridge, HasCaseAsRootBody)

        semantic_container_annotations = world.get_semantic_annotations_by_type(
            semantic_annotation_type=Fridge
        )
        self.assertEqual(len(semantic_container_annotations), 1)

        assert (
            len(
                world.get_semantic_annotations_by_type(
                    semantic_annotation_type=HasCaseAsRootBody
                )
            )
            == 1
        )

    def test_drawer_factory(self):
        world = World.create_with_root_body(root_body_name="root")
        with world.modify_world():
            drawer = Drawer.create_with_new_body_in_world(
                name="drawer",
                world=world,
                scale=Scale(x=0.2, y=0.3, z=0.2),
            )
        assert isinstance(drawer, HasCaseAsRootBody)
        semantic_drawer_annotations = world.get_semantic_annotations_by_type(
            semantic_annotation_type=Drawer
        )
        self.assertEqual(len(semantic_drawer_annotations), 1)

    def test_hole_direction_carries_the_entity_own_root_as_reference_frame(self):
        world = World.create_with_root_body(root_body_name="root")
        with world.modify_world():
            drawer = Drawer.create_with_new_body_in_world(
                name="drawer",
                world=world,
                scale=Scale(x=0.2, y=0.3, z=0.2),
            )

        assert drawer.hole_direction.reference_frame is drawer.root
        np.testing.assert_allclose(drawer.hole_direction.to_np()[:3], [0, 0, 1])

    def test_drawer_on_rails_factory(self):
        world = World.create_with_root_body(root_body_name="root")
        with world.modify_world():
            drawer = Drawer.create_with_new_body_in_world(
                name="drawer",
                scale=Scale(x=0.2, y=0.3, z=0.2),
                world=world,
                parent_connection_specification=ScrewAxisConnectionSpecification(
                    screw_axis=ScrewAxisConnection.create_prismatic_screw_axis(
                        axis=Vector3Dimensional.X()
                    ),
                ),
            )
        assert set(world.kinematic_structure_entities) == {world.root, drawer.root}
        assert drawer.movable_joint.behaves_like_a_prismatic_connection
        assert drawer.movable_joint.parent == world.root

    def test_has_drawer_factory(self):
        world = World.create_with_root_body(root_body_name="root")
        with world.modify_world():
            fridge = Fridge.create_with_new_body_in_world(
                name="case",
                world=world,
                scale=Scale(x=1, y=1, z=2.0),
            )
            drawer = Drawer.create_with_new_body_in_world(name="drawer", world=world)
            fridge.add(part=drawer)

        semantic_drawer_annotations = world.get_semantic_annotations_by_type(
            semantic_annotation_type=Drawer
        )
        self.assertEqual(len(semantic_drawer_annotations), 1)
        assert fridge.drawers[0] == drawer

    def test_has_doors_factory(self):
        world = World.create_with_root_body(root_body_name="root")
        with world.modify_world():
            fridge = Fridge.create_with_new_body_in_world(
                name="case",
                world=world,
                scale=Scale(x=1, y=1, z=2.0),
            )
            door = Door.create_with_new_body_in_world(
                name="left_door",
                world=world,
            )
            fridge.add(part=door)

        semantic_door_annotations = world.get_semantic_annotations_by_type(
            semantic_annotation_type=Door
        )
        self.assertEqual(len(semantic_door_annotations), 1)
        assert fridge.doors[0] == door

    def test_floor_factory(self):
        world = World.create_with_root_body(root_body_name="root")
        with world.modify_world():
            floor = Floor.create_with_new_body_in_world(
                name="floor",
                world=world,
                scale=Scale(x=5, y=5, z=0.01),
            )
        semantic_floor_annotations = world.get_semantic_annotations_by_type(
            semantic_annotation_type=Floor
        )
        self.assertEqual(len(semantic_floor_annotations), 1)
        self.assertTrue(isinstance(floor.root.parent_connection, FixedConnection))
        self.assertEqual(floor, semantic_floor_annotations[0])

    def test_wall_factory(self):
        world = World.create_with_root_body(root_body_name="root")
        with world.modify_world():
            wall = Wall.create_with_new_body_in_world(
                name="wall",
                scale=Scale(x=0.1, y=4, z=2),
                world=world,
            )
        semantic_wall_annotations = world.get_semantic_annotations_by_type(
            semantic_annotation_type=Wall
        )
        self.assertEqual(len(semantic_wall_annotations), 1)
        self.assertTrue(isinstance(wall.root.parent_connection, FixedConnection))
        self.assertEqual(wall, semantic_wall_annotations[0])

    def test_aperture_factory(self):
        world = World.create_with_root_body(root_body_name="root")
        with world.modify_world():
            aperture = Aperture.create_with_new_region_in_world(
                name="wall",
                scale=Scale(x=0.1, y=4, z=2),
                world=world,
            )
        semantic_aperture_annotations = world.get_semantic_annotations_by_type(
            semantic_annotation_type=Aperture
        )
        self.assertEqual(len(semantic_aperture_annotations), 1)
        self.assertTrue(isinstance(aperture.root.parent_connection, FixedConnection))
        self.assertEqual(aperture, semantic_aperture_annotations[0])

    def test_aperture_from_body_factory(self):
        world = World.create_with_root_body(root_body_name="root")
        with world.modify_world():
            door = Door.create_with_new_body_in_world(
                name="door",
                scale=Scale(x=0.03, y=1, z=2),
                world=world,
            )
            aperture = Aperture.create_with_new_region_in_world_from_body(
                name="wall",
                world=world,
                body=door.root,
            )
        semantic_aperture_annotations = world.get_semantic_annotations_by_type(
            semantic_annotation_type=Aperture
        )
        self.assertEqual(len(semantic_aperture_annotations), 2)
        self.assertIn(aperture, semantic_aperture_annotations)
        self.assertIn(door.entry_way, semantic_aperture_annotations)

    def test_has_aperture_factory(self):
        world = World.create_with_root_body(root_body_name="root")
        with world.modify_world():
            wall = Wall.create_with_new_body_in_world(
                name="wall",
                scale=Scale(x=0.1, y=4, z=2),
                world=world,
            )
            door = Door.create_with_new_body_in_world(
                name="door",
                scale=Scale(x=0.03, y=1, z=2),
                world=world,
            )
            aperture = Aperture.create_with_new_region_in_world_from_body(
                name="wall",
                world=world,
                body=door.root,
            )
            wall.add(part=aperture)

        assert wall.apertures[0] == aperture
        assert aperture.root.parent_kinematic_structure_entity == wall.root

    def _setup_door(self):
        world = World.create_with_root_body(root_body_name="root")
        with world.modify_world():
            door = Door.create_with_new_body_in_world(
                name="door", scale=Scale(x=0.03, y=1.0, z=2.0), world=world
            )
        return world, door

    def test_door_movable_joint_needs_a_handle(self):
        world, door = self._setup_door()
        with self.assertRaises(MissingSemanticAnnotationError):
            door.calculate_self_T_movable_joint(axis=Vector3Dimensional.Z())

    def test_door_movable_joint_is_on_the_vertical_edge_opposite_the_handle(self):
        world, door = self._setup_door()
        # Add handle at y=0.4 (right side of door center)
        with world.modify_world():
            handle = Handle.create_with_new_body_in_world(
                name="handle",
                world=world,
                world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    y=0.4
                ),
            )
            door.add(part=handle)

        # Test Z-axis rotation (vertical hinge)
        # handle is at y=0.4, door width is 1.0. Hinge should be at opposite side: y=-0.5
        door_T_hinge = door.calculate_self_T_movable_joint(axis=Vector3Dimensional.Z())
        np.testing.assert_allclose(
            door_T_hinge.to_np(),
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(y=-0.5).to_np(),
        )

        world, door = self._setup_door()
        # Add handle at y=-0.4 (left side of door center)
        with world.modify_world():
            handle = Handle.create_with_new_body_in_world(
                name="handle",
                world=world,
                world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    y=-0.4
                ),
            )
            door.add(part=handle)

        door_T_hinge = door.calculate_self_T_movable_joint(axis=Vector3Dimensional.Z())
        np.testing.assert_allclose(
            door_T_hinge.to_np(),
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(y=0.5).to_np(),
        )

    def test_door_movable_joint_is_on_the_same_edge_for_an_axis_of_either_sign(self):
        world, door = self._setup_door()
        with world.modify_world():
            handle = Handle.create_with_new_body_in_world(
                name="handle",
                world=world,
                world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    y=0.4
                ),
            )
            door.add(part=handle)

        np.testing.assert_allclose(
            door.calculate_self_T_movable_joint(
                axis=Vector3Dimensional.NEGATIVE_Z()
            ).to_np(),
            door.calculate_self_T_movable_joint(axis=Vector3Dimensional.Z()).to_np(),
        )

    def test_door_mounts_on_a_hinge_opposite_its_handle(self):
        world, door = self._setup_door()
        with world.modify_world():
            handle = Handle.create_with_new_body_in_world(
                name="handle",
                world=world,
                world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    y=0.4
                ),
            )
            door.add(part=handle)
        world_T_door = door.root.global_transform
        world_T_hinge = world_T_door @ door.calculate_self_T_movable_joint(
            axis=Vector3Dimensional.Z()
        )
        limits = DegreeOfFreedomLimits.from_position_range_and_speed(
            lower_position=0.0, upper_position=np.pi / 2
        )

        specification = ScrewAxisConnectionSpecification(
            screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                axis=Vector3Dimensional.Z()
            ),
            dof_limits=limits,
        )

        joint = door.mount_on_movable_joint(connection_specification=specification)

        assert joint is door.movable_joint
        assert joint.behaves_like_a_revolute_connection
        assert joint.dof.limits.upper.position == limits.upper.position
        assert specification.connection_T_child is None
        np.testing.assert_allclose(
            door.root.global_transform.to_np(), world_T_door.to_np(), atol=1e-12
        )
        joint.position = np.pi / 2
        world.notify_state_change()
        np.testing.assert_allclose(
            door.root.global_transform.to_np(),
            (
                world_T_hinge
                @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    yaw=np.pi / 2
                )
                @ world_T_hinge.inverse()
                @ world_T_door
            ).to_np(),
            atol=1e-12,
        )

    def test_door_movable_joint_is_on_the_horizontal_edge_opposite_the_handle(self):
        world, door = self._setup_door()
        # Add handle
        with world.modify_world():
            handle = Handle.create_with_new_body_in_world(
                name="handle",
                world=world,
                world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    y=0.4, z=0.0
                ),
            )
            door.add(part=handle)

        # Test Y-axis rotation (horizontal hinge)
        # handle z=0. Hinge should be at z=1.0 (opposite of default sign 1 if z=0)
        door_T_hinge = door.calculate_self_T_movable_joint(axis=Vector3Dimensional.Y())
        np.testing.assert_allclose(
            door_T_hinge.to_np(),
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(z=1.0).to_np(),
        )

        world, door = self._setup_door()
        # Add handle
        with world.modify_world():
            handle = Handle.create_with_new_body_in_world(
                name="handle",
                world=world,
                world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    y=0.5, z=0.0
                ),
            )
            door.add(part=handle)

        # handle at z=0.5. Hinge should be at z=-1.0
        handle.root.parent_connection.parent_T_connection_expression = (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(z=0.5)
        )
        door_T_hinge = door.calculate_self_T_movable_joint(axis=Vector3Dimensional.Y())
        np.testing.assert_allclose(
            door_T_hinge.to_np(),
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(z=-1.0).to_np(),
        )

    def test_door_movable_joint_rejects_an_axis_off_the_door_plane(self):
        world, door = self._setup_door()
        with world.modify_world():
            handle = Handle.create_with_new_body_in_world(
                name="handle",
                world=world,
            )
            door.add(part=handle)
        with self.assertRaises(InvalidHingeActiveAxis):
            door.calculate_self_T_movable_joint(axis=Vector3Dimensional(1, 1, 0))

    def test_calculate_supporting_surface(self):
        world = World.create_with_root_body(root_body_name="root")
        with world.modify_world():
            table = Table.create_with_new_body_in_world(name="table", world=world)
        table_scale = Scale(x=1.0, y=1.0, z=0.1)
        table.root.collision = BoundingBoxCollection.from_event(
            box_type=VolumetricBoundingBox,
            reference_frame=table.root,
            event=table_scale.to_simple_event().as_composite_set(),
        ).to_shape_collection()
        table.root.visual = table.root.collision

        with world.modify_world():
            surface = table.calculate_supporting_surface()

        self.assertIsNotNone(surface)
        self.assertEqual(surface, table.supporting_surface)
        self.assertEqual(len(world.regions), 1)
        self.assertTrue(len(surface.area.combined_mesh.vertices) > 0)

    def test_supporting_surface_position_on_top_of_table(self):
        world = World.create_with_root_body(root_body_name="root")
        with world.modify_world():
            table = Table.create_with_new_body_in_world(
                name="table",
                world=world,
                world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    z=1.5
                ),
            )
        table_scale = Scale(x=1.0, y=1.0, z=0.5)
        table.root.collision = BoundingBoxCollection.from_event(
            box_type=VolumetricBoundingBox,
            reference_frame=table.root,
            event=table_scale.to_simple_event().as_composite_set(),
        ).to_shape_collection()
        table.root.visual = table.root.collision

        with world.modify_world():
            surface = table.calculate_supporting_surface()

        _, max_point = table.min_max_points
        # supporting surface should be at the height of the table's global z + the max z of the table's bounding box (since the table's origin is at its center)
        expected_z = table.root.global_transform.z + max_point.z

        self.assertIsNotNone(surface)
        self.assertEqual(surface, table.supporting_surface)
        self.assertEqual(expected_z, surface.global_transform.z)

    def test_supporting_surface_on_top_of_table_with_origin_at_a_corner(self):
        """
        A table whose origin is a corner on the floor, as a scanned or vendor asset
        often has it, still gets its supporting surface on its top.
        """
        world = World.create_with_root_body(root_body_name="root")
        with world.modify_world():
            table = Table.create_with_new_body_in_world(
                name="table",
                world=world,
                world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=2.0, y=-1.0, yaw=np.pi / 2
                ),
            )
        table.root.collision = ShapeCollection(
            shapes=[
                Box(
                    origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        x=0.5, y=0.3, z=0.25, reference_frame=table.root
                    ),
                    scale=Scale(x=1.0, y=0.6, z=0.5),
                )
            ],
            reference_frame=table.root,
        )
        table.root.visual = table.root.collision

        with world.modify_world():
            surface = table.calculate_supporting_surface()

        self.assertIsNotNone(surface)
        table_top = Point3Dimensional(0.5, 0.3, 0.5, reference_frame=table.root)
        expected = world.transform(
            spatial_object=table_top, target_frame=world.root
        ).to_np()[:3]
        np.testing.assert_allclose(
            surface.global_transform.position.to_np()[:3], expected, atol=1e-9
        )
        surface_box = surface.area.bounding_box_collection_in_frame(
            reference_frame=world.root
        ).bounding_box()
        table_box = table.root.collision.bounding_box_collection_in_frame(
            reference_frame=world.root
        ).bounding_box()
        np.testing.assert_allclose(
            [
                surface_box.min_x,
                surface_box.max_x,
                surface_box.min_y,
                surface_box.max_y,
            ],
            [table_box.min_x, table_box.max_x, table_box.min_y, table_box.max_y],
            atol=1e-9,
        )

    def test_sample_points_from_surface(self):
        world = World.create_with_root_body(root_body_name="root")
        with world.modify_world():
            milk = Milk.create_with_new_body_in_world(
                name="milk",
                world=world,
                scale=Scale(x=0.03, y=0.03, z=0.1),
                world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=0.5
                ),
            )
            cereal = Cereal.create_with_new_body_in_world(
                name="cereal",
                world=world,
                scale=Scale(x=0.1, y=0.03, z=0.2),
                world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=-0.5
                ),
            )
            table = Table.create_with_new_body_in_world(
                name="table", world=world, scale=Scale(x=1.0, y=1.0, z=0.1)
            )
            table.add_object(stored_object=milk)
            table.add_object(stored_object=cereal)

            cereal_to_place = Cereal.create_with_new_body_in_world(
                name="cereal_to_place",
                world=world,
                scale=Scale(x=0.1, y=0.03, z=0.2),
            )

        points = table.sample_points_from_surface(
            amount=10,
        )
        self.assertEqual(len(points), 10)

        min_point, max_point = table.min_max_points
        assert all(p.reference_frame == table.supporting_surface for p in points)
        assert all(p.x >= min_point.x for p in points)
        assert all(p.x <= max_point.x for p in points)
        assert all(p.y >= min_point.y for p in points)
        assert all(p.y <= max_point.y for p in points)
        assert np.allclose([p.z for p in points], 0.0025)

    def test_sample_points_from_surface_with_category_of_interest(self):
        world = World.create_with_root_body(root_body_name="root")
        with world.modify_world():
            milk = Milk.create_with_new_body_in_world(
                name="milk",
                world=world,
                scale=Scale(x=0.03, y=0.03, z=0.1),
                world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=0.5
                ),
            )
            cereal = Cereal.create_with_new_body_in_world(
                name="cereal",
                world=world,
                scale=Scale(x=0.1, y=0.03, z=0.2),
                world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=-0.5
                ),
            )
            cereal2 = Cereal.create_with_new_body_in_world(
                name="cereal",
                world=world,
                scale=Scale(x=0.1, y=0.03, z=0.2),
                world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    y=0.2
                ),
            )
            table = Table.create_with_new_body_in_world(
                name="table", world=world, scale=Scale(x=1.0, y=1.0, z=0.1)
            )
            table.add_object(stored_object=milk)
            table.add_object(stored_object=cereal)
            table.add_object(stored_object=cereal2)

        with world.modify_world():
            table.calculate_supporting_surface()
        objects_of_interest = [cereal, cereal2]
        sampler = table._untruncated_2d_gaussian_sampler(
            objects_of_interest=objects_of_interest, variance=1
        )
        [object_variable, x_variable, y_variable] = sampler.variables
        for object in objects_of_interest:
            conditional = sampler.conditional({object_variable: object}).distribution
            expectation = conditional.expectation([x_variable, y_variable])
            surface_T_object = world.transform(
                spatial_object=object.global_transform,
                target_frame=table.supporting_surface,
            )
            assert expectation[x_variable] == surface_T_object.x
            assert expectation[y_variable] == surface_T_object.y

    def test_remove_objects_from_sampling_event(self):
        world = World.create_with_root_body(root_body_name="root")
        with world.modify_world():
            milk = Milk.create_with_new_body_in_world(
                name="milk",
                world=world,
                scale=Scale(x=0.03, y=0.03, z=0.1),
                world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=0.5
                ),
            )
            cereal = Cereal.create_with_new_body_in_world(
                name="cereal",
                world=world,
                scale=Scale(x=0.1, y=0.03, z=0.2),
                world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=-0.5
                ),
            )
            table = Table.create_with_new_body_in_world(
                name="table", world=world, scale=Scale(x=1.0, y=1.0, z=0.1)
            )
            table.add_object(stored_object=milk)
            table.add_object(stored_object=cereal)

        with world.modify_world():
            table.calculate_supporting_surface()

        surface_event: Event = table._2d_surface_sample_space_excluding_objects(
            object_bloat=0
        )

        surface_P_milk = world.transform(
            spatial_object=milk.root.global_transform,
            target_frame=table.supporting_surface,
        ).position
        surface_P_cereal = world.transform(
            spatial_object=cereal.root.global_transform,
            target_frame=table.supporting_surface,
        ).position

        assert not surface_event.contains(item=surface_P_milk[:2])
        assert not surface_event.contains(item=surface_P_cereal[:2])

    def test_sample_points_from_surface_with_object_and_category_of_interest(self):
        world = World.create_with_root_body(root_body_name="root")
        with world.modify_world():
            milk = Milk.create_with_new_body_in_world(
                name="milk",
                world=world,
                scale=Scale(x=0.03, y=0.03, z=0.1),
                world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=0.5
                ),
            )
            cereal = Cereal.create_with_new_body_in_world(
                name="cereal",
                world=world,
                scale=Scale(x=0.1, y=0.03, z=0.2),
                world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=-0.5
                ),
            )
            cereal2 = Cereal.create_with_new_body_in_world(
                name="cereal",
                world=world,
                scale=Scale(x=0.1, y=0.03, z=0.2),
                world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    y=0.2
                ),
            )
            table = Table.create_with_new_body_in_world(
                name="table", world=world, scale=Scale(x=1.0, y=1.0, z=0.1)
            )
            table.add_object(stored_object=milk)
            table.add_object(stored_object=cereal)
            table.add_object(stored_object=cereal2)

            cereal_to_place = Cereal.create_with_new_body_in_world(
                name="cereal_to_place",
                world=world,
                scale=Scale(x=0.1, y=0.03, z=0.2),
            )

        points = table.sample_points_from_surface(
            body_to_sample_for=cereal_to_place,
            category_of_interest=type(cereal),
            amount=100,
        )
        self.assertEqual(len(points), 100)

        min_point, max_point = table.min_max_points
        assert all(p.reference_frame == table.supporting_surface for p in points)
        assert all(p.x >= min_point.x for p in points)
        assert all(p.x <= max_point.x for p in points)
        assert all(p.y >= min_point.y for p in points)
        assert all(p.y <= max_point.y for p in points)
        assert np.allclose([p.z for p in points], 0.1025)

    def test_floor_polytope(self):
        world = World()
        root = Body(name=PrefixedName(name="root"))
        points = [
            Point3Dimensional(0, 0, 0, reference_frame=root),
            Point3Dimensional(1, 0, 0, reference_frame=root),
            Point3Dimensional(1, 1, 0, reference_frame=root),
            Point3Dimensional(0, 1, 0, reference_frame=root),
        ]
        with world.modify_world():
            world.add_body(body=root)
        with world.modify_world():
            floor = Floor.create_with_new_body_from_polytope_in_world(
                name="floor", world=world, floor_polytope=points
            )
        self.assertEqual(
            len(world.get_semantic_annotations_by_type(semantic_annotation_type=Floor)),
            1,
        )
        self.assertTrue(len(floor.root.collision) > 0)

    def test_wall_doors(self):
        world = World.create_with_root_body(root_body_name="root")
        with world.modify_world():
            wall = Wall.create_with_new_body_in_world(
                name="wall", scale=Scale(x=0.1, y=4, z=2), world=world
            )

            door_scale = Scale(x=0.01, y=1, z=1)
            door = Door.create_with_new_body_in_world(
                name="door", scale=door_scale, world=world
            )

            door2 = Door.create_with_new_body_in_world(
                name="door2",
                scale=door_scale,
                world=world,
                world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=2
                ),
            )

        doors = list(wall.doors)
        self.assertIn(door, doors)
        self.assertNotIn(door2, doors)

    def test_handle_with_thickness(self):
        world = World.create_with_root_body(root_body_name="root")
        with world.modify_world():
            handle = Handle.get_annotation_specification(
                name="handle",
                root_specification=Handle.get_default_root_kinematic_structure_entity_specification(
                    thickness=0.005
                ),
            ).spawn(world=world)
        self.assertTrue(len(handle.root.collision) > 1)

    def test_add_aperture_geometry(self):
        world = World.create_with_root_body(root_body_name="root")
        with world.modify_world():
            wall = Wall.create_with_new_body_in_world(
                name="wall", scale=Scale(x=0.01, y=4, z=2), world=world
            )
            initial_shapes_count = len(wall.root.collision)

            aperture = Aperture.create_with_new_region_in_world(
                name="aperture", scale=Scale(x=0.1, y=1, z=1), world=world
            )
            wall.add(part=aperture)
        self.assertIn(aperture, wall.apertures)
        self.assertTrue(len(wall.root.collision) > initial_shapes_count)

    def test_create_with_connection_limits(self):
        world = World()
        root = Body(name=PrefixedName(name="root"))
        limits = DegreeOfFreedomLimits.from_position_range_and_speed(
            lower_position=-0.5, upper_position=0.5
        )

        with world.modify_world():
            world.add_body(body=root)
        with world.modify_world():
            Door.create_with_new_body_in_world(
                name="door",
                world=world,
                parent_connection_specification=ScrewAxisConnectionSpecification(
                    screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                        axis=Vector3Dimensional.Z()
                    ),
                    dof_limits=limits,
                ),
            )

        dof = world.degrees_of_freedom[0]
        self.assertEqual(dof.limits.lower.position, -0.5)
        self.assertEqual(dof.limits.upper.position, 0.5)

    def test_create_with_invalid_connection_limits(self):
        world = World.create_with_root_body(root_body_name="root")
        limits = DegreeOfFreedomLimits.from_position_range_and_speed(
            lower_position=0.5, upper_position=-0.5
        )

        with self.assertRaises(InvalidConnectionLimits), world.modify_world():
            Door.create_with_new_body_in_world(
                name="door",
                world=world,
                parent_connection_specification=ScrewAxisConnectionSpecification(
                    screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                        axis=Vector3Dimensional.Z()
                    ),
                    dof_limits=limits,
                ),
            )

    def test_perceivable_cup(self):
        world = World.create_with_root_body(root_body_name="root")
        with world.modify_world():
            cup = Cup.create_with_new_body_in_world(name="cup", world=world)
        cup.class_label = "plastic_cup"
        self.assertEqual(cup.class_label, "plastic_cup")

    def test_is_storage_space(self):
        world = World.create_with_root_body(root_body_name="root")
        with world.modify_world():
            cabinet = Cabinet.create_with_new_body_in_world(
                name="cabinet", world=world, scale=Scale(x=0.5, y=0.5, z=1.0)
            )
            cup = Cup.create_with_new_body_in_world(name="cup", world=world)

            cabinet.add_object(stored_object=cup)

        self.assertIn(cup, cabinet.objects)
        self.assertEqual(cup.root.parent_kinematic_structure_entity, cabinet.root)

    def test_has_objects_mismatching_world(self):
        world1 = World.create_with_root_body(root_body_name="root1")
        with world1.modify_world():
            cabinet = Cabinet.create_with_new_body_in_world(
                name="cabinet", world=world1, scale=Scale(x=0.5, y=0.5, z=1.0)
            )
        world2 = World.create_with_root_body(root_body_name="root2")
        with world2.modify_world():
            cup = Cup.create_with_new_body_in_world(name="cup", world=world2)

        with self.assertRaises(MismatchingWorld):
            with world1.modify_world():
                cabinet.add_object(stored_object=cup)

    def test_double_door_view_point(self):
        world = World.create_with_root_body(root_body_name="root")
        with world.modify_world():
            door_left = Door.create_with_new_body_in_world(
                name="door_left",
                world=world,
                world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=1, y=0.5
                ),
            )
            door_right = Door.create_with_new_body_in_world(
                name="door_right",
                world=world,
                world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=1, y=-0.5
                ),
            )
            double_door = DoubleDoor(
                door_0=door_left,
                door_1=door_right,
                name=PrefixedName(name="double_door"),
            )
            world.add_semantic_annotation(semantic_annotation=double_door)

        # View point at origin looking forward (identity)
        view_point_front = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy()
        self.assertEqual(
            double_door.calculate_left_right_door_from_view_point(
                world_T_view_point=view_point_front
            ),
            (door_left, door_right),
        )

        # View point at x=2 looking back (180 deg around Z)
        view_point_back = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=2, yaw=np.pi
        )
        self.assertEqual(
            double_door.calculate_left_right_door_from_view_point(
                world_T_view_point=view_point_back
            ),
            (door_right, door_left),
        )

    #################################################################
    # Characterization of the scale -> geometry generation.
    # These pin the geometry that create_with_new_body_in_world(scale=...)
    # currently produces, so the get_default_root_kinematic_structure_entity_specification /
    # get_default_root_kinematic_structure_entity_specification extraction (and the later factory
    # rewire) provably preserves it.
    #################################################################

    @staticmethod
    def _world_with_root() -> World:
        world = World.create_with_root_body(root_body_name="root")
        return world

    def test_characterize_base_body_geometry(self):
        world = self._world_with_root()
        with world.modify_world():
            milk = Milk.create_with_new_body_in_world(
                name="milk", world=world, scale=Scale(x=0.2, y=0.3, z=0.4)
            )
        collision = milk.root.collision
        # base path assigns one collection to both collision and visual
        self.assertIs(collision, milk.root.visual)
        self.assertEqual(len(collision), 1)
        np.testing.assert_allclose(
            collision.combined_mesh.bounds,
            [[-0.1, -0.15, -0.2], [0.1, 0.15, 0.2]],
        )

    def test_characterize_case_body_geometry(self):
        world = self._world_with_root()
        with world.modify_world():
            drawer = Drawer.create_with_new_body_in_world(
                name="drawer", world=world, scale=Scale(x=0.3, y=0.4, z=0.5)
            )
        collision = drawer.root.collision
        self.assertIs(collision, drawer.root.visual)
        # hollow container -> more than one box
        self.assertGreater(len(collision), 1)
        # outer extents still equal the scale
        np.testing.assert_allclose(
            collision.combined_mesh.bounds,
            [[-0.15, -0.2, -0.25], [0.15, 0.2, 0.25]],
        )

    def test_characterize_handle_geometry(self):
        world = self._world_with_root()
        with world.modify_world():
            handle = Handle.get_annotation_specification(
                name="handle",
                root_specification=Handle.get_default_root_kinematic_structure_entity_specification(
                    scale=Scale(x=0.1, y=0.05, z=0.05), thickness=0.01
                ),
            ).spawn(world=world)
        collision = handle.root.collision
        self.assertIs(collision, handle.root.visual)
        self.assertGreater(len(collision), 1)
        np.testing.assert_allclose(
            collision.combined_mesh.bounds,
            [[-0.1, -0.025, -0.025], [0.0, 0.025, 0.025]],
        )

    def test_characterize_door_geometry(self):
        world = self._world_with_root()
        with world.modify_world():
            door = Door.create_with_new_body_in_world(
                name="door", world=world, scale=Scale(x=0.03, y=1, z=2)
            )
        collision = door.root.collision
        self.assertIs(collision, door.root.visual)
        self.assertEqual(len(collision), 1)
        np.testing.assert_allclose(
            collision.combined_mesh.bounds,
            [[-0.015, -0.5, -1.0], [0.015, 0.5, 1.0]],
        )

    def test_characterize_door_invalid_plane(self):
        world = self._world_with_root()
        with self.assertRaises(InvalidPlaneDimensions):
            with world.modify_world():
                Door.create_with_new_body_in_world(
                    name="door", world=world, scale=Scale(x=2, y=1, z=1)
                )

    def test_characterize_floor_geometry(self):
        world = self._world_with_root()
        with world.modify_world():
            floor = Floor.create_with_new_body_in_world(
                name="floor", world=world, scale=Scale(x=2, y=2, z=0.1)
            )
        collision = floor.root.collision
        self.assertIs(collision, floor.root.visual)
        # floor is a single polytope mesh
        self.assertEqual(len(collision), 1)
        np.testing.assert_allclose(
            collision.combined_mesh.bounds,
            [[-1.0, -1.0, -0.05], [1.0, 1.0, 0.05]],
        )

    def test_characterize_wall_geometry(self):
        world = self._world_with_root()
        with world.modify_world():
            wall = Wall.create_with_new_body_in_world(
                name="wall", world=world, scale=Scale(x=0.1, y=4, z=2)
            )
        collision = wall.root.collision
        self.assertIs(collision, wall.root.visual)
        # wall event runs z from 0..scale.z, not centered
        np.testing.assert_allclose(
            collision.combined_mesh.bounds,
            [[-0.05, -2.0, 0.0], [0.05, 2.0, 2.0]],
        )

    def test_characterize_wall_invalid_plane(self):
        world = self._world_with_root()
        with self.assertRaises(InvalidPlaneDimensions):
            with world.modify_world():
                Wall.create_with_new_body_in_world(
                    name="wall", world=world, scale=Scale(x=2, y=1, z=1)
                )

    def test_characterize_aperture_region_geometry(self):
        world = self._world_with_root()
        with world.modify_world():
            aperture = Aperture.create_with_new_region_in_world(
                name="aperture", world=world, scale=Scale(x=0.1, y=1, z=2)
            )
        # region geometry lives on .area, not .collision
        area = aperture.root.area
        self.assertEqual(len(area), 1)
        np.testing.assert_allclose(
            area.combined_mesh.bounds,
            [[-0.05, -0.5, -1.0], [0.05, 0.5, 1.0]],
        )

    def test_microwave_factory(self):
        world = World.create_with_root_body(root_body_name="root")
        with world.modify_world():
            microwave = Microwave.create_with_new_body_in_world(
                name="microwave", world=world
            )
            door = Door.create_with_new_body_in_world(
                name="microwave_door",
                scale=Scale(x=0.03, y=0.3, z=0.3),
                world=world,
            )
            microwave.add(part=door)

        semantic_microwave_annotations = world.get_semantic_annotations_by_type(
            semantic_annotation_type=Microwave
        )
        self.assertEqual(len(semantic_microwave_annotations), 1)
        self.assertEqual(microwave.doors[0], door)

    def test_hood_toaster_coffee_machine_factories(self):
        world = World.create_with_root_body(root_body_name="root")
        with world.modify_world():
            hood = Hood.create_with_new_body_in_world(name="hood", world=world)
            toaster = Toaster.create_with_new_body_in_world(name="toaster", world=world)
            coffee_machine = CoffeeMachine.create_with_new_body_in_world(
                name="coffee_machine", world=world
            )

        self.assertEqual(
            len(world.get_semantic_annotations_by_type(semantic_annotation_type=Hood)),
            1,
        )
        self.assertEqual(
            len(
                world.get_semantic_annotations_by_type(semantic_annotation_type=Toaster)
            ),
            1,
        )
        self.assertEqual(
            len(
                world.get_semantic_annotations_by_type(
                    semantic_annotation_type=CoffeeMachine
                )
            ),
            1,
        )
        self.assertEqual(world.root, hood.root.parent_kinematic_structure_entity)
        self.assertEqual(world.root, toaster.root.parent_kinematic_structure_entity)
        self.assertEqual(
            world.root, coffee_machine.root.parent_kinematic_structure_entity
        )


@dataclass(eq=False, kw_only=True)
class _AnnotationWithOverlappingPartWholeRelationshipFields(HasRootBody, HasParts):
    """
    Throwaway whole whose two part-whole relationship fields have overlapping element
    types (``DoorWithType`` is a subclass of ``Door``), so a ``DoorWithType`` matches
    both.
    """

    door: Door | None = field(
        default=None,
        metadata=IsPartWholeRelationship().as_dict(),
    )
    typed_door: DoorWithType | None = field(
        default=None,
        metadata=IsPartWholeRelationship().as_dict(),
    )


def _world_with_root() -> World:
    world = World.create_with_root_body(root_body_name="root")
    return world


def test_add_routes_handle_as_child():
    """
    Add(handle) mounts the handle as a child of the door (default strategy).
    """
    world = _world_with_root()
    with world.modify_world():
        door = Door.create_with_new_body_in_world(
            name="door", scale=Scale(x=0.03, y=1, z=2), world=world
        )
        handle = Handle.create_with_new_body_in_world(name="handle", world=world)
        door.add(part=handle)

    assert door.handle == handle
    assert door.root == handle.root.parent_kinematic_structure_entity


def test_add_routes_plural_drawer_and_door():
    """
    Add() appends to the right list when the matching part-whole relationship field is
    plural.
    """
    world = _world_with_root()
    with world.modify_world():
        fridge = Fridge.create_with_new_body_in_world(
            name="fridge", world=world, scale=Scale(x=1, y=1, z=2.0)
        )
        drawer = Drawer.create_with_new_body_in_world(name="drawer", world=world)
        door = Door.create_with_new_body_in_world(
            name="door", scale=Scale(x=0.03, y=1, z=2), world=world
        )
        fridge.add(part=drawer)
        fridge.add(part=door)

    assert drawer in fridge.drawers
    assert door in fridge.doors
    assert drawer not in fridge.doors
    assert door not in fridge.drawers


def test_add_routes_aperture_with_cut():
    """
    Add(aperture) cuts the wall geometry and mounts the aperture
    (Aperture._mount_strategy).
    """
    world = _world_with_root()
    with world.modify_world():
        wall = Wall.create_with_new_body_in_world(
            name="wall", scale=Scale(x=0.1, y=4, z=2), world=world
        )
        door = Door.create_with_new_body_in_world(
            name="door", scale=Scale(x=0.03, y=1, z=2), world=world
        )
        aperture = Aperture.create_with_new_region_in_world_from_body(
            name="aperture", world=world, body=door.root
        )
        wall.add(part=aperture)

    assert wall.apertures[0] == aperture
    assert aperture.root.parent_kinematic_structure_entity == wall.root


def test_add_object_stores_occupants():
    """
    Containment occupants are stored via add_object (occupancy, not parthood).
    """
    world = _world_with_root()
    with world.modify_world():
        table = Table.create_with_new_body_in_world(
            name="table", world=world, scale=Scale(x=1.0, y=1.0, z=0.1)
        )
        milk = Milk.create_with_new_body_in_world(
            name="milk", world=world, scale=Scale(x=0.03, y=0.03, z=0.1)
        )
        cereal = Cereal.create_with_new_body_in_world(
            name="cereal", world=world, scale=Scale(x=0.1, y=0.03, z=0.2)
        )
        table.add_object(stored_object=milk)
        table.add_object(stored_object=cereal)

    assert milk in table.objects
    assert cereal in table.objects
    assert table.root == milk.root.parent_kinematic_structure_entity


def test_add_does_not_route_occupants():
    """
    An occupant matches no part-whole relationship field, so add() rejects it (it must
    use place).
    """
    world = _world_with_root()
    with world.modify_world():
        fridge = Fridge.create_with_new_body_in_world(
            name="fridge", world=world, scale=Scale(x=1, y=1, z=2.0)
        )
        milk = Milk.create_with_new_body_in_world(
            name="milk", world=world, scale=Scale(x=0.03, y=0.03, z=0.1)
        )
        with pytest.raises(NoFieldAcceptsEntity):
            fridge.add(part=milk)
        fridge.add_object(stored_object=milk)

    assert milk in fridge.objects


def test_add_rejects_unsupported_part_type():
    """
    Add() of a part type the annotation has no part-whole relationship field for raises
    NoFieldAcceptsEntity.
    """
    world = _world_with_root()
    with world.modify_world():
        door = Door.create_with_new_body_in_world(
            name="door", scale=Scale(x=0.03, y=1, z=2), world=world
        )
        drawer = Drawer.create_with_new_body_in_world(name="drawer", world=world)
        # A Door has handle/entry way part-whole relationship fields but no drawer field.
        with pytest.raises(NoFieldAcceptsEntity):
            door.add(part=drawer)


def test_add_raises_on_ambiguous_part():
    """
    Add() of a part matching more than one part-whole relationship field raises
    SeveralFieldsAcceptEntity.
    """
    world = _world_with_root()
    with world.modify_world():
        whole = _AnnotationWithOverlappingPartWholeRelationshipFields.create_with_new_body_in_world(
            name="whole", world=world
        )
        typed_door = DoorWithType.create_with_new_body_in_world(
            name="typed_door", scale=Scale(x=0.03, y=1, z=2), world=world
        )
        # A DoorWithType is both a Door (door field) and a DoorWithType (typed_door field).
        with pytest.raises(SeveralFieldsAcceptEntity):
            whole.add(part=typed_door)


def test_add_field_name_resolves_ambiguity_to_base_field():
    """
    Add(part, field_name=...) routes to the named field even when the type matches
    several.
    """
    world = _world_with_root()
    with world.modify_world():
        whole = _AnnotationWithOverlappingPartWholeRelationshipFields.create_with_new_body_in_world(
            name="whole", world=world
        )
        typed_door = DoorWithType.create_with_new_body_in_world(
            name="typed_door", scale=Scale(x=0.03, y=1, z=2), world=world
        )
        whole.add(part=typed_door, field_name="door")
    assert whole.door is typed_door
    assert whole.typed_door is None


def test_add_field_name_resolves_ambiguity_to_specific_field():
    """
    Add(part, field_name=...) can route the same part to the other matching field.
    """
    world = _world_with_root()
    with world.modify_world():
        whole = _AnnotationWithOverlappingPartWholeRelationshipFields.create_with_new_body_in_world(
            name="whole", world=world
        )
        typed_door = DoorWithType.create_with_new_body_in_world(
            name="typed_door", scale=Scale(x=0.03, y=1, z=2), world=world
        )
        whole.add(part=typed_door, field_name="typed_door")
    assert whole.typed_door is typed_door
    assert whole.door is None


def test_add_unknown_field_name_raises():
    """
    Add(part, field_name=...) with a name that is not a part-whole field raises.
    """
    world = _world_with_root()
    with world.modify_world():
        whole = _AnnotationWithOverlappingPartWholeRelationshipFields.create_with_new_body_in_world(
            name="whole", world=world
        )
        typed_door = DoorWithType.create_with_new_body_in_world(
            name="typed_door", scale=Scale(x=0.03, y=1, z=2), world=world
        )
        with pytest.raises(UnknownSemanticRelationshipField):
            whole.add(part=typed_door, field_name="not_a_field")


def test_add_field_name_with_mismatching_type_raises():
    """
    Add(part, field_name=...) still type-checks: a part the named field rejects raises.
    """
    world = _world_with_root()
    with world.modify_world():
        door = Door.create_with_new_body_in_world(
            name="door", scale=Scale(x=0.03, y=1, z=2), world=world
        )
        handle = Handle.create_with_new_body_in_world(name="handle", world=world)
        # 'entry_way' is a real part-whole field of Door, but a Handle is not an EntryWay.
        with pytest.raises(NoFieldAcceptsEntity):
            door.add(part=handle, field_name="entry_way")


def test_containment_only_annotation_has_no_add():
    """
    A pure-containment annotation (Table) exposes add_object but not the part-whole
    add().
    """
    assert not hasattr(Table, "add")
    assert hasattr(Table, "add_object")


# %% removing parts


def test_remove_hangs_bottle_cap_from_world_root_on_free_joint() -> None:
    """
    Removing a cap screwed onto a bottle leaves the bottle open and hangs the cap from
    the world root on a free joint, where it was.
    """
    world = _world_with_root()
    with world.modify_world():
        bottle = Bottle.create_with_new_body_in_world(
            name="bottle",
            world=world,
            world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=1, y=2
            ),
            scale=Scale(x=0.08, y=0.08, z=0.25),
        )
        cap = BottleCap.create_with_new_body_in_world(
            name="bottle_cap",
            world=world,
            world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=1, y=2, z=0.135
            ),
            scale=Scale(x=0.03, y=0.03, z=0.02),
            parent_connection_specification=ScrewAxisConnectionSpecification(
                screw_axis=ScrewAxisConnection.create_helical_screw_axis(
                    axis=Vector3Dimensional.Z(), pitch=0.005
                ),
            ),
        )
        bottle.add(part=cap)
    world_T_cap = cap.root.global_transform.to_np()

    with world.modify_world():
        bottle.remove(part=cap)

    assert bottle.bottle_cap is None
    assert cap.root.parent_kinematic_structure_entity == world.root
    assert isinstance(cap.root.parent_connection, Connection6DoF)
    np.testing.assert_allclose(cap.root.global_transform.to_np(), world_T_cap)


def test_remove_takes_drawer_out_of_list_field() -> None:
    """
    Removing a drawer from a fridge takes it out of the fridge's drawers, while the
    fridge keeps its door.
    """
    world = _world_with_root()
    with world.modify_world():
        fridge = Fridge.create_with_new_body_in_world(
            name="fridge", world=world, scale=Scale(x=1, y=1, z=2.0)
        )
        drawer = Drawer.create_with_new_body_in_world(name="drawer", world=world)
        door = Door.create_with_new_body_in_world(
            name="door", scale=Scale(x=0.03, y=1, z=2), world=world
        )
        fridge.add(part=drawer)
        fridge.add(part=door)

    with world.modify_world():
        fridge.remove(part=drawer)

    assert fridge.drawers == []
    assert fridge.doors == [door]


def test_remove_raises_for_annotation_that_is_not_a_part() -> None:
    """
    Removing an annotation that is not a part of the whole raises PartNotInWhole and
    leaves the annotation on the connection it hangs from.
    """
    world = _world_with_root()
    with world.modify_world():
        bottle = Bottle.create_with_new_body_in_world(
            name="bottle", world=world, scale=Scale(x=0.08, y=0.08, z=0.25)
        )
        cap = BottleCap.create_with_new_body_in_world(name="bottle_cap", world=world)
    parent_connection = cap.root.parent_connection

    with world.modify_world():
        with pytest.raises(PartNotInWhole):
            bottle.remove(part=cap)

    assert cap.root.parent_connection is parent_connection


def test_remove_takes_part_out_of_the_field_that_holds_it() -> None:
    """
    Removing a part that more than one part-whole relationship field accepts takes it
    out of the field it was added to.
    """
    world = _world_with_root()
    with world.modify_world():
        whole = _AnnotationWithOverlappingPartWholeRelationshipFields.create_with_new_body_in_world(
            name="whole", world=world
        )
        typed_door = DoorWithType.create_with_new_body_in_world(
            name="typed_door", scale=Scale(x=0.03, y=1, z=2), world=world
        )
        whole.add(part=typed_door, field_name="door")

    with world.modify_world():
        whole.remove(part=typed_door)

    assert whole.door is None
    assert whole.parts == []


def test_remove_aperture_restores_the_geometry_of_the_wall() -> None:
    """
    Removing an aperture that was cut out of a wall fills the hole back in and hangs the
    aperture from the world root.
    """
    world = _world_with_root()
    with world.modify_world():
        wall = Wall.create_with_new_body_in_world(
            name="wall", scale=Scale(x=0.1, y=4, z=2), world=world
        )
        door = Door.create_with_new_body_in_world(
            name="door", scale=Scale(x=0.03, y=1, z=2), world=world
        )
        aperture = Aperture.create_with_new_region_in_world_from_body(
            name="aperture", world=world, body=door.root
        )
    uncut_wall_event = wall.root.collision.bounding_box_collection_in_frame(
        reference_frame=wall.root
    ).event
    with world.modify_world():
        wall.add(part=aperture)
    cut_wall_event = wall.root.collision.bounding_box_collection_in_frame(
        reference_frame=wall.root
    ).event
    assert not (uncut_wall_event - cut_wall_event).is_empty()

    with world.modify_world():
        wall.remove(part=aperture)

    restored_wall_event = wall.root.collision.bounding_box_collection_in_frame(
        reference_frame=wall.root
    ).event
    assert (restored_wall_event - uncut_wall_event).is_empty()
    assert (uncut_wall_event - restored_wall_event).is_empty()
    assert aperture.root.parent_kinematic_structure_entity == world.root


# %% movable joints
# A part that moves relative to its whole says where its joint sits, so it can be mounted
# on one, and refuses to be moved while nothing moves it.


@pytest.mark.parametrize(
    "annotation_type, scale",
    [
        (Drawer, Scale(x=0.4, y=0.5, z=0.6)),
        (Elevator, Scale(x=2, y=2, z=2)),
        (BottleCap, Scale(x=0.02, y=0.04, z=0.04)),
    ],
)
def test_movable_joint_of_a_part_that_slides_or_screws_sits_at_its_origin(
    annotation_type, scale
):
    world = _world_with_root()
    with world.modify_world():
        part = annotation_type.create_with_new_body_in_world(
            name="part", world=world, scale=scale
        )

    np.testing.assert_allclose(
        part.calculate_self_T_movable_joint(axis=Vector3Dimensional.X()).to_np(),
        HomogeneousTransformationMatrix3Dimensional().to_np(),
    )


def test_drawer_mounts_on_its_movable_joint_where_it_stands():
    world = _world_with_root()
    with world.modify_world():
        drawer = Drawer.create_with_new_body_in_world(
            name="drawer",
            world=world,
            scale=Scale(x=0.4, y=0.5, z=0.6),
            world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=1, yaw=0.3
            ),
        )
    world_T_drawer = drawer.root.global_transform

    joint = drawer.mount_on_movable_joint(
        connection_specification=ScrewAxisConnectionSpecification(
            screw_axis=ScrewAxisConnection.create_prismatic_screw_axis(
                axis=Vector3Dimensional.X()
            ),
        )
    )

    assert joint is drawer.movable_joint
    assert joint.behaves_like_a_prismatic_connection
    np.testing.assert_allclose(
        drawer.root.global_transform.to_np(), world_T_drawer.to_np(), atol=1e-12
    )


def door_with_handle_at(*, y: float, z: float) -> tuple[World, Door]:
    """
    :return: A world with a door away from the origin, turned about z, and its handle at
        ``y`` and ``z`` in the door's frame.
    """
    world = _world_with_root()
    world_T_door = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=2.0, y=-1.0, z=1.0, yaw=0.4
    )
    with world.modify_world():
        door = Door.create_with_new_body_in_world(
            name="door",
            scale=Scale(x=0.03, y=1.0, z=2.0),
            world=world,
            world_root_T_self=world_T_door,
        )
        handle = Handle.create_with_new_body_in_world(
            name="handle",
            world=world,
            world_root_T_self=world_T_door
            @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(y=y, z=z),
        )
        door.add(part=handle)
    return world, door


def test_a_door_on_a_horizontal_hinge_swings_about_the_edge_opposite_its_handle():
    """
    Mounted on a hinge along its y axis, a door stays where it was and swings about its
    top edge, opposite the handle, as the hinge turns.
    """
    world, door = door_with_handle_at(y=0.4, z=0.0)
    world_T_door = door.root.global_transform
    world_T_hinge = world_T_door @ door.calculate_self_T_movable_joint(
        axis=Vector3Dimensional.Y()
    )

    joint = door.mount_on_movable_joint(
        connection_specification=ScrewAxisConnectionSpecification(
            screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                axis=Vector3Dimensional.Y()
            )
        )
    )

    np.testing.assert_allclose(
        door.root.global_transform.to_np(), world_T_door.to_np(), atol=1e-12
    )
    joint.position = 0.5
    world.notify_state_change()
    np.testing.assert_allclose(
        door.root.global_transform.to_np(),
        (
            world_T_hinge
            @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(pitch=0.5)
            @ world_T_hinge.inverse()
            @ world_T_door
        ).to_np(),
        atol=1e-12,
    )


def test_a_mounted_drawer_slides_along_its_axis():
    """
    A drawer mounted on a slide along its x axis moves along that axis by the joint's
    position.
    """
    world = _world_with_root()
    with world.modify_world():
        drawer = Drawer.create_with_new_body_in_world(
            name="drawer",
            world=world,
            scale=Scale(x=0.4, y=0.5, z=0.6),
            world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=1.0, yaw=0.3
            ),
        )
    world_T_drawer = drawer.root.global_transform

    joint = drawer.mount_on_movable_joint(
        connection_specification=ScrewAxisConnectionSpecification(
            screw_axis=ScrewAxisConnection.create_prismatic_screw_axis(
                axis=Vector3Dimensional.X()
            )
        )
    )
    joint.position = 0.2
    world.notify_state_change()

    np.testing.assert_allclose(
        drawer.root.global_transform.to_np(),
        (
            world_T_drawer
            @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=0.2)
        ).to_np(),
        atol=1e-12,
    )


def test_a_mounted_bottle_cap_advances_by_its_pitch_per_turn():
    """
    A bottle cap mounted on a thread of 4 millimeters advances that far along its axis,
    and comes back to its orientation, after one full turn.
    """
    world = _world_with_root()
    with world.modify_world():
        cap = BottleCap.create_with_new_body_in_world(
            name="cap",
            world=world,
            scale=Scale(x=0.03, y=0.03, z=0.02),
            world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=0.5, z=0.8, roll=0.2
            ),
        )
    world_T_cap = cap.root.global_transform

    joint = cap.mount_on_movable_joint(
        connection_specification=ScrewAxisConnectionSpecification(
            screw_axis=ScrewAxisConnection.create_helical_screw_axis(
                axis=Vector3Dimensional.Z(), pitch=0.004
            )
        )
    )
    joint.position = 2 * np.pi
    world.notify_state_change()

    np.testing.assert_allclose(
        cap.root.global_transform.to_np(),
        (
            world_T_cap
            @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(z=0.004)
        ).to_np(),
        atol=1e-12,
    )


def test_mounting_a_door_again_replaces_its_joint_and_keeps_it_in_place():
    """
    Mounting a door that already hangs on a joint replaces that joint, leaving the world
    with as many connections and the door where it was.
    """
    world, door = door_with_handle_at(y=0.4, z=0.0)
    world_T_door = door.root.global_transform
    first = door.mount_on_movable_joint(
        connection_specification=ScrewAxisConnectionSpecification(
            screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                axis=Vector3Dimensional.Z()
            )
        )
    )
    connection_count = len(world.connections)

    second = door.mount_on_movable_joint(
        connection_specification=ScrewAxisConnectionSpecification(
            screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                axis=Vector3Dimensional.Y()
            )
        )
    )

    assert second is not first
    assert door.root.parent_connection is second
    assert door.movable_joint is second
    assert len(world.connections) == connection_count
    np.testing.assert_allclose(
        second.screw_axis.unit_direction.to_np()[:3], [0.0, 1.0, 0.0]
    )
    np.testing.assert_allclose(
        door.root.global_transform.to_np(), world_T_door.to_np(), atol=1e-12
    )


def test_drawer_without_a_movable_joint_has_no_opening_ratio():
    world = _world_with_root()
    with world.modify_world():
        drawer = Drawer.create_with_new_body_in_world(
            name="drawer", world=world, scale=Scale(x=0.4, y=0.5, z=0.6)
        )

    with pytest.raises(MissingMovableJointError):
        drawer.opening_ratio


def test_a_door_on_its_hinge_reports_how_far_it_stands_open():
    """
    A door, like a drawer, stands at ``0`` at the lower limit of its joint and at ``1``
    at the upper one.
    """
    world = _world_with_root()
    with world.modify_world():
        door = Door.create_with_new_body_in_world(
            name="door",
            world=world,
            scale=Scale(x=0.03, y=1, z=2),
            parent_connection_specification=ScrewAxisConnectionSpecification(
                screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                    axis=Vector3Dimensional.Z()
                ),
                dof_limits=DegreeOfFreedomLimits.from_position_range_and_speed(
                    lower_position=0.0, upper_position=1.5, maximum_speed=1.0
                ),
            ),
        )
    limits = door.movable_joint.dof.limits

    door.movable_joint.position = limits.lower.position
    assert door.opening_ratio == 0

    door.movable_joint.position = limits.upper.position
    assert door.opening_ratio == 1


@pytest.mark.parametrize("operate_doors", [Elevator.open, Elevator.close])
def test_elevator_doors_without_a_movable_joint_cannot_be_operated(operate_doors):
    """
    Opening or closing an elevator whose door has no movable joint raises.
    """
    world = _world_with_root()
    with world.modify_world():
        elevator = Elevator.create_with_new_body_in_world(
            name="elevator", world=world, scale=Scale(x=2, y=2, z=2)
        )
        door = Door.create_with_new_body_in_world(
            name="door", world=world, scale=Scale(x=0.05, y=1, z=2)
        )
        elevator.add(part=door)

    with pytest.raises(MissingMovableJointError):
        operate_doors(elevator)


def test_elevator_without_a_movable_joint_cannot_drive():
    world = _world_with_root()
    with world.modify_world():
        elevator = Elevator.create_with_new_body_in_world(
            name="elevator", world=world, scale=Scale(x=2, y=2, z=2)
        )
        ground_floor = GroundFloor.create_with_new_region_in_world(
            name="ground_floor", world=world, scale=Scale(x=4, y=4, z=0.1)
        )

    with pytest.raises(MissingMovableJointError):
        elevator.drive_to_floor(floor=ground_floor)
