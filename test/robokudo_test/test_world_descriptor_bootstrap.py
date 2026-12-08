"""
Tests that the world descriptor bootstrap annotator puts the objects and regions of a
world descriptor into the world, keeping the frames already in it.
"""

from __future__ import annotations

from py_trees.common import Status

from robokudo.annotators.world_descriptor_bootstrap import (
    WorldDescriptorBootstrapAnnotator,
)
from robokudo.pipeline import Pipeline
from robokudo.world_descriptor import PredefinedObject
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Region

from ._perception_world import camera_interface


def in_pipeline_of(
    world: World, annotator: WorldDescriptorBootstrapAnnotator
) -> WorldDescriptorBootstrapAnnotator:
    """
    ``annotator`` in a pipeline that perceives into ``world``.
    """
    pipeline = Pipeline("WorldDescriptorBootstrapTestPipeline")
    pipeline.world = world
    pipeline.add_child(annotator)
    return annotator


class TestWorldDescriptorBootstrapAnnotator:
    """
    The world descriptor bootstrap annotator.
    """

    def test_augment_world_keeps_existing_frame_references(self):
        runtime_world = World()
        camera_interface().bind_world_T_camera(
            world=runtime_world,
            reference_frame="map",
            camera_frame="camera",
            world_T_camera=HomogeneousTransformationMatrix3Dimensional(),
        )

        camera_body = runtime_world.get_body_by_name(name="camera")
        map_body = runtime_world.get_body_by_name(name="map")
        camera_body_id = camera_body.id
        map_body_id = map_body.id

        transform = HomogeneousTransformationMatrix3Dimensional.from_xyz_quaternion(
            pos_x=0.1,
            pos_y=0.2,
            pos_z=0.3,
            quat_x=0.0,
            quat_y=0.0,
            quat_z=0.0,
            quat_w=1.0,
            child_frame=camera_body,
            reference_frame=map_body,
        )

        annotator = in_pipeline_of(runtime_world, WorldDescriptorBootstrapAnnotator())
        result = annotator.update()

        assert result is Status.SUCCESS
        assert runtime_world.get_body_by_name(name="camera").id == camera_body_id
        assert runtime_world.get_body_by_name(name="map").id == map_body_id
        assert transform.child_frame.id == camera_body_id
        assert transform.reference_frame.id == map_body_id

        predefined_objects = runtime_world.get_semantic_annotations_by_type(
            semantic_annotation_type=PredefinedObject
        )
        predefined_object_names = {
            annotation.body.name.name
            for annotation in predefined_objects
            if annotation.body is not None
        }
        assert {"cereal", "milk"}.issubset(predefined_object_names)

        region_names = {
            str(region.name)
            for region in runtime_world.get_kinematic_structure_entity_by_type(
                entity_type=Region
            )
        }
        assert "kitchen_island" in region_names

    def test_update_is_idempotent_for_same_world_instance(self):
        runtime_world = World()
        annotator = in_pipeline_of(runtime_world, WorldDescriptorBootstrapAnnotator())

        first = annotator.update()
        second = annotator.update()

        assert first is Status.SUCCESS
        assert second is Status.SUCCESS
        assert len(runtime_world.get_bodies_by_name(name="cereal")) == 1
        assert len(runtime_world.get_bodies_by_name(name="milk")) == 1
        assert (
            len(
                runtime_world.get_kinematic_structure_entities_by_name(
                    name="kitchen_island"
                )
            )
            == 1
        )
