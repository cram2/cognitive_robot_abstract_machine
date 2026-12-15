"""
Tests that a pipeline reading from storage reproduces what a writing pipeline stored.
"""

from __future__ import annotations

import json

# %% Imports
import os
import uuid
from pathlib import Path

import numpy as np
import py_trees
import pytest
import robokudo.defs
import robokudo.descriptors.camera_configs.config_filereader_playback
import robokudo.descriptors.camera_configs.config_mongodb_playback
import robokudo.utils.tree_execution
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from rclpy.node import Node
from robokudo.annotators.collection_reader import CollectionReaderAnnotator
from robokudo.annotators.storage import StorageWriter
from robokudo.behaviours.clear_annotator_outputs import ClearAnnotatorOutputs
from robokudo.cas import CASViews
from robokudo.descriptors.factories.cr_descriptor_factory import (
    CollectionReaderDescriptorFactory,
)
from robokudo.io.storage import Storage, StorageDocumentField
from robokudo.pipeline import Pipeline
from robokudo.types.cv import ColorToDepthRatio

pytestmark = pytest.mark.skipif(
    os.getenv("CI") == "true",
    reason="module temporarily disabled until storage functionality is migrated to ormatic",
)


def _build_writer_pipeline(database_name: str, recording_directory: Path) -> Pipeline:
    """
    :return: A pipeline that reads the recording in *recording_directory* once, with a
        static camera pose, and stores every frame in a freshly dropped database
        *database_name*.
    """
    file_reader_descriptor = CollectionReaderDescriptorFactory.create_descriptor(
        camera="file_reader",
        loop=False,
        target_directory=recording_directory,
        color_to_depth_ratio=ColorToDepthRatio(horizontal=0.5, vertical=0.5),
    )
    camera_configuration = file_reader_descriptor.parameters.camera_configuration
    camera_configuration.static_camera_transform_enabled = True
    camera_configuration.static_world_T_camera = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_quaternion(
            pos_x=0.1,
            pos_y=0.2,
            pos_z=0.3,
            quat_x=0.0,
            quat_y=0.0,
            quat_z=0.0,
            quat_w=1.0,
        )
    )

    writer_descriptor = StorageWriter.descriptor_type()
    writer_descriptor.parameters.database_name = database_name
    writer_descriptor.parameters.drop_database_on_storage = True

    pipeline = Pipeline("WriterPipeline")
    pipeline.add_children(
        [
            ClearAnnotatorOutputs(),
            CollectionReaderAnnotator(descriptor=file_reader_descriptor),
            StorageWriter(descriptor=writer_descriptor),
        ]
    )
    return pipeline


def _build_reader_pipeline(database_name: str) -> Pipeline:
    """
    :return: A pipeline that replays the frames stored in the database *database_name* once.
    """
    mongo_descriptor = CollectionReaderDescriptorFactory.create_descriptor(
        camera="mongo", loop=False, database_name=database_name
    )
    pipeline = Pipeline("ReaderPipeline")
    pipeline.add_children(
        [
            ClearAnnotatorOutputs(),
            CollectionReaderAnnotator(descriptor=mongo_descriptor),
        ]
    )
    return pipeline


class TestStorageRoundtripPipeline:
    """
    A pipeline replaying stored sensor data.
    """

    def test_store_and_replay_sensor_data_roundtrip(
        self, *, cup_on_counter_directory: Path
    ) -> None:
        database_name = f"ONLY_UNITTESTS_roundtrip_{uuid.uuid4().hex}"
        storage = Storage(database_name)
        writer_node = Node(
            f"{robokudo.defs.TEST_ROS_NODE_NAME}_writer_{uuid.uuid4().hex}"
        )
        reader_node = Node(
            f"{robokudo.defs.TEST_ROS_NODE_NAME}_reader_{uuid.uuid4().hex}"
        )
        try:
            writer_pipeline = _build_writer_pipeline(
                database_name, cup_on_counter_directory
            )
            writer_status = robokudo.utils.tree_execution.run_tree_once(
                writer_pipeline, writer_node
            )
            assert writer_status is py_trees.common.Status.SUCCESS
            assert storage.database.cas.count_documents({}) == 1
            stored_record = storage.database.cas.find_one({})
            assert stored_record is not None
            assert "world" in stored_record

            world_snapshot_payload = json.loads(stored_record["world"])
            assert "modifications" in world_snapshot_payload
            assert "state" in world_snapshot_payload
            assert {"ids", "states"}.issubset(world_snapshot_payload["state"])

            query_document = Storage.encode_view_document(
                view_name=CASViews.QUERY, view_value={"recorded": True}
            )
            query_id = (
                storage.database[Storage.VIEW_COLLECTION_NAME]
                .insert_one(query_document)
                .inserted_id
            )
            view_ids = dict(stored_record[StorageDocumentField.VIEW_IDS])
            view_ids[CASViews.QUERY] = query_id
            storage.database.cas.update_one(
                {"_id": stored_record["_id"]},
                {"$set": {StorageDocumentField.VIEW_IDS: view_ids}},
            )

            reader_pipeline = _build_reader_pipeline(database_name)
            assert reader_pipeline.world.is_empty()
            reader_status = robokudo.utils.tree_execution.run_tree_once(
                reader_pipeline, reader_node
            )
            assert reader_status is py_trees.common.Status.SUCCESS
            assert not reader_pipeline.cas.contains(view_name=CASViews.QUERY)

            np.testing.assert_array_equal(
                writer_pipeline.cas.get(view_name=CASViews.COLOR_IMAGE),
                reader_pipeline.cas.get(view_name=CASViews.COLOR_IMAGE),
            )
            np.testing.assert_allclose(
                writer_pipeline.cas.get(view_name=CASViews.DEPTH_IMAGE),
                reader_pipeline.cas.get(view_name=CASViews.DEPTH_IMAGE),
                equal_nan=True,
            )

            writer_observation = writer_pipeline.cas.require_camera_observation()
            reader_observation = reader_pipeline.cas.require_camera_observation()
            assert reader_observation.camera is not writer_observation.camera
            assert (
                reader_observation.camera
                is reader_pipeline.world.get_semantic_annotation_by_id(
                    entity_id=reader_observation.camera.id
                )
            )
            assert reader_observation.camera.id == writer_observation.camera.id
            assert (
                reader_observation.camera.root.id == writer_observation.camera.root.id
            )
            assert reader_observation.camera.name == writer_observation.camera.name
            assert (
                reader_observation.camera.camera_model
                == writer_observation.camera.camera_model
            )
            assert (
                reader_observation.camera.camera_range
                == writer_observation.camera.camera_range
            )
            assert tuple(reader_observation.camera.modalities) == tuple(
                writer_observation.camera.modalities
            )
            assert {str(key) for key in reader_pipeline.world.state.keys()}.isdisjoint(
                {str(key) for key in world_snapshot_payload["state"]["ids"]}
            )
            assert (
                writer_observation.effective_camera_model
                == reader_observation.effective_camera_model
            )
            assert (
                writer_observation.timestamp_nanoseconds
                == reader_observation.timestamp_nanoseconds
            )
            reader_pose = reader_observation.world_T_camera_or_raise()
            writer_pose = writer_observation.world_T_camera_or_raise()
            np.testing.assert_array_equal(reader_pose.to_np(), writer_pose.to_np())
            assert reader_pose.reference_frame.id == writer_pose.reference_frame.id
            assert reader_pose.child_frame is reader_observation.camera.root
            assert (
                reader_observation.camera.root.parent_connection.parent
                is reader_pose.reference_frame
            )

            assert writer_pipeline.cas.get(view_name=CASViews.COLOR_TO_DEPTH_RATIO) == (
                reader_pipeline.cas.get(view_name=CASViews.COLOR_TO_DEPTH_RATIO)
            )
        finally:
            writer_node.destroy_node()
            reader_node.destroy_node()
            storage.drop_database()
