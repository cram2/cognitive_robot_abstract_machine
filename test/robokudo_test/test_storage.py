"""
Tests of storing common analysis structure documents in MongoDB and loading them back
through
:class:`Storage`.
"""

from __future__ import annotations

# %% Imports

import os
import uuid
from dataclasses import dataclass

import open3d
import pytest
import pymongo
import numpy as np

import robokudo.common_analysis_structure
from robokudo.common_analysis_structure import (
    CommonAnalysisStructure,
    CommonAnalysisStructureViews,
)
from robokudo.io.storage import Storage
from robokudo.io.sensor_world import RecordedCameraWorld
from robokudo.types.camera import CameraObservation
from robokudo.types.cv import ImageROI
from robokudo.types.scene import ObjectHypothesis
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix, Point2
from semantic_digital_twin.datastructures.camera_model import PinholeCameraModel
from semantic_digital_twin.datastructures.camera_resolution import CameraResolution
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.robot_parts import Camera
from semantic_digital_twin.world import World

from ._perception_world import camera_interface

# %% Camera behavior


@dataclass(kw_only=True)
class CustomDataclassView:
    """
    A dataclass stored as an extra common analysis structure view.
    """

    label: str
    confidence: float


pytestmark = pytest.mark.skipif(
    os.getenv("CI") == "true",
    reason="module temporarily disabled until storage functionality is migrated to ormatic",
)


@pytest.fixture(scope="module")
def storage_instance():
    db_name = "ONLY_UNITTESTS_test_db"
    storage = Storage(db_name)
    yield storage
    # Cleanup after tests
    storage.drop_database()


@pytest.fixture()
def common_analysis_structure_data():
    """
    :return: A common analysis structure holding a random color image and a random depth
        image.
    """
    common_analysis_structure = CommonAnalysisStructure()
    common_analysis_structure.set(
        view_name=CommonAnalysisStructureViews.COLOR_IMAGE,
        value=np.random.rand(100, 100, 3),
    )
    common_analysis_structure.set(
        view_name=CommonAnalysisStructureViews.DEPTH_IMAGE,
        value=np.random.rand(100, 100),
    )

    return common_analysis_structure


def store_common_analysis_structure_in_storage(
    storage_instance, common_analysis_structure_data
):
    """
    Store *common_analysis_structure_data* the way the storage writer does: first each
    view, then the common analysis structure document that points to them.

    :return: The result of storing the common analysis structure document.
    """
    flat_common_analysis_structure = (
        storage_instance.generate_dict_from_real_common_analysis_structure(
            common_analysis_structure=common_analysis_structure_data
        )
    )
    flat_common_analysis_structure["view_ids"] = {}

    # step 1: persist each view
    storage_instance.store_views_in_mongo(
        common_analysis_structure_dict=flat_common_analysis_structure
    )

    # step 2: persist common analysis structure and pointers to each view
    del flat_common_analysis_structure["views"]
    return storage_instance.store_common_analysis_structure_dict(
        common_analysis_structure_dict=flat_common_analysis_structure
    )


def create_point_cloud():
    """
    Create an Open3D point cloud with some sample data.
    """
    # Create a numpy array of points
    points = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )

    # Create the point cloud
    point_cloud = open3d.geometry.PointCloud()
    point_cloud.points = open3d.utility.Vector3dVector(points)

    return point_cloud


def create_camera_model() -> PinholeCameraModel:
    """
    Create a semantic pinhole camera model for testing.
    """
    return PinholeCameraModel(
        image_resolution=CameraResolution(width=640, height=480),
        focal_length_x=525.0,
        focal_length_y=526.0,
        principal_point=Point2(x=319.5, y=239.5),
    )


class TestStorage:
    """
    A common analysis structure stored through :class:`Storage` is loaded back
    unchanged.
    """

    def test_drop_database(self, *, storage_instance):
        db_name = storage_instance.db_name
        storage_instance.drop_database()

        # Verify the database no longer exists

        # Fetch environment variables which might have been used to configure
        # another MongoDB Host and Port
        # This was originally introduced to support unit tests.
        mongo_host = os.getenv("RK_MONGO_HOST", "localhost")
        mongo_port = int(os.getenv("RK_MONGO_PORT", 27017))
        client = pymongo.MongoClient(host=mongo_host, port=mongo_port)
        assert db_name not in client.list_database_names()

    def test_store_and_retrieve_common_analysis_structure(
        self, *, storage_instance, common_analysis_structure_data
    ):
        result = store_common_analysis_structure_in_storage(
            storage_instance, common_analysis_structure_data
        )
        # Generate a dict from the common analysis structure and store it
        flat_common_analysis_structure = (
            storage_instance.generate_dict_from_real_common_analysis_structure(
                common_analysis_structure=common_analysis_structure_data
            )
        )
        flat_common_analysis_structure["view_ids"] = {}

        # step 1: persist each view
        storage_instance.store_views_in_mongo(
            common_analysis_structure_dict=flat_common_analysis_structure
        )

        # step 2: persist common analysis structure and pointers to each view
        del flat_common_analysis_structure["views"]
        result = storage_instance.store_common_analysis_structure_dict(
            common_analysis_structure_dict=flat_common_analysis_structure
        )

        assert result.acknowledged

        # Retrieve the stored common analysis structure
        retrieved_common_analysis_structure = (
            storage_instance.db.common_analysis_structure.find_one(
                {"_id": result.inserted_id}
            )
        )
        assert retrieved_common_analysis_structure is not None
        assert (
            retrieved_common_analysis_structure["timestamp"]
            == common_analysis_structure_data.timestamp
        )
        assert (
            retrieved_common_analysis_structure["timestamp_readable"]
            == common_analysis_structure_data.timestamp_readable
        )

    def test_store_and_retrieve_common_analysis_structure_with_single_oh(
        self,
        *,
        storage_instance: Storage,
        common_analysis_structure_data: CommonAnalysisStructure,
    ) -> None:
        """
        A common analysis structure with one object hypothesis is loaded back with its
        images and its hypothesis.
        """
        # Generate a dict from the common analysis structure and store it
        oh = ObjectHypothesis()
        oh.source = "test_storage"
        oh.id = 1
        oh.roi = ImageROI()
        oh.roi.roi.pos.x = 1
        oh.roi.roi.pos.y = 2
        oh.roi.roi.width = 20
        oh.roi.roi.height = 40
        oh.points = create_point_cloud()

        common_analysis_structure_data.annotations.append(oh)

        result = store_common_analysis_structure_in_storage(
            storage_instance, common_analysis_structure_data
        )

        flat_common_analysis_structure = (
            storage_instance.generate_dict_from_real_common_analysis_structure(
                common_analysis_structure=common_analysis_structure_data
            )
        )
        flat_common_analysis_structure["view_ids"] = {}

        # step 1: persist each view
        storage_instance.store_views_in_mongo(
            common_analysis_structure_dict=flat_common_analysis_structure
        )

        # step 2: persist common analysis structure and pointers to each view
        del flat_common_analysis_structure["views"]
        result = storage_instance.store_common_analysis_structure_dict(
            common_analysis_structure_dict=flat_common_analysis_structure
        )

        assert result.acknowledged

        # Retrieve the stored common analysis structure
        retrieved_common_analysis_structure_record = (
            storage_instance.db.common_analysis_structure.find_one(
                {"_id": result.inserted_id}
            )
        )
        assert retrieved_common_analysis_structure_record is not None
        assert (
            retrieved_common_analysis_structure_record["timestamp"]
            == common_analysis_structure_data.timestamp
        )
        assert (
            retrieved_common_analysis_structure_record["timestamp_readable"]
            == common_analysis_structure_data.timestamp_readable
        )

        retrieved_common_analysis_structure = (
            robokudo.common_analysis_structure.CommonAnalysisStructure()
        )
        retrieved_common_analysis_structure_record["views"] = {}
        storage_instance.load_views_from_mongo_in_common_analysis_structure(
            common_analysis_structure_document=retrieved_common_analysis_structure_record,
            world=World(),
        )

        # Bring flat common analysis structure representation into the proper common
        # analysis structure class
        for view_name, view_content in retrieved_common_analysis_structure_record[
            "views"
        ].items():
            retrieved_common_analysis_structure.set(
                view_name=view_name, value=view_content
            )

        storage_instance.load_annotations_from_mongo_in_common_analysis_structure(
            common_analysis_structure_document=retrieved_common_analysis_structure_record,
            common_analysis_structure=retrieved_common_analysis_structure,
            world=World(),
        )

        # Compare the most important views: COLOR and DEPTH Image
        assert np.array_equal(
            common_analysis_structure_data.get(
                view_name=CommonAnalysisStructureViews.COLOR_IMAGE
            ),
            retrieved_common_analysis_structure.get(
                view_name=CommonAnalysisStructureViews.COLOR_IMAGE
            ),
        )
        assert np.array_equal(
            common_analysis_structure_data.get(
                view_name=CommonAnalysisStructureViews.DEPTH_IMAGE
            ),
            retrieved_common_analysis_structure.get(
                view_name=CommonAnalysisStructureViews.DEPTH_IMAGE
            ),
        )

        assert len(retrieved_common_analysis_structure.annotations) == 1
        retrieved_oh = retrieved_common_analysis_structure.annotations[0]

        assert oh.source == retrieved_oh.source
        assert oh.id == retrieved_oh.id
        assert oh.roi.roi.pos.x == retrieved_oh.roi.roi.pos.x
        assert oh.roi.roi.pos.y == retrieved_oh.roi.roi.pos.y
        assert oh.roi.roi.width == retrieved_oh.roi.roi.width
        assert oh.roi.roi.height == retrieved_oh.roi.roi.height

        # Compare PointCloud
        test_pcd = create_point_cloud()

        np.testing.assert_array_equal(
            np.asarray(test_pcd.points), np.asarray(retrieved_oh.points.points)
        )

    def test_annotations_are_serialized_with_krrood(
        self, *, storage_instance, common_analysis_structure_data
    ):
        oh = ObjectHypothesis()
        oh.source = "test_storage"
        oh.id = 1
        common_analysis_structure_data.annotations.append(oh)

        result = store_common_analysis_structure_in_storage(
            storage_instance, common_analysis_structure_data
        )
        assert result.acknowledged

        retrieved_common_analysis_structure_record = (
            storage_instance.db.common_analysis_structure.find_one(
                {"_id": result.inserted_id}
            )
        )
        assert retrieved_common_analysis_structure_record is not None
        assert (
            retrieved_common_analysis_structure_record["annotations_format"]
            == "krrood_v1"
        )
        assert isinstance(
            retrieved_common_analysis_structure_record["annotations"], list
        )
        assert (
            "__json_type__"
            in retrieved_common_analysis_structure_record["annotations"][0]
        )

    def test_store_and_retrieve_dynamic_extra_views(
        self,
        *,
        storage_instance: Storage,
        common_analysis_structure_data: CommonAnalysisStructure,
    ) -> None:
        """
        Views of types the common analysis structure does not declare are loaded back
        with their values.
        """
        common_analysis_structure_data.set(
            view_name="custom_json", value={"labels": ["cup", "plate"], "valid": True}
        )
        common_analysis_structure_data.set(view_name="custom_tuple", value=(1.2, 3.4))
        common_analysis_structure_data.set(
            view_name="custom_numpy", value=np.array([[1, 2], [3, 4]], dtype=np.int16)
        )
        common_analysis_structure_data.set(
            view_name="custom_cloud", value=create_point_cloud()
        )
        common_analysis_structure_data.pointcloud_camera_model = create_camera_model()

        result = store_common_analysis_structure_in_storage(
            storage_instance, common_analysis_structure_data
        )
        assert result.acknowledged

        retrieved_common_analysis_structure_record = (
            storage_instance.db.common_analysis_structure.find_one(
                {"_id": result.inserted_id}
            )
        )
        assert retrieved_common_analysis_structure_record is not None
        assert "extra_views" not in retrieved_common_analysis_structure_record
        assert "view_ids" in retrieved_common_analysis_structure_record
        assert len(retrieved_common_analysis_structure_record["view_ids"]) >= 6

        retrieved_common_analysis_structure_record["views"] = {}
        storage_instance.load_views_from_mongo_in_common_analysis_structure(
            common_analysis_structure_document=retrieved_common_analysis_structure_record,
            world=World(),
        )

        assert retrieved_common_analysis_structure_record["views"]["custom_json"] == {
            "labels": ["cup", "plate"],
            "valid": True,
        }
        assert retrieved_common_analysis_structure_record["views"]["custom_tuple"] == (
            1.2,
            3.4,
        )
        np.testing.assert_array_equal(
            retrieved_common_analysis_structure_record["views"]["custom_numpy"],
            np.array([[1, 2], [3, 4]], dtype=np.int16),
        )
        np.testing.assert_array_equal(
            np.asarray(
                retrieved_common_analysis_structure_record["views"][
                    "custom_cloud"
                ].points
            ),
            np.asarray(create_point_cloud().points),
        )
        restored_model = retrieved_common_analysis_structure_record["views"][
            CommonAnalysisStructureViews.POINTCLOUD_CAMERA_MODEL
        ]
        assert restored_model == create_camera_model()

    def test_extra_views_krrood_fallback_for_dataclass(
        self,
        *,
        storage_instance: Storage,
        common_analysis_structure_data: CommonAnalysisStructure,
    ) -> None:
        """
        A view holding a dataclass without a codec of its own is loaded back as that
        dataclass.
        """
        common_analysis_structure_data.set(
            view_name="custom_dataclass",
            value=CustomDataclassView(label="cup", confidence=0.9),
        )

        result = store_common_analysis_structure_in_storage(
            storage_instance, common_analysis_structure_data
        )
        assert result.acknowledged

        retrieved_common_analysis_structure_record = (
            storage_instance.db.common_analysis_structure.find_one(
                {"_id": result.inserted_id}
            )
        )
        assert retrieved_common_analysis_structure_record is not None

        retrieved_common_analysis_structure_record["views"] = {}
        storage_instance.load_views_from_mongo_in_common_analysis_structure(
            common_analysis_structure_document=retrieved_common_analysis_structure_record,
            world=World(),
        )

        restored = retrieved_common_analysis_structure_record["views"][
            "custom_dataclass"
        ]
        assert isinstance(restored, CustomDataclassView)
        assert restored.label == "cup"
        assert restored.confidence == 0.9

    def test_unknown_dynamic_view_type_raises(self):
        class UnsupportedView:
            pass

        common_analysis_structure = CommonAnalysisStructure()
        common_analysis_structure.set(
            view_name=CommonAnalysisStructureViews.COLOR_IMAGE,
            value=np.random.rand(10, 10, 3),
        )
        common_analysis_structure.set(
            view_name=CommonAnalysisStructureViews.DEPTH_IMAGE,
            value=np.random.rand(10, 10),
        )
        common_analysis_structure.set(
            view_name="custom_unsupported", value=UnsupportedView()
        )

        with pytest.raises(TypeError):
            Storage.generate_dict_from_real_common_analysis_structure(
                common_analysis_structure=common_analysis_structure
            )

    def test_camera_observation_roundtrip_preserves_current_frame_state(
        self,
        *,
        storage_instance: Storage,
        common_analysis_structure_data: CommonAnalysisStructure,
    ) -> None:
        """
        A camera observation is loaded into a world holding its recorded camera, with
        the camera, camera model, timestamp and camera pose it was stored with.
        """
        world_frame = f"map_{uuid.uuid4().hex[:8]}"
        camera_frame = f"camera_{uuid.uuid4().hex[:8]}"

        sem_world = World()
        camera_interface().bind_world_T_camera(
            world=sem_world,
            reference_frame=world_frame,
            camera_frame=camera_frame,
            world_T_camera=HomogeneousTransformationMatrix(),
        )
        camera_body = sem_world.get_body_by_name(camera_frame)
        world_body = sem_world.get_body_by_name(world_frame)
        camera_model = create_camera_model()
        camera = Camera(
            name=PrefixedName(name=camera_frame),
            root=camera_body,
            camera_model=camera_model,
        )
        with sem_world.modify_world():
            sem_world.add_semantic_annotation(camera)

        transform = HomogeneousTransformationMatrix.from_xyz_quaternion(
            pos_x=0.1,
            pos_y=0.2,
            pos_z=0.3,
            quat_x=0.0,
            quat_y=0.0,
            quat_z=0.0,
            quat_w=1.0,
            child_frame=camera_body,
            reference_frame=world_body,
        )
        observation = CameraObservation(
            camera=camera,
            effective_camera_model=camera_model,
            world_T_camera=transform,
            timestamp_nanoseconds=123_456_789,
        )
        common_analysis_structure_data.camera_observation = observation

        result = store_common_analysis_structure_in_storage(
            storage_instance, common_analysis_structure_data
        )
        assert result.acknowledged

        retrieved_common_analysis_structure_record = (
            storage_instance.db.common_analysis_structure.find_one(
                {"_id": result.inserted_id}
            )
        )
        assert retrieved_common_analysis_structure_record is not None
        retrieved_common_analysis_structure_record["views"] = {}
        replay_world = World()
        RecordedCameraWorld(observation=observation).install(
            reasoning_world=replay_world
        )
        storage_instance.load_views_from_mongo_in_common_analysis_structure(
            common_analysis_structure_document=retrieved_common_analysis_structure_record,
            world=replay_world,
        )
        restored_observation = retrieved_common_analysis_structure_record["views"][
            CommonAnalysisStructureViews.CAMERA_OBSERVATION
        ]
        assert restored_observation.camera is not camera
        assert restored_observation.camera.id == camera.id
        assert restored_observation.camera.name == camera.name
        assert restored_observation.camera.camera_model == camera.camera_model
        assert restored_observation.effective_camera_model == camera_model
        assert (
            restored_observation.timestamp_nanoseconds
            == observation.timestamp_nanoseconds
        )
        restored_transform = restored_observation.world_T_camera_or_raise()
        np.testing.assert_allclose(
            restored_transform.to_np(), observation.world_T_camera_or_raise().to_np()
        )
        assert restored_transform.reference_frame is not world_body
        assert restored_transform.reference_frame.id == world_body.id
        assert restored_transform.reference_frame.name == world_body.name
        assert restored_transform.child_frame is restored_observation.camera.root
