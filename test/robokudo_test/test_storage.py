"""
Tests of storing CAS documents in MongoDB and loading them back through
:class:`Storage`.
"""

from __future__ import annotations

# %% Imports
import os
import uuid
from dataclasses import dataclass

import numpy as np
import open3d
import pymongo
import pytest
import robokudo.cas
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from krrood_spatial_math.spatial_types_2_dimensional import Point2Dimensional
from robokudo.cas import CAS, CASViews
from robokudo.io.sensor_world import RecordedCameraWorld
from robokudo.io.storage import Storage
from robokudo.types.camera import CameraObservation
from robokudo.types.cv import ImageROI
from robokudo.types.scene import ObjectHypothesis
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
    A dataclass stored as an extra CAS view.
    """

    label: str
    confidence: float


pytestmark = pytest.mark.skipif(
    os.getenv("CI") == "true",
    reason="module temporarily disabled until storage functionality is migrated to ormatic",
)


@pytest.fixture(scope="module")
def storage_instance():
    database_name = "ONLY_UNITTESTS_test_db"
    storage = Storage(database_name)
    yield storage
    # Cleanup after tests
    storage.drop_database()


@pytest.fixture()
def cas_data():
    """
    :return: A CAS holding a random color image and a random depth image.
    """
    cas = CAS()
    cas.set(view_name=CASViews.COLOR_IMAGE, value=np.random.rand(100, 100, 3))
    cas.set(view_name=CASViews.DEPTH_IMAGE, value=np.random.rand(100, 100))

    return cas


def store_cas_in_storage(storage_instance, cas_data):
    """
    Store *cas_data* the way the storage writer does: first each view, then the CAS
    document that points to them.

    :return: The result of storing the CAS document.
    """
    flat_cas = storage_instance.generate_dict_from_real_cas(cas=cas_data)
    flat_cas["view_ids"] = {}

    # step 1: persist each view
    storage_instance.store_views_in_mongo(cas_dict=flat_cas)

    # step 2: persist cas and pointers to each view
    del flat_cas["views"]
    return storage_instance.store_cas_dict(cas_dict=flat_cas)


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
        principal_point=Point2Dimensional(x=319.5, y=239.5),
    )


class TestStorage:
    """
    A CAS stored through :class:`Storage` is loaded back unchanged.
    """

    def test_drop_database(self, *, storage_instance):
        database_name = storage_instance.database_name
        storage_instance.drop_database()

        # Verify the database no longer exists

        # Fetch environment variables which might have been used to configure
        # another MongoDB Host and Port
        # This was originally introduced to support unit tests.
        mongo_host = os.getenv("RK_MONGO_HOST", "localhost")
        mongo_port = int(os.getenv("RK_MONGO_PORT", 27017))
        client = pymongo.MongoClient(host=mongo_host, port=mongo_port)
        assert database_name not in client.list_database_names()

    def test_store_and_retrieve_cas(self, *, storage_instance, cas_data):
        result = store_cas_in_storage(storage_instance, cas_data)
        # Generate a dict from the CAS and store it
        flat_cas = storage_instance.generate_dict_from_real_cas(cas=cas_data)
        flat_cas["view_ids"] = {}

        # step 1: persist each view
        storage_instance.store_views_in_mongo(cas_dict=flat_cas)

        # step 2: persist cas and pointers to each view
        del flat_cas["views"]
        result = storage_instance.store_cas_dict(cas_dict=flat_cas)

        assert result.acknowledged

        # Retrieve the stored CAS
        retrieved_cas = storage_instance.database.cas.find_one(
            {"_id": result.inserted_id}
        )
        assert retrieved_cas is not None
        assert retrieved_cas["timestamp"] == cas_data.timestamp
        assert retrieved_cas["timestamp_readable"] == cas_data.timestamp_readable

    def test_store_and_retrieve_cas_with_single_oh(
        self, *, storage_instance: Storage, cas_data: CAS
    ) -> None:
        """
        A CAS with one object hypothesis is loaded back with its images and its
        hypothesis.
        """
        # Generate a dict from the CAS and store it
        oh = ObjectHypothesis()
        oh.source = "test_storage"
        oh.id = 1
        oh.roi = ImageROI()
        oh.roi.roi.pos.x = 1
        oh.roi.roi.pos.y = 2
        oh.roi.roi.width = 20
        oh.roi.roi.height = 40
        oh.points = create_point_cloud()

        cas_data.annotations.append(oh)

        result = store_cas_in_storage(storage_instance, cas_data)

        flat_cas = storage_instance.generate_dict_from_real_cas(cas=cas_data)
        flat_cas["view_ids"] = {}

        # step 1: persist each view
        storage_instance.store_views_in_mongo(cas_dict=flat_cas)

        # step 2: persist cas and pointers to each view
        del flat_cas["views"]
        result = storage_instance.store_cas_dict(cas_dict=flat_cas)

        assert result.acknowledged

        # Retrieve the stored CAS
        retrieved_cas_record = storage_instance.database.cas.find_one(
            {"_id": result.inserted_id}
        )
        assert retrieved_cas_record is not None
        assert retrieved_cas_record["timestamp"] == cas_data.timestamp
        assert retrieved_cas_record["timestamp_readable"] == cas_data.timestamp_readable

        retrieved_cas = robokudo.cas.CAS()
        retrieved_cas_record["views"] = {}
        storage_instance.load_views_from_mongo_in_cas(
            cas_document=retrieved_cas_record, world=World()
        )

        # Bring flat CAS representation into the proper CAS class
        for view_name, view_content in retrieved_cas_record["views"].items():
            retrieved_cas.set(view_name=view_name, value=view_content)

        storage_instance.load_annotations_from_mongo_in_cas(
            cas_document=retrieved_cas_record, cas=retrieved_cas, world=World()
        )

        # Compare the most important views: COLOR and DEPTH Image
        assert np.array_equal(
            cas_data.get(view_name=CASViews.COLOR_IMAGE),
            retrieved_cas.get(view_name=CASViews.COLOR_IMAGE),
        )
        assert np.array_equal(
            cas_data.get(view_name=CASViews.DEPTH_IMAGE),
            retrieved_cas.get(view_name=CASViews.DEPTH_IMAGE),
        )

        assert len(retrieved_cas.annotations) == 1
        retrieved_oh = retrieved_cas.annotations[0]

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
        self, *, storage_instance, cas_data
    ):
        oh = ObjectHypothesis()
        oh.source = "test_storage"
        oh.id = 1
        cas_data.annotations.append(oh)

        result = store_cas_in_storage(storage_instance, cas_data)
        assert result.acknowledged

        retrieved_cas_record = storage_instance.database.cas.find_one(
            {"_id": result.inserted_id}
        )
        assert retrieved_cas_record is not None
        assert retrieved_cas_record["annotations_format"] == "krrood_v1"
        assert isinstance(retrieved_cas_record["annotations"], list)
        assert "__json_type__" in retrieved_cas_record["annotations"][0]

    def test_store_and_retrieve_dynamic_extra_views(
        self, *, storage_instance: Storage, cas_data: CAS
    ) -> None:
        """
        Views of types the CAS does not declare are loaded back with their values.
        """
        cas_data.set(
            view_name="custom_json", value={"labels": ["cup", "plate"], "valid": True}
        )
        cas_data.set(view_name="custom_tuple", value=(1.2, 3.4))
        cas_data.set(
            view_name="custom_numpy", value=np.array([[1, 2], [3, 4]], dtype=np.int16)
        )
        cas_data.set(view_name="custom_cloud", value=create_point_cloud())
        cas_data.pointcloud_camera_model = create_camera_model()

        result = store_cas_in_storage(storage_instance, cas_data)
        assert result.acknowledged

        retrieved_cas_record = storage_instance.database.cas.find_one(
            {"_id": result.inserted_id}
        )
        assert retrieved_cas_record is not None
        assert "extra_views" not in retrieved_cas_record
        assert "view_ids" in retrieved_cas_record
        assert len(retrieved_cas_record["view_ids"]) >= 6

        retrieved_cas_record["views"] = {}
        storage_instance.load_views_from_mongo_in_cas(
            cas_document=retrieved_cas_record, world=World()
        )

        assert retrieved_cas_record["views"]["custom_json"] == {
            "labels": ["cup", "plate"],
            "valid": True,
        }
        assert retrieved_cas_record["views"]["custom_tuple"] == (1.2, 3.4)
        np.testing.assert_array_equal(
            retrieved_cas_record["views"]["custom_numpy"],
            np.array([[1, 2], [3, 4]], dtype=np.int16),
        )
        np.testing.assert_array_equal(
            np.asarray(retrieved_cas_record["views"]["custom_cloud"].points),
            np.asarray(create_point_cloud().points),
        )
        restored_model = retrieved_cas_record["views"][CASViews.POINTCLOUD_CAMERA_MODEL]
        assert restored_model == create_camera_model()

    def test_extra_views_krrood_fallback_for_dataclass(
        self, *, storage_instance: Storage, cas_data: CAS
    ) -> None:
        """
        A view holding a dataclass without a codec of its own is loaded back as that
        dataclass.
        """
        cas_data.set(
            view_name="custom_dataclass",
            value=CustomDataclassView(label="cup", confidence=0.9),
        )

        result = store_cas_in_storage(storage_instance, cas_data)
        assert result.acknowledged

        retrieved_cas_record = storage_instance.database.cas.find_one(
            {"_id": result.inserted_id}
        )
        assert retrieved_cas_record is not None

        retrieved_cas_record["views"] = {}
        storage_instance.load_views_from_mongo_in_cas(
            cas_document=retrieved_cas_record, world=World()
        )

        restored = retrieved_cas_record["views"]["custom_dataclass"]
        assert isinstance(restored, CustomDataclassView)
        assert restored.label == "cup"
        assert restored.confidence == 0.9

    def test_unknown_dynamic_view_type_raises(self):
        class UnsupportedView:
            pass

        cas = CAS()
        cas.set(view_name=CASViews.COLOR_IMAGE, value=np.random.rand(10, 10, 3))
        cas.set(view_name=CASViews.DEPTH_IMAGE, value=np.random.rand(10, 10))
        cas.set(view_name="custom_unsupported", value=UnsupportedView())

        with pytest.raises(TypeError):
            Storage.generate_dict_from_real_cas(cas=cas)

    def test_camera_observation_roundtrip_preserves_current_frame_state(
        self, *, storage_instance: Storage, cas_data: CAS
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
            world_T_camera=HomogeneousTransformationMatrix3Dimensional(),
        )
        camera_body = sem_world.get_body_by_name(name=camera_frame)
        world_body = sem_world.get_body_by_name(name=world_frame)
        camera_model = create_camera_model()
        camera = Camera(
            name=PrefixedName(name=camera_frame),
            root=camera_body,
            camera_model=camera_model,
        )
        with sem_world.modify_world():
            sem_world.add_semantic_annotation(semantic_annotation=camera)

        transform = HomogeneousTransformationMatrix3Dimensional.from_xyz_quaternion(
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
        cas_data.camera_observation = observation

        result = store_cas_in_storage(storage_instance, cas_data)
        assert result.acknowledged

        retrieved_cas_record = storage_instance.database.cas.find_one(
            {"_id": result.inserted_id}
        )
        assert retrieved_cas_record is not None
        retrieved_cas_record["views"] = {}
        replay_world = World()
        RecordedCameraWorld(observation=observation).install(
            reasoning_world=replay_world
        )
        storage_instance.load_views_from_mongo_in_cas(
            cas_document=retrieved_cas_record, world=replay_world
        )
        restored_observation = retrieved_cas_record["views"][
            CASViews.CAMERA_OBSERVATION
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
