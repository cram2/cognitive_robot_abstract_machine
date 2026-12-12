from copy import deepcopy

import numpy as np
import pytest

import krrood.symbolic_math.symbolic_math as sm
from krrood.adapters.json_serializer import from_json, to_json
from krrood_spatial_math.spatial_types import (
    Point3Dimensional,
    Pose3Dimensional,
)
from krrood_spatial_math.spatial_types_2_dimensional import (
    EmbeddedPlaneProjection,
    Point2Dimensional,
)
from .dataset.frames import NamedFrame


class TestPoint2DimensionalConstruction:
    def test_defaults(self):
        point = Point2Dimensional()
        assert point.x.to_np() == pytest.approx(0)
        assert point.y.to_np() == pytest.approx(0)

    def test_explicit_values(self):
        point = Point2Dimensional(x=1.0, y=2.0)
        assert point.x.to_np() == pytest.approx(1.0)
        assert point.y.to_np() == pytest.approx(2.0)

    def test_shape(self):
        point = Point2Dimensional(x=1, y=2)
        assert point.shape == (2, 1)

    def test_has_no_z(self):
        """
        A 2D point has no height of its own -- unlike ``Point3Dimensional``,
        ``Point2Dimensional`` does not carry a ``z`` attribute at all.
        """
        point = Point2Dimensional(x=1, y=2)
        with pytest.raises(AttributeError):
            point.z

    def test_reference_frame(self):
        frame = NamedFrame(name="world")
        point = Point2Dimensional(x=1, y=2, reference_frame=frame)
        assert point.reference_frame is frame

    def test_setters(self):
        point = Point2Dimensional()
        point.x = 5.0
        point.y = -3.0
        assert point.x.to_np() == pytest.approx(5.0)
        assert point.y.to_np() == pytest.approx(-3.0)


class TestPoint2DimensionalToPoint3:
    def test_unprojects_at_the_given_height_in_its_own_frame(self):
        frame = NamedFrame(name="world")
        point = Point2Dimensional(x=1.0, y=2.0, reference_frame=frame)

        unprojected = point.to_point_3_dimensional(height=5.0)

        assert unprojected.reference_frame is frame
        np.testing.assert_allclose(
            unprojected.to_np(),
            EmbeddedPlaneProjection(plane_frame=frame)
            .unproject(point=point, position_along_line=5.0)
            .to_np(),
        )

    def test_default_height_is_the_plane(self):
        point = Point2Dimensional(x=1.0, y=2.0)

        np.testing.assert_allclose(
            point.to_point_3_dimensional().to_np(),
            EmbeddedPlaneProjection(plane_frame=None).unproject(point=point).to_np(),
        )


class TestPoint2DimensionalFromPoint3:
    def test_defaults_to_the_plane_of_the_point_frame(self):
        frame = NamedFrame(name="world")
        point = Point3Dimensional(1.0, 2.0, 3.0, reference_frame=frame)

        projected = Point2Dimensional.from_point_3_dimensional(point=point)

        assert projected.reference_frame is frame
        np.testing.assert_allclose(
            projected.to_np(),
            EmbeddedPlaneProjection(plane_frame=frame).project(point=point).to_np(),
        )


class TestPoint2DimensionalFromPose:
    def test_projects_the_pose_position(self):
        frame = NamedFrame(name="world")
        pose = Pose3Dimensional.from_xyz_rpy(
            x=1.5, y=-2.5, z=3.0, roll=0.1, pitch=0.2, yaw=0.3, reference_frame=frame
        )

        projected = Point2Dimensional.from_pose(pose=pose)

        assert projected.reference_frame is frame
        np.testing.assert_allclose(
            projected.to_np(),
            EmbeddedPlaneProjection(plane_frame=frame)
            .project(point=pose.position)
            .to_np(),
        )


class TestPoint2DimensionalSymbolic:
    def test_symbolic_variable(self):
        x_variable = sm.FloatVariable(name="x")
        y_variable = sm.FloatVariable(name="y")
        point = Point2Dimensional(x=x_variable, y=y_variable)
        assert not point.is_constant()

    def test_deepcopy(self):
        point = Point2Dimensional(x=1.0, y=2.0)
        copied = deepcopy(point)
        assert copied.x.to_np() == pytest.approx(1.0)
        assert copied.y.to_np() == pytest.approx(2.0)


class TestPoint2DimensionalJSON:
    def test_to_json_roundtrip(self):
        point = Point2Dimensional(x=1.0, y=-2.0)
        data = to_json(point)
        restored = from_json(data)
        assert restored.x.to_np() == pytest.approx(1.0, abs=1e-6)
        assert restored.y.to_np() == pytest.approx(-2.0, abs=1e-6)

    def test_to_json_contains_data_key(self):
        point = Point2Dimensional(x=1.0, y=2.0)
        data = point.to_json()
        assert "data" in data
        assert len(data["data"]) == 2


class TestPoint2DimensionalHash:
    def test_hash_equal_objects(self):
        first = Point2Dimensional(x=1.0, y=2.0)
        second = Point2Dimensional(x=1.0, y=2.0)
        assert hash(first) == hash(second)

    def test_hash_different_objects(self):
        first = Point2Dimensional(x=1.0, y=2.0)
        second = Point2Dimensional(x=1.0, y=2.1)
        assert hash(first) != hash(second)
