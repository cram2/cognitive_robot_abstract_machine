"""
Symbolic spatial types, checked against the numerical reference implementations.
"""

import dataclasses
import gc
from copy import deepcopy

import numpy as np
import pytest

import krrood.symbolic_math.symbolic_math as sm
from krrood.entity_query_language.factories import a, an
from krrood.symbolic_math.exceptions import (
    UnsupportedOperationError,
    WrongDimensionsError,
)
from krrood_spatial_math.exceptions import (
    FramesOnDifferentPlanesError,
    ReferenceFrameMismatchError,
    SpatialTypesError,
)
from krrood_spatial_math.spatial_types import (
    AxisAngle,
    RotationMatrix,
    Quaternion,
    Vector3Dimensional,
    Point3Dimensional,
    HomogeneousTransformationMatrix3Dimensional,
)
from krrood_spatial_math.spatial_types import Pose3Dimensional
from krrood_spatial_math.spatial_types_2_dimensional import (
    HomogeneousTransformationMatrix2Dimensional,
    Point2Dimensional,
    Pose2Dimensional,
    Vector2Dimensional,
)
from krrood_spatial_math.spatial_types import SymbolicSpatialType
from krrood_spatial_math.testing.orientation_comparison import (
    assert_same_axis_angle,
    assert_same_orientation,
)

from .dataset.frames import NamedFrame
from .reference_implementations import (
    rotation_matrix_from_quaternion,
    axis_angle_from_rotation_matrix,
    shortest_angular_distance,
    rotation_matrix_from_axis_angle,
    rotation_matrix_from_rpy,
    quaternion_slerp,
    quaternion_from_axis_angle,
    axis_angle_from_quaternion,
    quaternion_multiply,
    quaternion_conjugate,
    quaternion_from_rpy,
    quaternion_from_rotation_matrix,
)

bool_values = [True, False]
numbers = [-69, 23]
unit_vectors3 = [np.array([1.0, 0, 0]), np.array([0.0, 1, 0])]
points = [np.array([1.0, 2.3, 0.00001]), np.array([0.0, -1, 0])]
quaternions = [np.array([1.0, 0, 0, 0]), np.array([0.0, 1, 0, 0])]


class TestRotationMatrix:
    """
    Rotation matrices and their conversion into other rotation representations.
    """

    def test_expression_with_structural_zeros_is_written_the_same_after_a_round_trip(
        self,
    ) -> None:
        angle = sm.FloatVariable("angle")
        rotation = RotationMatrix.from_vectors(
            x=Vector3Dimensional(sm.cos(angle), sm.sin(angle), 0),
            z=Vector3Dimensional.Z(),
        )
        rotation_json = rotation.to_json()

        assert RotationMatrix.from_json(data=rotation_json).to_json() == rotation_json

    @pytest.mark.parametrize("q1", quaternions)
    @pytest.mark.parametrize("q2", quaternions)
    def test_rotation_distance(self, *, q1, q2):
        m1 = rotation_matrix_from_quaternion(*q1)
        m2 = rotation_matrix_from_quaternion(*q2)
        RotationMatrix()
        actual_angle = RotationMatrix(data=m1).rotational_distance(
            other=RotationMatrix(data=m2)
        )
        _, expected_angle = axis_angle_from_rotation_matrix(m1.T.dot(m2))
        try:
            assert np.allclose(
                shortest_angular_distance(actual_angle.to_np()[0], expected_angle),
                0,
            )
        except AssertionError:
            assert np.allclose(
                shortest_angular_distance(actual_angle.to_np()[0], -expected_angle),
                0,
            )

    @pytest.mark.parametrize("turned", [-1.2, -0.5, -0.1, 0.1, 0.5, 1.2])
    def test_rotational_distance_is_the_shorter_way_round(self, *, turned):
        """
        Turning by ``turned`` towards an orientation half a turn away leaves the rest of
        the half turn to go, whichever way the turn goes.
        """
        start_yaw = 1.47
        goal = RotationMatrix.from_rpy(roll=0, pitch=0, yaw=start_yaw + np.pi)
        current = RotationMatrix.from_rpy(roll=0, pitch=0, yaw=start_yaw + turned)

        distance = current.rotational_distance(other=goal)

        assert distance.to_np()[0] == pytest.approx(np.pi - abs(turned))

    @pytest.mark.parametrize(
        "angle", [0.3, np.pi / 2 - 0.01, np.pi / 2 + 0.01, 2.5, np.pi - 1e-4]
    )
    @pytest.mark.parametrize(
        "axis",
        [
            Vector3Dimensional.Z(),
            Vector3Dimensional.unit_vector(x=1, y=1, z=1),
            Vector3Dimensional.unit_vector(x=0.2, y=-0.9, z=0.3),
        ],
    )
    def test_axis_angle_is_the_rotation_the_matrix_was_built_from(self, *, axis, angle):
        """
        A rotation by less than half a turn reads back as the axis and angle it was
        built from.
        """
        axis_angle = RotationMatrix.from_axis_angle(
            axis_angle=AxisAngle(axis, angle)
        ).axis_angle

        assert axis_angle.angle.to_np()[0] == pytest.approx(angle)
        assert np.allclose(axis_angle.axis.to_np(), axis.to_np())

    @pytest.mark.parametrize("angle", [np.pi + 0.1, 1.5 * np.pi, 2 * np.pi - 0.3])
    def test_axis_angle_of_more_than_half_a_turn_is_the_shorter_way_round(
        self, *, angle
    ):
        """
        A rotation by more than half a turn reads back as the rest of the full turn
        around the opposite axis.
        """
        axis = Vector3Dimensional.unit_vector(x=0.2, y=-0.9, z=0.3)

        axis_angle = RotationMatrix.from_axis_angle(
            axis_angle=AxisAngle(axis, angle)
        ).axis_angle

        assert axis_angle.angle.to_np()[0] == pytest.approx(2 * np.pi - angle)
        assert np.allclose(axis_angle.axis.to_np(), (-axis).to_np())

    def test_axis_angle_of_half_a_turn_describes_the_matrix(self):
        """
        Half a turn reads back as an angle of pi around an axis that rebuilds the
        matrix, as both directions of the axis describe the same rotation.
        """
        rotation = RotationMatrix.from_axis_angle(
            axis_angle=AxisAngle(
                Vector3Dimensional.unit_vector(x=0.2, y=-0.9, z=0.3), np.pi
            )
        )

        axis_angle = rotation.axis_angle

        assert axis_angle.angle.to_np()[0] == pytest.approx(np.pi)
        assert np.allclose(axis_angle.to_coordinate_change().to_np(), rotation.to_np())

    def test_axis_angle_of_the_identity_turns_by_zero_around_z(self):
        """
        The identity has no axis of its own and reads back as no turn around z.
        """
        axis_angle = RotationMatrix().axis_angle

        assert axis_angle.angle.to_np()[0] == 0
        assert np.allclose(axis_angle.axis.to_np(), Vector3Dimensional.Z().to_np())

    @pytest.mark.parametrize("angle", [0, np.pi])
    def test_axis_angle_has_a_finite_derivative_where_its_angle_is_extreme(
        self, *, angle
    ):
        """
        The angle keeps a finite derivative at no turn and at half a turn, where its
        cosine reaches the ends of its range.
        """
        variable = sm.FloatVariable("angle")
        rotation = RotationMatrix.from_axis_angle(
            axis_angle=AxisAngle(
                Vector3Dimensional.unit_vector(x=0.2, y=-0.9, z=0.3), variable
            )
        )

        derivative = rotation.axis_angle.angle.jacobian(variables=[variable])

        assert np.isfinite(
            derivative.substitute(
                old_variables=[variable], new_variables=[angle]
            ).to_np()
        ).all()

    def test_reference_frames(self):
        reference_frame = NamedFrame(name="muh")
        reference_frame2 = NamedFrame(name="muh2")
        m1 = RotationMatrix(reference_frame=reference_frame)
        m2 = RotationMatrix(reference_frame=reference_frame2)
        q = Quaternion(reference_frame=reference_frame)

        assert m1.reference_frame == reference_frame
        assert m1.quaternion.reference_frame == reference_frame
        assert m1.axis_angle.axis.reference_frame == reference_frame
        assert (
            RotationMatrix.from_rpy(reference_frame=reference_frame).reference_frame
            == reference_frame
        )
        assert (m1.to_coordinate_change() @ m2).reference_frame == reference_frame
        assert (m2.to_coordinate_change() @ m1).reference_frame == reference_frame2
        assert m1.x_vector().reference_frame == reference_frame
        assert m1.y_vector().reference_frame == reference_frame
        assert m1.z_vector().reference_frame == reference_frame
        assert m1.from_quaternion(quaternion=q).reference_frame == reference_frame
        assert (
            m1.from_vectors(
                x=Vector3Dimensional.X(),
                y=Vector3Dimensional.Y(),
                reference_frame=reference_frame,
            ).reference_frame
            == reference_frame
        )
        assert m1.inverse().reference_frame is None

    def test_matmul_type_preservation(self):
        rotation_matrix = RotationMatrix()
        rotation = rotation_matrix.to_coordinate_change()
        works = [
            Vector3Dimensional(x=1, y=1, z=1),
            rotation_matrix,
            HomogeneousTransformationMatrix3Dimensional(),
            Pose3Dimensional(),
            Quaternion(),
            AxisAngle(),
            Point3Dimensional(x=1, y=1, z=1),
        ]
        does_not_work = [
            sm.FloatVariable(name="s"),
            sm.Scalar(1),
            np.eye(3),
        ]

        for other in works:
            assert isinstance(rotation @ other, type(other))
        for other in does_not_work:
            with pytest.raises(UnsupportedOperationError):
                # noinspection PyTypeChecker
                rotation @ other

    def test_x_y_z_vector(self):
        v = np.array([1, 1, 1])
        v = v / np.linalg.norm(v)
        R_ref = rotation_matrix_from_axis_angle(v, 1)
        R = RotationMatrix().from_axis_angle(
            axis_angle=AxisAngle(Vector3Dimensional.unit_vector(x=1, y=1, z=1), 1)
        )
        assert np.allclose(R.x_vector(), R_ref[:, 0])
        assert np.allclose(R.y_vector(), R_ref[:, 1])
        assert np.allclose(R.z_vector(), R_ref[:, 2])

    def test_create_RotationMatrix(self):
        s = sm.FloatVariable(name="s")
        r = RotationMatrix.from_rpy(roll=1, pitch=2, yaw=s)
        r = RotationMatrix.from_rpy(roll=1, pitch=2, yaw=3)
        assert isinstance(r, RotationMatrix)
        t = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=1, y=2, z=3)
        r = RotationMatrix(data=t)
        assert t[0, 3].to_np() == 1

    def test_from_vectors(self):
        v = np.array([1, 1, 1])
        v = v / np.linalg.norm(v)
        R_ref = rotation_matrix_from_axis_angle(v, 1)
        x = R_ref[:, 0]
        y = R_ref[:, 1]
        z = R_ref[:, 2]
        x_unit = Vector3Dimensional.from_iterable(data=x)
        x_unit.scale(a=1.1)
        y_unit = Vector3Dimensional.from_iterable(data=y)
        y_unit.scale(a=0.2)
        z_unit = Vector3Dimensional.from_iterable(data=z)
        z_unit.scale(a=1.1)
        assert np.allclose(RotationMatrix.from_vectors(x=x_unit, y=y_unit), R_ref)
        assert np.allclose(RotationMatrix.from_vectors(x=x_unit, z=z_unit), R_ref)
        assert np.allclose(RotationMatrix.from_vectors(y=y_unit, z=z_unit), R_ref)
        assert np.allclose(
            RotationMatrix.from_vectors(x=x_unit, y=y_unit, z=z_unit), R_ref
        )

    @pytest.mark.parametrize(
        "direction",
        [
            np.array([1.0, 2, 3]),
            np.array([1.0, 0, 0]),
            np.array([0.0, 1, 0]),
            np.array([0.0, 0, 1]),
            np.array([1.0, 1, 0]),
            np.array([0.0, 0, -5]),
        ],
    )
    def test_from_x_axis(self, *, direction):
        """
        The x-axis of the result points along the given direction, whatever the
        direction is, and the two axes completing the frame turn it into a proper
        rotation matrix.
        """
        expected_x_axis = direction / np.linalg.norm(direction)

        result = RotationMatrix.from_x_axis(
            x_vector=Vector3Dimensional.from_iterable(data=direction)
        ).to_np()[:3, :3]

        assert np.allclose(result[:, 0], expected_x_axis)
        assert np.allclose(result.T @ result, np.eye(3))
        assert np.isclose(np.linalg.det(result), 1)

    @pytest.mark.parametrize("q", quaternions)
    def test_from_quaternion(self, *, q):
        actual = RotationMatrix.from_quaternion(
            quaternion=Quaternion.from_iterable(data=q)
        )
        expected = rotation_matrix_from_quaternion(*q)
        assert np.allclose(actual, expected)

    @pytest.mark.parametrize("roll", numbers)
    @pytest.mark.parametrize("pitch", numbers)
    @pytest.mark.parametrize("yaw", numbers)
    def test_from_rpy(self, *, roll, pitch, yaw):
        m1 = RotationMatrix.from_rpy(roll=roll, pitch=pitch, yaw=yaw)
        m2 = rotation_matrix_from_rpy(roll, pitch, yaw)
        assert np.allclose(m1, m2)

    @pytest.mark.parametrize("axis", [np.array([1, 0, 0])])
    @pytest.mark.parametrize("angle", numbers)
    def test_rotation3_axis_angle(self, *, axis, angle):
        assert np.allclose(
            RotationMatrix.from_axis_angle(
                axis_angle=AxisAngle(Vector3Dimensional.from_iterable(data=axis), angle)
            ),
            rotation_matrix_from_axis_angle(np.array(axis), angle),
        )

    @pytest.mark.parametrize("q", quaternions)
    def test_axis_angle_from_matrix(self, *, q):
        """
        The axis-angle pair of a rotation matrix is the one of the reference
        implementation.
        """
        m = rotation_matrix_from_quaternion(*q)

        actual_axis = RotationMatrix(data=m).axis_angle.axis
        actual_angle = RotationMatrix(data=m).axis_angle.angle

        expected_axis, expected_angle = axis_angle_from_rotation_matrix(m)
        assert_same_axis_angle(
            actual_angle, actual_axis[:3], expected_angle, expected_axis
        )

        assert actual_axis[-1].to_np() == 0

    @pytest.mark.parametrize("expected_axis", [np.array([1, 0, 0])])
    @pytest.mark.parametrize("expected_angle", numbers)
    def test_axis_angle_from_matrix2(self, *, expected_axis, expected_angle):
        """
        A rotation matrix built from an axis-angle pair, with an angle beyond a full
        turn, yields an axis-angle pair that describes the same rotation.
        """
        m = rotation_matrix_from_axis_angle(expected_axis, expected_angle)
        actual_axis = RotationMatrix(data=m).axis_angle.axis
        actual_angle = RotationMatrix(data=m).axis_angle.angle
        assert_same_axis_angle(
            actual_angle, actual_axis[:3], expected_angle, expected_axis
        )
        assert actual_axis[-1] == 0

    @pytest.mark.parametrize("q", quaternions)
    def test_rpy_from_matrix(self, *, q):
        expected = rotation_matrix_from_quaternion(*q)

        roll = float(RotationMatrix(data=expected).rpy[0].to_np()[0])
        pitch = float(RotationMatrix(data=expected).rpy[1].to_np()[0])
        yaw = float(RotationMatrix(data=expected).rpy[2].to_np()[0])
        actual = rotation_matrix_from_rpy(roll, pitch, yaw)

        assert np.allclose(actual, expected)

    @pytest.mark.parametrize("q", quaternions)
    def test_rpy_from_matrix2(self, *, q):
        matrix = rotation_matrix_from_quaternion(*q)
        roll = RotationMatrix(data=matrix).rpy[0]
        pitch = RotationMatrix(data=matrix).rpy[1]
        yaw = RotationMatrix(data=matrix).rpy[2]
        r1 = RotationMatrix.from_rpy(roll=roll, pitch=pitch, yaw=yaw)
        assert np.allclose(r1, matrix, atol=1.0e-4)

    def test_initialization(self):
        """
        Test various ways to initialize RotationMatrix.
        """
        # Default initialization (identity)
        r_identity = RotationMatrix()
        assert isinstance(r_identity, RotationMatrix)
        identity_np = r_identity
        expected_identity = np.eye(4)
        assert np.allclose(identity_np, expected_identity)

        # From another RotationMatrix
        r_copy = RotationMatrix(data=r_identity)
        assert isinstance(r_copy, RotationMatrix)
        assert np.allclose(r_copy, identity_np)

        # From numpy array
        rotation_data = np.eye(4)
        rotation_data[0, 1] = 0.5  # Add some rotation
        r_from_np = RotationMatrix(data=rotation_data)
        assert isinstance(r_from_np, RotationMatrix)

        # From TransformationMatrix
        t = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1, y=2, z=3, roll=0.1, pitch=0.2, yaw=0.3
        )
        r_from_t = RotationMatrix(data=t)
        assert isinstance(r_from_t, RotationMatrix)
        # Should preserve rotation part only
        assert r_from_t[0, 3] == 0
        assert r_from_t[1, 3] == 0
        assert r_from_t[2, 3] == 0

    def test_sanity_check(self):
        """
        Test that sanity check enforces proper rotation matrix structure.
        """
        # Valid 4x4 matrix should pass
        valid_matrix = np.eye(4)
        r = RotationMatrix(data=valid_matrix)

        # Check that homogeneous coordinates are enforced
        assert r[0, 3] == 0
        assert r[1, 3] == 0
        assert r[2, 3] == 0
        assert r[3, 0] == 0
        assert r[3, 1] == 0
        assert r[3, 2] == 0
        assert r[3, 3] == 1

    def test_orthogonality_properties(self):
        """
        Test orthogonality properties of rotation matrices.
        """
        # Create rotation from known values
        r = RotationMatrix.from_rpy(roll=0.1, pitch=0.2, yaw=0.3)

        # Test orthogonality: R @ R.T = I
        should_be_identity = r.to_np() @ r.T.to_np()
        assert np.allclose(should_be_identity, np.eye(4), atol=1e-10)

        # Test that determinant is 1 (proper rotation, not reflection)
        det = r.generic_matrix.det()
        assert np.allclose(det, 1.0, atol=1e-10)

    def test_transpose(self):
        """
        Test transpose operation and its properties.
        """
        r = RotationMatrix.from_rpy(roll=0.1, pitch=0.2, yaw=0.3)
        r_t = r.T

        assert isinstance(r_t, RotationMatrix)

        # For rotation matrices: R.T = R^(-1)
        product = r.to_np() @ r_t.to_np()
        identity = RotationMatrix()
        assert np.allclose(product, identity, atol=1e-10)

        # Double transpose should give original
        r_tt = r_t.T
        assert np.allclose(r, r_tt)

    def test_inverse(self):
        """
        Test matrix inversion for rotation matrices.
        """
        r = RotationMatrix.from_rpy(roll=0.5, pitch=-0.3, yaw=1.2)

        # For rotation matrices, inverse should equal transpose
        r_inv = r.inverse()
        r_t = r.T
        assert isinstance(r_inv, RotationMatrix)
        assert np.allclose(r_inv, r_t, atol=1e-10)

        # R @ R^(-1) = I
        identity_check = (
            r.to_coordinate_change() @ r_inv.to_coordinate_change()
        ).to_np()
        identity = RotationMatrix()
        assert np.allclose(identity_check, identity, atol=1e-10)

    def test_composition(self):
        """
        Test composition of multiple rotations.
        """
        r1 = RotationMatrix.from_rpy(roll=0.1, pitch=0, yaw=0)  # Roll
        r2 = RotationMatrix.from_rpy(roll=0, pitch=0.2, yaw=0)  # Pitch
        r3 = RotationMatrix.from_rpy(roll=0, pitch=0, yaw=0.3)  # Yaw

        # Test that composition works
        combined = (
            r3.to_coordinate_change()
            @ r2.to_coordinate_change()
            @ r1.to_coordinate_change()
        ).rotation_matrix
        assert isinstance(combined, RotationMatrix)

        # Note: Order matters in rotation composition, so this might not be exactly equal
        # but both should be valid rotation matrices
        assert np.allclose(combined.generic_matrix.det(), 1.0)
        assert np.allclose(combined.to_np() @ combined.T.to_np(), np.eye(4), atol=1e-10)

    def test_vector_rotation(self):
        """
        Test rotation of vectors and unit vectors.
        """
        # 90-degree rotation around Z-axis
        r_z90 = RotationMatrix.from_axis_angle(
            axis_angle=AxisAngle(Vector3Dimensional.Z(), np.pi / 2)
        )

        # Rotate unit vector along X-axis
        x_axis = Vector3Dimensional.X()
        rotated = r_z90.to_coordinate_change() @ x_axis

        assert isinstance(rotated, Vector3Dimensional)
        # Should become Y-axis
        expected = np.array([0, 1, 0, 0])  # Homogeneous coordinates
        assert np.allclose(rotated, expected, atol=1e-10)

        # Test with regular Vector3Dimensional
        v = Vector3Dimensional(x=1, y=0, z=0)
        rotated_v = r_z90.to_coordinate_change() @ v
        assert isinstance(rotated_v, Vector3Dimensional)
        assert np.allclose(rotated_v[:3], np.array([0, 1, 0]), atol=1e-10)

    def test_frame_properties(self):
        """
        Test reference frame and child frame properties.
        """
        r = RotationMatrix()

        # Initially should be None
        assert r.reference_frame is None

        # Test frame preservation in operations
        r1 = RotationMatrix.from_rpy(roll=0.1, pitch=0.2, yaw=0.3)
        r2 = RotationMatrix.from_rpy(roll=0.2, pitch=0.3, yaw=0.4)

        result = r1.to_coordinate_change() @ r2
        # Frame handling depends on implementation, krrood_test basic structure
        assert hasattr(result, "reference_frame")

    def test_to_conversions(self):
        """
        Test conversion methods to other representations.
        """
        r = RotationMatrix.from_rpy(roll=0.1, pitch=0.2, yaw=0.3)

        # Test conversion to axis-angle
        axis, angle = r.axis_angle.axis, r.axis_angle.angle
        assert isinstance(axis, Vector3Dimensional)
        assert axis[3] == 0  # Should be a vector, not point
        assert hasattr(angle, "to_np")  # Should be Expression or similar

        # Test conversion to RPY
        roll, pitch, yaw = r.rpy
        assert np.allclose(roll, 0.1, atol=1e-10)
        assert np.allclose(pitch, 0.2, atol=1e-10)
        assert np.allclose(yaw, 0.3, atol=1e-10)

        # Test conversion to quaternion
        q = r.quaternion
        assert isinstance(q, Quaternion)

        # Round-trip krrood_test: R -> Q -> R should preserve rotation
        r_roundtrip = RotationMatrix.from_quaternion(quaternion=q)
        assert np.allclose(r, r_roundtrip, atol=1e-10)

    @pytest.mark.parametrize("roll", [np.pi / 2, 0, -np.pi / 23])
    @pytest.mark.parametrize("pitch", [np.pi / 3, 0, -np.pi / 23])
    @pytest.mark.parametrize("yaw", [np.pi / 2, 0, -np.pi / 23])
    def test_rpy_roundtrip(self, *, roll, pitch, yaw):
        r = RotationMatrix.from_rpy(roll=roll, pitch=pitch, yaw=yaw)
        r_roll, r_pitch, r_yaw = r.rpy

        assert np.allclose(r_roll, roll, atol=1e-10)
        assert np.allclose(r_pitch, pitch, atol=1e-10)
        assert np.allclose(r_yaw, yaw, atol=1e-10)

    @pytest.mark.parametrize("axis", unit_vectors3)
    @pytest.mark.parametrize("angle", numbers)
    def test_axis_angle_properties(self, *, axis, angle):

        axis_unit = Vector3Dimensional.from_iterable(data=axis)
        r = RotationMatrix.from_axis_angle(axis_angle=AxisAngle(axis_unit, angle))

        # Test that axis is preserved (rotation around axis shouldn't change axis)
        rotated_axis = r.to_coordinate_change() @ axis_unit
        # For rotation around axis, the axis should remain unchanged
        dot_product = axis_unit @ rotated_axis
        assert np.allclose(dot_product, 1.0, atol=1e-10)

    def test_small_angle_approximation(self):
        """
        Test behavior with very small rotation angles.
        """
        small_angle = 1e-8

        # Small rotation around Z-axis
        r = RotationMatrix.from_axis_angle(
            axis_angle=AxisAngle(Vector3Dimensional.Z(), small_angle)
        )
        rotation_part = r[:3, :3]

        # Should be close to identity for very small angles
        assert np.allclose(rotation_part, np.eye(3), atol=1e-7)

        # But determinant should still be 1
        assert np.allclose(rotation_part.det(), 1.0, atol=1e-12)

    def test_symbolic_operations(self):
        """
        Test operations with symbolic expressions.
        """
        angle_sym = sm.FloatVariable(name="theta")

        # Create symbolic rotation
        r_sym = RotationMatrix.from_axis_angle(
            axis_angle=AxisAngle(Vector3Dimensional.Z(), angle_sym)
        )

        # Should be able to compose with other rotations
        r_numeric = RotationMatrix.from_rpy(roll=0.1, pitch=0, yaw=0)
        result = r_sym.to_coordinate_change() @ r_numeric

        assert isinstance(result, RotationMatrix)

        # Should contain the variable
        variables = result.free_variables()
        variable_names = [s.name for s in variables if hasattr(s, "name")]
        assert "theta" in variable_names

    def test_compilation(self):
        """
        Test compilation and execution of rotation matrices.
        """
        # Test symbolic rotation compilation
        compiled_rotation = RotationMatrix.from_axis_angle(
            axis_angle=AxisAngle(Vector3Dimensional.Z(), np.pi / 4)
        )

        # Should be a valid 4x4 rotation matrix
        assert compiled_rotation.shape == (4, 4)
        assert np.allclose(compiled_rotation.generic_matrix.det(), 1.0)
        assert np.allclose(
            compiled_rotation.to_np() @ compiled_rotation.T.to_np(),
            np.eye(4),
            atol=1e-10,
        )

    def test_edge_cases(self):
        """
        Test edge cases and boundary conditions.
        """
        # Zero rotation
        r_zero = RotationMatrix.from_axis_angle(
            axis_angle=AxisAngle(Vector3Dimensional.X(), 0)
        )
        identity = RotationMatrix()
        assert np.allclose(r_zero, identity, atol=1e-12)

        # Full rotation (2π)
        r_full = RotationMatrix.from_axis_angle(
            axis_angle=AxisAngle(Vector3Dimensional.Y(), 2 * np.pi)
        )
        assert np.allclose(r_full, identity, atol=1e-10)

        # π rotation (180 degrees)
        r_pi = RotationMatrix.from_axis_angle(
            axis_angle=AxisAngle(Vector3Dimensional.Z(), np.pi)
        )
        rotation_part = r_pi[:3, :3]
        # Should flip X and Y axes
        expected_rotation = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]])
        assert np.allclose(rotation_part, expected_rotation, atol=1e-10)

    def test_quaternion_consistency(self):
        """
        Test consistency between quaternion and rotation matrix representations.
        """
        # Create rotation via different methods
        r_rpy = RotationMatrix.from_rpy(roll=0.1, pitch=0.2, yaw=0.3)
        q = r_rpy.quaternion
        r_from_q = RotationMatrix.from_quaternion(quaternion=q)

        # Should be identical
        assert np.allclose(r_rpy, r_from_q, atol=1e-12)

    def test_determinant_preservation(self):
        """Test that all operations preserve determinant = 1"""
        r1 = RotationMatrix.from_rpy(roll=0.5, pitch=-0.3, yaw=1.2)
        r2 = RotationMatrix.from_axis_angle(
            axis_angle=AxisAngle(Vector3Dimensional.unit_vector(x=1, y=1, z=1), 0.8)
        )

        operations_to_test = [
            r1,
            r1.T,
            r1.inverse(),
            r1.to_coordinate_change() @ r2,
            r2.to_coordinate_change() @ r1,
        ]

        for r in operations_to_test:
            rotation_part = r[:3, :3]
            det = rotation_part.det()
            assert np.allclose(det, 1.0, atol=1e-10), (
                f"Determinant {det} != 1.0 for operation"
            )

    def test_deepcopy_of_default_constructed_matrix(self):
        """
        The identity shortcut in the constructor still yields a copyable matrix.
        """
        rotation = RotationMatrix()

        rotation_copy = deepcopy(rotation)

        assert isinstance(rotation_copy, RotationMatrix)
        np.testing.assert_array_equal(rotation_copy.to_np(), rotation.to_np())


class TestPoint3Dimensional:
    def test_the_midpoint_lies_halfway_between_both_points(self):
        near = Point3Dimensional(x=0, y=2, z=4)
        far = Point3Dimensional(x=2, y=6, z=-4)

        np.testing.assert_allclose(
            near.midpoint(other=far).to_np(),
            Point3Dimensional(x=1, y=4, z=0).to_np(),
        )

    def test_the_midpoint_is_the_same_whichever_point_it_is_asked_of(self):
        near = Point3Dimensional(x=0, y=2, z=4)
        far = Point3Dimensional(x=2, y=6, z=-4)

        np.testing.assert_allclose(
            near.midpoint(other=far).to_np(), far.midpoint(other=near).to_np()
        )

    def test_a_point_meets_itself_where_it_already_is(self):
        point = Point3Dimensional(x=1, y=-2, z=3)

        np.testing.assert_allclose(point.midpoint(other=point).to_np(), point.to_np())

    def test_the_midpoint_stays_in_the_frame_the_points_were_given_in(self):
        reference_frame = NamedFrame(name="muh")
        near = Point3Dimensional(x=0, y=0, z=0, reference_frame=reference_frame)
        far = Point3Dimensional(x=2, y=0, z=0, reference_frame=reference_frame)

        assert near.midpoint(other=far).reference_frame is reference_frame

    def test_distance_point_to_line_segment1(self):
        p = Point3Dimensional(x=0, y=0, z=0)
        start = Point3Dimensional(x=0, y=0, z=-1)
        end = Point3Dimensional(x=0, y=0, z=1)
        distance = p.distance_to_line_segment(line_start=start, line_end=end)[0]
        nearest = p.distance_to_line_segment(line_start=start, line_end=end)[1]
        assert np.allclose(distance, 0)
        assert np.allclose(nearest, p)

    def test_distance_point_to_line_segment2(self):
        p = Point3Dimensional(x=0, y=1, z=0.5)
        start = Point3Dimensional(x=0, y=0, z=0)
        end = Point3Dimensional(x=0, y=0, z=1)
        distance = p.distance_to_line_segment(line_start=start, line_end=end)[0]
        nearest = p.distance_to_line_segment(line_start=start, line_end=end)[1]
        assert np.allclose(distance, 1)
        assert np.allclose(nearest, Point3Dimensional(x=0, y=0, z=0.5))

    def test_distance_point_to_line_segment3(self):
        p = Point3Dimensional(x=0, y=1, z=2)
        start = Point3Dimensional(x=0, y=0, z=0)
        end = Point3Dimensional(x=0, y=0, z=1)
        distance = p.distance_to_line_segment(line_start=start, line_end=end)[0]
        nearest = p.distance_to_line_segment(line_start=start, line_end=end)[1]
        assert np.allclose(distance, 1.4142135623730951)
        assert np.allclose(nearest, Point3Dimensional(x=0, y=0, z=1.0))

    @pytest.mark.parametrize("v", [np.array([1, 2, 3.0]), [0, 0, 0.0], (-1, 0, 0.0)])
    def test_norm(self, *, v):
        p = Point3Dimensional.from_iterable(data=v)
        actual = p.norm()
        expected = np.linalg.norm(v)
        assert np.allclose(actual, expected)

    def test_from_iterable_copies_a_symbolic_math_type_input(self):
        """
        `from_iterable` must not alias a SymbolicMathType input's casadi_sx: the result
        must own an independent container from the source.
        """
        source = Point3Dimensional(x=1, y=2, z=3)
        result = Point3Dimensional.from_iterable(data=source)
        assert result.casadi_sx is not source.casadi_sx

    def test_from_iterable_copies_a_raw_casadi_sx_input(self):
        """
        `from_iterable` must not alias a raw casadi_sx input: the result must own its
        own container rather than the one passed in.
        """
        source = Point3Dimensional(x=1, y=2, z=3)
        result = Point3Dimensional.from_iterable(data=source.casadi_sx)
        assert result.casadi_sx is not source.casadi_sx

    def test_init(self):
        l = [1, 2, 3]
        s = sm.FloatVariable(name="s")
        e = sm.Scalar(1)
        v = Vector3Dimensional(x=1, y=1, z=1)
        p = Point3Dimensional(x=l[0], y=l[1], z=l[2])
        r = RotationMatrix()
        q = Quaternion()
        t = HomogeneousTransformationMatrix3Dimensional()

        Point3Dimensional()
        Point3Dimensional(x=s, y=e, z=0)
        assert np.allclose(p[3], 1)
        assert np.allclose(p[:3], l)

        Point3Dimensional.from_iterable(data=v)
        Point3Dimensional.from_iterable(data=l)
        with pytest.raises(WrongDimensionsError):
            Point3Dimensional.from_iterable(data=r.to_np())
        with pytest.raises(WrongDimensionsError):
            Point3Dimensional.from_iterable(data=t.to_np())
        with pytest.raises(WrongDimensionsError):
            Point3Dimensional.from_iterable(data=t.to_np())

    @pytest.mark.parametrize("condition", bool_values)
    def test_if_greater_zero(self, *, condition):
        if_result, else_result = (
            Point3Dimensional(1, 2, 3),
            Point3Dimensional(4, 5, 6),
        )
        actual = sm.if_greater_zero(condition, if_result, else_result)
        expected = if_result if condition > 0 else else_result
        assert np.allclose(actual, expected)

    def test_arithmetic_operations(self):
        """
        Test all allowed arithmetic operations on Point3Dimensional.
        """
        p1 = Point3Dimensional(x=1, y=2, z=3)
        p2 = Point3Dimensional(x=4, y=5, z=6)
        v = Vector3Dimensional(x=1, y=1, z=1)
        s = sm.FloatVariable(name="s")

        # Test Point + Vector = Point (translate point by vector)
        result = p1 + v
        assert isinstance(result, Point3Dimensional)
        assert result.x == 2 and result.y == 3 and result.z == 4
        assert result[3] == 1  # Homogeneous coordinate preserved
        assert result.reference_frame == p1.reference_frame

        # Test Point - Point = Vector (displacement between points)
        result2 = p2 - p1
        assert isinstance(result2, Vector3Dimensional)
        assert result2.x == 3 and result2.y == 3 and result2.z == 3
        assert result2[3] == 0  # Vector has 0 in homogeneous coordinate
        assert result2.reference_frame == p2.reference_frame

        # Test Point - Vector = Point (translate point by negative vector)
        result3 = p2 - v
        assert isinstance(result3, Point3Dimensional)
        assert result3.x == 3 and result3.y == 4 and result3.z == 5
        assert result3[3] == 1
        assert result3.reference_frame == p2.reference_frame

        # Test -Point = Point (negate all coordinates)
        result4 = -p1
        assert isinstance(result4, Point3Dimensional)
        assert result4.x == -1 and result4.y == -2 and result4.z == -3
        assert result4[3] == 1
        assert result4.reference_frame == p1.reference_frame

        # Test Point.norm() = scalar (distance from origin)
        result5 = p1.norm()
        assert isinstance(result5, sm.SymbolicMathType)
        expected_norm = np.sqrt(1**2 + 2**2 + 3**2)
        assert np.allclose(result5, expected_norm)

        # Test operations with symbolic expressions
        x = sm.FloatVariable(name="x")
        p_symbolic = Point3Dimensional(x, y=2, z=3)
        result6 = p_symbolic + v
        assert isinstance(result6, Point3Dimensional)
        assert result6[3] == 1

        # Test property access
        assert p1.x == 1
        assert p1.y == 2
        assert p1.z == 3

        # Test property assignment
        p_copy = Point3Dimensional(x=1, y=2, z=3)
        p_copy.x = 10
        p_copy.y = 20
        p_copy.z = 30
        assert p_copy[0] == 10 and p_copy[1] == 20 and p_copy[2] == 30
        assert p_copy[3] == 1

    def test_properties(self):
        """
        Test x, y, z property getters and setters.
        """
        p = Point3Dimensional(x=1, y=2, z=3)

        # Test getters
        assert p.x == 1
        assert p.y == 2
        assert p.z == 3

        # Test setters
        p.x = 10
        p.y = 20
        p.z = 30
        assert p[0] == 10
        assert p[1] == 20
        assert p[2] == 30
        assert p[3] == 1  # Homogeneous coordinate unchanged

    def test_geometric_operations(self):
        """
        Test geometric operations specific to points.
        """
        p1 = Point3Dimensional(x=0, y=0, z=0)  # Origin
        p2 = Point3Dimensional(x=3, y=4, z=0)  # Point on XY plane

        # Distance between points (via subtraction and norm)
        displacement = p2 - p1
        assert isinstance(displacement, Vector3Dimensional)
        distance = displacement.norm()
        assert np.allclose(distance, 5.0)  # 3-4-5 triangle

        # Midpoint calculation
        midpoint = p1 + (p2 - p1) * 0.5
        assert isinstance(midpoint, Point3Dimensional)
        assert np.allclose(midpoint.x, 1.5)
        assert np.allclose(midpoint.y, 2.0)
        assert np.allclose(midpoint.z, 0.0)

    def test_reference_frame_preservation(self):
        """
        Test that reference frames are properly preserved through operations.
        """
        p1 = Point3Dimensional(x=1, y=2, z=3)  # reference_frame=some_frame
        v = Vector3Dimensional(x=1, y=1, z=1)

        # Operations should preserve the reference frame of the point
        result = p1 + v
        assert result.reference_frame == p1.reference_frame

        result = -p1
        assert result.reference_frame == p1.reference_frame

        # Point - Point should preserve reference frame of left operand
        p2 = Point3Dimensional(x=4, y=5, z=6)
        result = p1 - p2
        assert isinstance(result, Vector3Dimensional)
        assert result.reference_frame == p1.reference_frame

    def test_invalid_add(self):
        point = Point3Dimensional()
        does_not_work = [
            1.0,
            point,
            RotationMatrix(),
            Quaternion(),
            HomogeneousTransformationMatrix3Dimensional(),
            sm.FloatVariable(name="s"),
            Pose3Dimensional(),
        ]
        for other in does_not_work:
            with pytest.raises(TypeError):
                # noinspection PyTypeChecker
                point + other

    def test_invalid_sub(self):
        point = Point3Dimensional()
        does_not_work = [
            1.0,
            RotationMatrix(),
            Quaternion(),
            HomogeneousTransformationMatrix3Dimensional(),
            sm.FloatVariable(name="s"),
            Pose3Dimensional(),
        ]
        for other in does_not_work:
            with pytest.raises(TypeError):
                # noinspection PyTypeChecker
                point - other

    def test_invalid_multiplication(self):
        point = Point3Dimensional()
        does_not_work = [
            1.0,
            RotationMatrix(),
            Quaternion(),
            HomogeneousTransformationMatrix3Dimensional(),
            sm.FloatVariable(name="s"),
            Pose3Dimensional(),
        ]
        for other in does_not_work:
            with pytest.raises(TypeError):
                # noinspection PyTypeChecker
                point * other

    def test_invalid_division(self):
        point = Point3Dimensional()
        does_not_work = [
            1.0,
            RotationMatrix(),
            Quaternion(),
            HomogeneousTransformationMatrix3Dimensional(),
            sm.FloatVariable(name="s"),
            Pose3Dimensional(),
        ]
        for other in does_not_work:
            with pytest.raises(TypeError):
                # noinspection PyTypeChecker
                point / other

    def test_invalid_mat_mul(self):
        point = Point3Dimensional()
        does_not_work = [
            1.0,
            RotationMatrix(),
            Quaternion(),
            HomogeneousTransformationMatrix3Dimensional(),
            sm.FloatVariable(name="s"),
            Pose3Dimensional(),
        ]
        for other in does_not_work:
            with pytest.raises(TypeError):
                # noinspection PyUnresolvedReferences
                point @ other

    @pytest.mark.parametrize("p1_data", points)
    @pytest.mark.parametrize("p2_data", points)
    def test_distance_property_based(self, *, p1_data, p2_data):
        p1 = Point3Dimensional.from_iterable(data=p1_data)
        p2 = Point3Dimensional.from_iterable(data=p2_data)

        # Distance via subtraction and norm
        displacement = p2 - p1
        actual = displacement.norm()

        # Compare with numpy calculation
        expected = np.linalg.norm(np.array(p2_data) - np.array(p1_data))

        assert np.allclose(actual, expected)

    def test_transformation_operations(self):
        """
        Test transformation matrix operations with points.
        """
        p = Point3Dimensional(x=1, y=2, z=3)
        t = HomogeneousTransformationMatrix3Dimensional()

        # Test matrix @ point = point (homogeneous transformation)
        result = t @ p
        assert isinstance(result, Point3Dimensional)
        assert result[3] == 1  # Homogeneous coordinate preserved

    def test_project_to_line(self):
        point = Point3Dimensional(x=1, y=2, z=3)
        line_point = Point3Dimensional(x=0, y=0, z=0)
        line_direction = Vector3Dimensional(x=1, y=2, z=3)  # Point lies on this line
        point, distance = point.project_to_line(
            line_point=line_point, line_direction=line_direction
        )
        assert np.allclose(distance, 0.0)
        assert np.allclose(point, np.array([1, 2, 3, 1]))

        point = Point3Dimensional(x=1, y=0, z=0)
        line_point = Point3Dimensional(x=0, y=0, z=0)
        line_direction = Vector3Dimensional(x=0, y=1, z=0)  # Y-axis
        point, distance = point.project_to_line(
            line_point=line_point, line_direction=line_direction
        )
        assert np.allclose(distance, 1.0)
        assert np.allclose(point, np.array([0, 0, 0, 1]))

        point = Point3Dimensional(x=0, y=0, z=5)
        line_point = Point3Dimensional(x=0, y=0, z=0)
        line_direction = Vector3Dimensional(x=1, y=0, z=0)  # X-axis
        point, distance = point.project_to_line(
            line_point=line_point, line_direction=line_direction
        )
        assert np.allclose(distance, 5.0)
        assert np.allclose(point, np.array([0, 0, 0, 1]))

    def test_project_to_plane(self):
        p = Point3Dimensional(x=0, y=0, z=1)
        actual, distance = p.project_to_plane(
            frame_V_plane_vector1=Vector3Dimensional.X(),
            frame_V_plane_vector2=Vector3Dimensional.Y(),
        )
        expected = Point3Dimensional(x=0, y=0, z=0)
        assert np.allclose(actual, expected)
        assert np.allclose(distance, 1)

    def test_compilation_and_execution(self):
        """
        Test that Point3Dimensional operations compile and execute correctly.
        """
        # Test point arithmetic compilation
        compiled_add = Point3Dimensional(x=1, y=2, z=3) + Vector3Dimensional(
            x=1, y=1, z=1
        )
        expected = np.array([2, 3, 4, 1])
        assert np.allclose(compiled_add, expected)

        # Test point subtraction compilation
        compiled_sub = Point3Dimensional(x=5, y=6, z=7) - Point3Dimensional(
            x=1, y=2, z=3
        )
        expected_vector = np.array([4, 4, 4, 0])  # Result is a Vector3Dimensional
        assert np.allclose(compiled_sub, expected_vector)

    def test_edge_cases(self):
        """
        Test edge cases and boundary conditions.
        """
        # Test with zero coordinates
        p_zero = Point3Dimensional(x=0, y=0, z=0)
        assert p_zero[0] == 0 and p_zero[1] == 0 and p_zero[2] == 0
        assert p_zero[3] == 1

        # Test with negative coordinates
        p_neg = Point3Dimensional(x=-1, y=-2, z=-3)
        assert p_neg[0] == -1 and p_neg[1] == -2 and p_neg[2] == -3
        assert p_neg[3] == 1

        # Test very large coordinates
        large_val = 1e6
        p_large = Point3Dimensional(x=large_val, y=large_val, z=large_val)
        assert p_large[0] == large_val
        assert p_large[3] == 1

        # Test very small coordinates
        small_val = 1e-6
        p_small = Point3Dimensional(x=small_val, y=small_val, z=small_val)
        assert p_small[0] == small_val
        assert p_small[3] == 1

    def test_symbolic_operations(self):
        """
        Test operations with symbolic expressions.
        """
        x, y, z = sm.create_float_variables(["x", "y", "z"])
        p_symbolic = Point3Dimensional(x=x, y=y, z=z)
        p_numeric = Point3Dimensional(x=1, y=2, z=3)

        # Test symbolic point operations
        result = p_symbolic + Vector3Dimensional(x=1, y=1, z=1)
        assert isinstance(result, Point3Dimensional)
        assert result[3] == 1

        # Test mixed symbolic/numeric operations
        result = p_symbolic - p_numeric
        assert isinstance(result, Vector3Dimensional)
        assert result[3] == 0

        # Verify symbolic expressions are preserved
        variables = result.free_variables()
        variable_names = [s.name for s in variables if hasattr(s, "name")]
        assert "x" in variable_names and "y" in variable_names and "z" in variable_names


class TestVector3:
    """
    Building, combining and measuring 3D vectors.
    """

    @pytest.mark.parametrize("u", unit_vectors3)
    @pytest.mark.parametrize("v", unit_vectors3)
    def test_cross(self, *, u, v):
        assert np.allclose(
            Vector3Dimensional.from_iterable(data=u).cross(
                other=Vector3Dimensional.from_iterable(data=v)
            )[:3],
            np.cross(u, v),
        )

    def test_init(self):
        l = [1, 2, 3]
        s = sm.FloatVariable(name="s")
        e = sm.Scalar(1)
        v = Vector3Dimensional(x=1, y=1, z=1)
        p = Point3Dimensional(x=1, y=1, z=1)
        r = RotationMatrix()
        q = Quaternion()
        t = HomogeneousTransformationMatrix3Dimensional()

        Vector3Dimensional()
        Vector3Dimensional(x=s, y=e, z=0)
        v = Vector3Dimensional(x=l[0], y=l[1], z=l[2])
        assert v[0] == l[0]
        assert v[1] == l[1]
        assert v[2] == l[2]
        assert v[3] == 0  # Vector3Dimensional has 0 in homogeneous coordinate

        Vector3Dimensional.from_iterable(data=v)
        Vector3Dimensional.from_iterable(
            data=p
        )  # Can create Vector3Dimensional from Point3Dimensional
        Vector3Dimensional.from_iterable(data=v)
        Vector3Dimensional.from_iterable(data=v.casadi_sx)
        Vector3Dimensional.from_iterable(data=l)
        Vector3Dimensional.from_iterable(data=q)
        with pytest.raises(WrongDimensionsError):
            Vector3Dimensional.from_iterable(data=r.to_np())
        with pytest.raises(WrongDimensionsError):
            Vector3Dimensional.from_iterable(data=t.to_np())
        with pytest.raises(WrongDimensionsError):
            Vector3Dimensional.from_iterable(data=t.to_np())

    @pytest.mark.parametrize("v", points)
    def test_is_length_1(self, *, v):
        unit_v = Vector3Dimensional.unit_vector(x=v[0], y=v[1], z=v[2])
        assert np.allclose(unit_v.norm(), 1)

    def test_length_0(self):
        unit_v = Vector3Dimensional.unit_vector(x=0, y=0, z=0)
        assert np.isnan(unit_v.norm().to_np())

    @pytest.mark.parametrize("v", points)
    def test_norm(self, *, v):
        expected = np.linalg.norm(v)
        v = Vector3Dimensional.from_iterable(data=v)
        actual = v.norm()
        assert np.allclose(actual, expected)

    @pytest.mark.parametrize("nominator", unit_vectors3)
    @pytest.mark.parametrize("denominator", numbers)
    @pytest.mark.parametrize("if_nan", unit_vectors3)
    def test_save_division(self, *, nominator, denominator, if_nan):
        nominator_expr = Vector3Dimensional.from_iterable(data=nominator)
        denominator_expr = sm.Scalar(data=denominator)
        if_nan_expr = Vector3Dimensional.from_iterable(data=if_nan)
        result = nominator_expr.safe_division(
            other=denominator_expr, if_nan=if_nan_expr
        )
        if denominator == 0:
            assert np.allclose(result[:3], if_nan)
        else:
            assert np.allclose(result[:3], np.array(nominator) / denominator)

    @pytest.mark.parametrize("u", points)
    @pytest.mark.parametrize("v", points)
    def test_dot(self, *, u, v):
        result = Vector3Dimensional.from_iterable(
            data=u
        ) @ Vector3Dimensional.from_iterable(data=v)
        expected = np.dot(u, v.T)
        assert np.allclose(result, expected)

    def test_cross_product(self):
        """
        Test cross product operations.
        """
        v1 = Vector3Dimensional(x=1, y=0, z=0)
        v2 = Vector3Dimensional(x=0, y=1, z=0)

        result = v1.cross(other=v2)
        assert isinstance(result, Vector3Dimensional)
        assert result[3] == 0
        # Cross product of x and y unit vectors should be z unit vector
        assert np.allclose(result[:3], np.array([0, 0, 1]))

        # Cross product is anti-commutative
        result2 = v2.cross(other=v1)
        assert np.allclose(result2[:3], np.array([0, 0, -1]))

    def test_properties(self):
        """
        Test x, y, z property getters and setters.
        """
        v = Vector3Dimensional(x=1, y=2, z=3)

        # Test getters
        assert v.x == 1
        assert v.y == 2
        assert v.z == 3

        # Test setters
        v.x = 10
        v.y = 20
        v.z = 30
        assert v[0] == 10
        assert v[1] == 20
        assert v[2] == 30
        assert v[3] == 0  # Homogeneous coordinate unchanged

    def test_reference_frame_preservation(self):
        """
        Test that reference frames are properly preserved through operations.
        """
        # This would require a mock reference frame object
        v1 = Vector3Dimensional(x=1, y=2, z=3)  # reference_frame=some_frame
        v2 = Vector3Dimensional(x=4, y=5, z=6)

        # Operations should preserve the reference frame of the left operand
        result = v1 + v2
        assert result.reference_frame == v1.reference_frame

        result = v1 * 2
        assert result.reference_frame == v1.reference_frame

        result = -v1
        assert result.reference_frame == v1.reference_frame

    def test_negation(self):
        """
        Test unary negation operator.
        """
        v = Vector3Dimensional(x=1, y=-2, z=3)
        result = -v

        assert isinstance(result, Vector3Dimensional)
        assert result[0] == -1
        assert result[1] == 2
        assert result[2] == -3
        assert result[3] == 0

    def test_angle_between(self):
        v1 = Vector3Dimensional(x=1, y=0, z=0)
        v2 = Vector3Dimensional(x=0, y=1, z=0)
        angle = v1.angle_between(other=v2)
        assert np.allclose(angle, np.pi / 2)

    def test_scale_method(self):
        """
        Test the scale method with safe and unsafe modes.
        """
        v = Vector3Dimensional(x=3, y=4, z=0)  # Length = 5

        # Safe scaling (default)
        v_copy = Vector3Dimensional(x=3, y=4, z=0)
        v_copy.scale(a=10)
        expected_norm = v_copy.norm()
        assert np.allclose(expected_norm, 10)

        # Unsafe scaling
        v_copy2 = Vector3Dimensional(x=3, y=4, z=0)
        v_copy2.scale(a=10, unsafe=True)
        expected_norm2 = v_copy2.norm()
        assert np.allclose(expected_norm2, 10)

    def test_invalid_add(self):
        vector = Vector3Dimensional()
        does_not_work = [
            1.0,
            Point3Dimensional(),
            RotationMatrix(),
            Quaternion(),
            HomogeneousTransformationMatrix3Dimensional(),
            sm.FloatVariable(name="s"),
            Pose3Dimensional(),
        ]
        for other in does_not_work:
            with pytest.raises(TypeError):
                # noinspection PyTypeChecker
                vector + other

    def test_invalid_sub(self):
        vector = Vector3Dimensional()
        does_not_work = [
            1.0,
            Point3Dimensional(),
            RotationMatrix(),
            Quaternion(),
            HomogeneousTransformationMatrix3Dimensional(),
            sm.FloatVariable(name="s"),
            Pose3Dimensional(),
        ]
        for other in does_not_work:
            with pytest.raises(TypeError):
                # noinspection PyTypeChecker
                vector - other

    def test_invalid_multiplication(self):
        vector = Vector3Dimensional()
        does_not_work = [
            vector,
            Point3Dimensional(),
            RotationMatrix(),
            Quaternion(),
            HomogeneousTransformationMatrix3Dimensional(),
            Pose3Dimensional(),
        ]
        for other in does_not_work:
            with pytest.raises(TypeError):
                # noinspection PyTypeChecker
                vector * other

    def test_invalid_division(self):
        vector = Vector3Dimensional()
        does_not_work = [
            vector,
            Point3Dimensional(),
            RotationMatrix(),
            Quaternion(),
            HomogeneousTransformationMatrix3Dimensional(),
            Pose3Dimensional(),
        ]
        for other in does_not_work:
            with pytest.raises(TypeError):
                # noinspection PyTypeChecker
                vector / other

    def test_invalid_mat_mul(self):
        vector = Vector3Dimensional()
        does_not_work = [
            1.0,
            Point3Dimensional(),
            RotationMatrix(),
            Quaternion(),
            HomogeneousTransformationMatrix3Dimensional(),
            sm.FloatVariable(name="s"),
            Pose3Dimensional(),
        ]
        for other in does_not_work:
            with pytest.raises(TypeError):
                # noinspection PyTypeChecker
                vector @ other

    @pytest.mark.parametrize("v_data", points)
    def test_norm_property_based(self, *, v_data):
        v = Vector3Dimensional.from_iterable(data=v_data)
        actual = v.norm()

        expected = np.linalg.norm(v_data)

        assert np.allclose(actual, expected)

    def test_from_iterable_edge_cases(self):
        """
        Test edge cases for from_iterable class method.
        """
        # Test with different iterable types
        v1 = Vector3Dimensional.from_iterable(data=[1, 2, 3])
        assert v1[0] == 1 and v1[1] == 2 and v1[2] == 3 and v1[3] == 0

        v2 = Vector3Dimensional.from_iterable(data=(4, 5, 6))
        assert v2[0] == 4 and v2[1] == 5 and v2[2] == 6 and v2[3] == 0

        v3 = Vector3Dimensional.from_iterable(data=np.array([7, 8, 9]))
        assert v3[0] == 7 and v3[1] == 8 and v3[2] == 9 and v3[3] == 0

        # Test reference frame inheritance
        existing_vector = Vector3Dimensional(
            x=1, y=2, z=3
        )  # reference_frame=some_frame
        new_vector = Vector3Dimensional.from_iterable(data=existing_vector)
        assert new_vector.reference_frame == existing_vector.reference_frame

    def test_from_iterable_copies_a_symbolic_math_type_input(self):
        """
        `from_iterable` must not alias a SymbolicMathType input's casadi_sx: the result
        must own an independent container from the source.
        """
        source = Vector3Dimensional(x=1, y=2, z=3)
        result = Vector3Dimensional.from_iterable(data=source)
        assert result.casadi_sx is not source.casadi_sx

    def test_from_iterable_copies_a_raw_casadi_sx_input(self):
        """
        `from_iterable` must not alias a raw casadi_sx input: the result must own its
        own container rather than the one passed in.
        """
        source = Vector3Dimensional(x=1, y=2, z=3)
        result = Vector3Dimensional.from_iterable(data=source.casadi_sx)
        assert result.casadi_sx is not source.casadi_sx

    def test_compilation_and_execution(self):
        """
        Test that Vector3Dimensional operations compile and execute correctly.
        """
        v1 = Vector3Dimensional(
            x=sm.FloatVariable(name="x"),
            y=sm.FloatVariable(name="y"),
            z=sm.FloatVariable(name="z"),
        )
        v2 = Vector3Dimensional(x=1, y=2, z=3)

        # Test dot product compilation
        dot_expr = v1.dot(other=v2)
        compiled_dot = Vector3Dimensional(x=1, y=2, z=3).dot(
            other=Vector3Dimensional(x=1, y=2, z=3)
        )
        expected = 1 * 1 + 2 * 2 + 3 * 3  # = 14
        assert np.allclose(compiled_dot, expected)

        # Test cross product compilation
        cross_expr = v1.cross(other=v2)
        compiled_cross = Vector3Dimensional(x=2, y=3, z=4).cross(
            other=Vector3Dimensional(x=1, y=2, z=3)
        )
        expected_cross = np.cross([2, 3, 4], [1, 2, 3])
        assert np.allclose(compiled_cross[:3], expected_cross)

    def test_project_to_cone(self):
        v = Vector3Dimensional.X()
        projected_cone = v.project_to_cone(
            frame_V_cone_axis=Vector3Dimensional(x=1, y=1, z=0),
            cone_theta=np.pi / 4,
        )
        expected = np.array([1, 0, 0, 0])
        assert np.allclose(projected_cone, expected, atol=1e-10)


class TestTransformationMatrix:
    """
    Rigid transformations of 3D frames, and how values are re-expressed through them.
    """

    def test_json(self):
        """
        Test that the JSON serialization works correctly.
        """
        t = HomogeneousTransformationMatrix3Dimensional()
        t_json = t.to_json()
        t_copy = HomogeneousTransformationMatrix3Dimensional.from_json(data=t_json)
        assert np.allclose(t.to_np(), t_copy.to_np())

    def test_reference_frames(self):
        reference_frame = NamedFrame(name="muh")
        child_frame = NamedFrame(name="kikariki")
        reference_frame2 = NamedFrame(name="muh2")
        child_frame2 = NamedFrame(name="kikariki2")
        t1 = HomogeneousTransformationMatrix3Dimensional(
            reference_frame=reference_frame, child_frame=child_frame
        )
        t2 = HomogeneousTransformationMatrix3Dimensional(
            reference_frame=reference_frame2, child_frame=child_frame2
        )

        p = Point3Dimensional(reference_frame=reference_frame)
        v = Vector3Dimensional(reference_frame=reference_frame)
        r = RotationMatrix(reference_frame=reference_frame)

        assert t1.reference_frame == reference_frame
        assert t1.child_frame == child_frame

        t = HomogeneousTransformationMatrix3Dimensional.from_point_rotation_matrix(
            point=p, rotation_matrix=r
        )
        assert t.reference_frame == reference_frame
        assert t.child_frame is None

        with pytest.raises(SpatialTypesError):
            t = HomogeneousTransformationMatrix3Dimensional.from_point_rotation_matrix(
                point=Point3Dimensional(reference_frame=reference_frame2),
                rotation_matrix=r,
            )

        t = HomogeneousTransformationMatrix3Dimensional.from_point_rotation_matrix(
            point=p,
            rotation_matrix=r,
            reference_frame=reference_frame2,
            child_frame=child_frame2,
        )
        assert t.reference_frame == reference_frame2
        assert t.child_frame == child_frame2

        t = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            reference_frame=reference_frame, child_frame=child_frame
        )
        assert t.reference_frame == reference_frame
        assert t.child_frame == child_frame

        t = HomogeneousTransformationMatrix3Dimensional.from_xyz_quaternion(
            reference_frame=reference_frame, child_frame=child_frame
        )
        assert t.reference_frame == reference_frame
        assert t.child_frame == child_frame

        t = HomogeneousTransformationMatrix3Dimensional.from_xyz_axis_angle(
            reference_frame=reference_frame, child_frame=child_frame
        )
        assert t.reference_frame == reference_frame
        assert t.child_frame == child_frame

        child_T_child2 = HomogeneousTransformationMatrix3Dimensional(
            reference_frame=child_frame, child_frame=child_frame2
        )
        assert (t1 @ child_T_child2).reference_frame == reference_frame
        assert (t1 @ child_T_child2).child_frame == child_frame2
        with pytest.raises(ReferenceFrameMismatchError):
            t1 @ t2
        with pytest.raises(ReferenceFrameMismatchError):
            t2 @ t1
        assert t1.inverse().reference_frame == child_frame
        assert t1.inverse().child_frame == reference_frame
        assert t1.position.reference_frame == reference_frame
        assert t1.quaternion.reference_frame == reference_frame
        assert t1.rotation_matrix.reference_frame == reference_frame

        for value in [p, v, r]:
            with pytest.raises(ReferenceFrameMismatchError):
                t1 @ value
        for value_type in [
            Point3Dimensional,
            Vector3Dimensional,
            RotationMatrix,
        ]:
            in_child_frame = value_type(reference_frame=child_frame)
            assert (t1 @ in_child_frame).reference_frame == reference_frame

    def test_matmul_type_preservation(self):
        transform = HomogeneousTransformationMatrix3Dimensional()
        works = [
            Vector3Dimensional(x=1, y=1, z=1),
            transform,
            Pose3Dimensional(),
            Point3Dimensional(x=1, y=1, z=1),
            Quaternion(),
            AxisAngle(),
        ]
        # A 2D type is transformable, but multiplying a 4x4 by a 2- or 3-vector is not
        # an operation, so only its transform() answers -- not the operator.
        does_not_work = [
            sm.FloatVariable(name="s"),
            sm.Scalar(1),
            np.eye(4),
            Point2Dimensional(x=1, y=1),
            Pose2Dimensional.from_xy_yaw(x=1, y=1, yaw=1),
        ]

        for other in works:
            assert isinstance(transform @ other, type(other))
        assert type(transform @ RotationMatrix()) is RotationMatrix
        for other in does_not_work:
            with pytest.raises(UnsupportedOperationError):
                # noinspection PyTypeChecker
                transform @ other

    # %% re-expressing a spatial type in another frame

    @staticmethod
    def _transformation() -> HomogeneousTransformationMatrix3Dimensional:
        """
        A transformation that shifts and rotates about all three axes.
        """
        return HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1, y=2, z=3, roll=0.3, pitch=-0.2, yaw=0.5
        )

    def test_transforming_a_quaternion_composes_the_rotations(self):
        """
        Composing a rotation onto a quaternion is the Hamilton product, so that is what
        the operator means.
        """
        transformation = self._transformation()
        quaternion = Quaternion.from_rpy(roll=0.1, pitch=0.2, yaw=0.3)

        composed = transformation @ quaternion

        assert isinstance(composed, Quaternion)
        np.testing.assert_allclose(
            composed.to_np(),
            transformation.quaternion.multiply(q=quaternion).to_np(),
            atol=1e-12,
        )

    def test_a_quaternion_transforms_the_way_the_operator_multiplies(self):
        """
        The frame change and the algebraic product are written for different reasons but
        must not drift apart.
        """
        transformation = self._transformation()
        quaternion = Quaternion.from_rpy(roll=0.1, pitch=0.2, yaw=0.3)

        np.testing.assert_allclose(
            quaternion.transform(target_frame_T_reference_frame=transformation).to_np(),
            (transformation @ quaternion).to_np(),
            atol=1e-12,
        )

    @pytest.mark.parametrize(
        "planar_value",
        [
            Vector2Dimensional(x=1, y=2),
            Point2Dimensional(x=1, y=2),
            Pose2Dimensional.from_xy_yaw(x=1, y=2, yaw=0.4),
            HomogeneousTransformationMatrix2Dimensional.from_xy_yaw(x=1, y=2, yaw=0.4),
        ],
    )
    def test_transforming_a_planar_value_within_its_plane_is_the_planar_change(
        self, *, planar_value
    ):
        """
        Between frames on one plane, re-expressing a planar value or change is the SE(2)
        change.
        """
        transformation = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=0.5, y=-1, yaw=0.3
        )

        transformed = planar_value.transform(
            target_frame_T_reference_frame=transformation
        )

        assert type(transformed) is type(planar_value)
        np.testing.assert_allclose(
            transformed.to_np(),
            (
                HomogeneousTransformationMatrix2Dimensional.from_transformation(
                    transformation=transformation,
                )
                @ planar_value
            ).to_np(),
            atol=1e-12,
        )

    @pytest.mark.parametrize(
        "planar_value",
        [
            Vector2Dimensional(x=1, y=2),
            Point2Dimensional(x=1, y=2),
            Pose2Dimensional.from_xy_yaw(x=1, y=2, yaw=0.4),
            HomogeneousTransformationMatrix2Dimensional.from_xy_yaw(x=1, y=2, yaw=0.4),
        ],
    )
    @pytest.mark.parametrize(
        "transformation",
        [
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(z=1),
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(roll=0.2),
        ],
        ids=["parallel plane", "tilted plane"],
    )
    def test_transforming_a_planar_value_onto_another_plane_raises(
        self, *, planar_value, transformation
    ):
        """
        A value on a parallel plane is another point, so moving it there is a
        projection, never a change of its coordinates.
        """
        with pytest.raises(FramesOnDifferentPlanesError):
            planar_value.transform(target_frame_T_reference_frame=transformation)

    @pytest.mark.parametrize("x", numbers)
    @pytest.mark.parametrize("y", numbers)
    @pytest.mark.parametrize("z", numbers)
    def test_translation3(self, *, x, y, z):
        r1 = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=x, y=y, z=z)
        r2 = np.identity(4)
        r2[0, 3] = x
        r2[1, 3] = y
        r2[2, 3] = z
        assert np.allclose(r1, r2)

    def test_dot(self):
        x = sm.FloatVariable(name="x")
        m1 = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1, y=2, z=3, roll=0.1, pitch=0.2, yaw=0.3
        )
        m2 = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=x)
        actual = m1.dot(other=m2).substitute(old_variables=[x], new_variables=[0.5])
        expected = (
            m1.to_np()
            @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=0.5).to_np()
        )
        assert np.allclose(actual.to_np(), expected)

    def test_wrong_dimensions(self):
        data = np.eye(2)
        with pytest.raises(WrongDimensionsError):
            HomogeneousTransformationMatrix3Dimensional(data=data)

    def test_frame3_axis_angle(self):
        x, y, z, angle = 1, 2, 3, 0.1
        axis = np.array([0, 1, 0])
        r2 = rotation_matrix_from_axis_angle(np.array(axis), angle)
        r2[0, 3] = x
        r2[1, 3] = y
        r2[2, 3] = z
        r = HomogeneousTransformationMatrix3Dimensional.from_point_rotation_matrix(
            point=Point3Dimensional(x, y, z),
            rotation_matrix=RotationMatrix.from_axis_angle(
                axis_angle=AxisAngle(Vector3Dimensional.from_iterable(data=axis), angle)
            ),
        )
        assert np.allclose(r, r2)

    def test_frame3_rpy(self):
        x, y, z, roll, pitch, yaw = 1, 2, 3, 0.1, 0.2, 0.3
        r2 = rotation_matrix_from_rpy(roll, pitch, yaw)
        r2[0, 3] = x
        r2[1, 3] = y
        r2[2, 3] = z
        assert np.allclose(
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=x, y=y, z=z, roll=roll, pitch=pitch, yaw=yaw
            ),
            r2,
        )

    def test_frame3_quaternion(self):
        x, y, z, qx, qy, qz, qw = 1, 2, 3, 1, 0, 0, 0
        r2 = rotation_matrix_from_quaternion(qx, qy, qz, qw)
        r2[0, 3] = x
        r2[1, 3] = y
        r2[2, 3] = z
        r = HomogeneousTransformationMatrix3Dimensional.from_xyz_quaternion(
            pos_x=x, pos_y=y, pos_z=z, quat_x=qx, quat_y=qy, quat_z=qz, quat_w=qw
        )
        assert np.allclose(r, r2)

    def test_inverse_frame(self):
        t = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1, y=2, z=3, roll=0.1, pitch=0.2, yaw=0.3
        )
        actual = HomogeneousTransformationMatrix3Dimensional(data=t).inverse()
        expected = np.linalg.inv(t.to_np())
        assert np.allclose(actual, expected, atol=1.0e-4, rtol=1.0e-4)

    def test_pos_of(self):
        x, y, z, qx, qy, qz, qw = 1, 2, 3, 1, 0, 0, 0
        r1 = HomogeneousTransformationMatrix3Dimensional.from_point_rotation_matrix(
            point=Point3Dimensional(x, y, z),
            rotation_matrix=RotationMatrix.from_quaternion(
                quaternion=Quaternion(qx, qy, qz, qw)
            ),
        ).position
        r2 = [x, y, z, 1]
        for i, e in enumerate(r2):
            assert np.allclose(r1[i], e)

    def test_rot_of(self):
        x, y, z, qx, qy, qz, qw = 1, 2, 3, 1, 0, 0, 0
        r1 = HomogeneousTransformationMatrix3Dimensional.from_xyz_quaternion(
            pos_x=x, pos_y=y, pos_z=z, quat_x=qx, quat_y=qy, quat_z=qz, quat_w=qw
        ).rotation_matrix
        r2 = rotation_matrix_from_quaternion(qx, qy, qz, qw)
        assert np.allclose(r1, r2)

    def test_rot_of2(self):
        """
        Test to make sure the function doesn't alter the original.
        """
        f = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=1, y=2, z=3)
        r = f.rotation_matrix
        assert f[0, 3] == 1
        assert f[1, 3] == 2
        assert f[2, 3] == 3
        assert r[0, 0] == 1
        assert r[1, 1] == 1
        assert r[2, 2] == 1

    def test_initialization(self):
        """
        Test various ways to initialize TransformationMatrix.
        """
        # Default initialization (identity)
        t_identity = HomogeneousTransformationMatrix3Dimensional()
        assert isinstance(t_identity, HomogeneousTransformationMatrix3Dimensional)
        identity_np = t_identity
        expected_identity = np.eye(4)
        assert np.allclose(identity_np, expected_identity)

        # From RotationMatrix
        r = RotationMatrix.from_rpy(roll=0.1, pitch=0.2, yaw=0.3)
        t_from_r = HomogeneousTransformationMatrix3Dimensional(r)
        assert isinstance(t_from_r, HomogeneousTransformationMatrix3Dimensional)
        # Should preserve rotation, zero translation
        assert t_from_r[0, 3] == 0
        assert t_from_r[1, 3] == 0
        assert t_from_r[2, 3] == 0

        # From another TransformationMatrix
        t_copy = HomogeneousTransformationMatrix3Dimensional(t_from_r)
        assert isinstance(t_copy, HomogeneousTransformationMatrix3Dimensional)
        assert np.allclose(t_copy, t_from_r)

        # From numpy array
        transform_data = np.eye(4)
        transform_data[:3, 3] = [1, 2, 3]  # Add translation
        t_from_np = HomogeneousTransformationMatrix3Dimensional(data=transform_data)
        assert isinstance(t_from_np, HomogeneousTransformationMatrix3Dimensional)

    def test_sanity_check(self):
        """
        Test that sanity check enforces proper transformation matrix structure.
        """
        # Valid 4x4 matrix should pass
        valid_matrix = np.eye(4)
        valid_matrix[:3, 3] = [1, 2, 3]
        t = HomogeneousTransformationMatrix3Dimensional(data=valid_matrix)

        # Check that bottom row is enforced to [0, 0, 0, 1]
        assert t[3, 0] == 0
        assert t[3, 1] == 0
        assert t[3, 2] == 0
        assert t[3, 3] == 1

        # Invalid shape should raise ValueError
        with pytest.raises(WrongDimensionsError):
            HomogeneousTransformationMatrix3Dimensional(
                data=np.eye(3)
            )  # 3x3 instead of 4x4

        with pytest.raises(WrongDimensionsError):
            HomogeneousTransformationMatrix3Dimensional(
                data=np.ones((2, 5))
            )  # Wrong dimensions

    def test_properties(self):
        """
        Test x, y, z property getters.
        """
        t = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1, y=2, z=3, roll=0.1, pitch=0.2, yaw=0.3
        )

        # Test getters
        assert t.x.to_np() == 1
        assert t.y.to_np() == 2
        assert t.z.to_np() == 3

        # Bottom row should remain unchanged
        assert t[3, 3] == 1

    def test_from_point_rotation(self):
        """
        Test construction from point and rotation matrix.
        """
        p = Point3Dimensional(x=1, y=2, z=3)
        r = RotationMatrix.from_rpy(roll=0.1, pitch=0.2, yaw=0.3)

        # From both point and rotation
        t1 = HomogeneousTransformationMatrix3Dimensional.from_point_rotation_matrix(
            point=p, rotation_matrix=r
        )
        assert isinstance(t1, HomogeneousTransformationMatrix3Dimensional)
        assert np.allclose(t1.x, 1)
        assert np.allclose(t1.y, 2)
        assert np.allclose(t1.z, 3)

        # From point only (identity rotation)
        t2 = HomogeneousTransformationMatrix3Dimensional.from_point_rotation_matrix(
            point=p
        )
        rotation_part = t2[:3, :3]
        assert np.allclose(rotation_part, np.eye(3))
        assert np.allclose(t2.x, 1)

        # From rotation only (zero translation)
        t3 = HomogeneousTransformationMatrix3Dimensional.from_point_rotation_matrix(
            rotation_matrix=r
        )
        assert np.allclose(t3.x, 0)
        assert np.allclose(t3.y, 0)
        assert np.allclose(t3.z, 0)

    def test_from_xyz_quat(self):
        """
        Test construction from position and quaternion.
        """
        t = HomogeneousTransformationMatrix3Dimensional.from_xyz_quaternion(
            pos_x=1,
            pos_y=2,
            pos_z=3,
            quat_w=1,
            quat_x=0,
            quat_y=0,
            quat_z=0,  # Identity quaternion
        )

        assert isinstance(t, HomogeneousTransformationMatrix3Dimensional)
        assert t.x.to_np() == 1
        assert t.y.to_np() == 2
        assert t.z.to_np() == 3

        # Should have identity rotation
        rotation_part = t[:3, :3]
        assert np.allclose(rotation_part, np.eye(3))

    def test_composition(self):
        """
        Test composition of multiple transformations.
        """
        # Translation only
        t1 = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1, y=0, z=0
        )  # Translate in X
        t2 = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=0, y=1, z=0
        )  # Translate in Y

        # Compose transformations
        combined = t2 @ t1
        assert isinstance(combined, HomogeneousTransformationMatrix3Dimensional)

        # Apply to origin point
        origin = Point3Dimensional(x=0, y=0, z=0)
        result = combined @ origin
        assert isinstance(result, Point3Dimensional)
        # Should be at (1, 1, 0) after both translations
        assert np.allclose(result.x, 1)
        assert np.allclose(result.y, 1)
        assert np.allclose(result.z, 0)

    def test_point_transformation(self):
        """
        Test transformation of points.
        """
        # Create a transformation: translate by (1,2,3) and rotate by 90° around Z
        t = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1, y=2, z=3, roll=0, pitch=0, yaw=np.pi / 2
        )

        # Transform a point
        p = Point3Dimensional(x=1, y=0, z=0)
        transformed = t @ p

        assert isinstance(transformed, Point3Dimensional)
        assert transformed[3] == 1  # Homogeneous coordinate preserved

        # Expected: rotation transforms (1,0,0) to (0,1,0), then translation adds (1,2,3)
        expected_x = 0 + 1  # 1 (translation)
        expected_y = 1 + 2  # 3 (rotated + translation)
        expected_z = 0 + 3  # 3 (translation)

        assert np.allclose(transformed.x, expected_x, atol=1e-10)
        assert np.allclose(transformed.y, expected_y, atol=1e-10)
        assert np.allclose(transformed.z, expected_z, atol=1e-10)

    def test_vector_transformation(self):
        """
        Test transformation of vectors (no translation effect)
        """
        # Create transformation with both rotation and translation
        t = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1, y=2, z=3, roll=0, pitch=0, yaw=np.pi / 2
        )

        # Transform a vector
        v = Vector3Dimensional(x=1, y=0, z=0)
        transformed = t @ v

        assert isinstance(transformed, Vector3Dimensional)
        assert transformed[3] == 0  # Vector homogeneous coordinate

        # Only rotation should affect vectors, not translation
        # 90° rotation around Z: (1,0,0) -> (0,1,0)
        assert np.allclose(transformed.x, 0, atol=1e-10)
        assert np.allclose(transformed.y, 1, atol=1e-10)
        assert np.allclose(transformed.z, 0, atol=1e-10)

    def test_inverse(self):
        """
        Test matrix inversion.
        """
        t = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1, y=2, z=3, roll=0.1, pitch=0.2, yaw=0.3
        )
        t_inv = t.inverse()

        assert isinstance(t_inv, HomogeneousTransformationMatrix3Dimensional)

        # Test that T @ T^(-1) = I
        identity_check = t @ t_inv
        identity = HomogeneousTransformationMatrix3Dimensional()
        assert np.allclose(identity_check, identity, atol=1e-10)

        # Test that T^(-1) @ T = I
        identity_check2 = t_inv @ t
        assert np.allclose(identity_check2, identity, atol=1e-10)

        # Test frame swapping
        if hasattr(t, "reference_frame") and hasattr(t, "child_frame"):
            assert t_inv.reference_frame == t.child_frame
            assert t_inv.child_frame == t.reference_frame

    def test_extraction_methods(self):
        """
        Test methods for extracting components.
        """
        t = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1, y=2, z=3, roll=0.1, pitch=0.2, yaw=0.3
        )

        # Extract position
        position = t.position
        assert isinstance(position, Point3Dimensional)
        assert position.x.to_np() == 1
        assert position.y.to_np() == 2
        assert position.z.to_np() == 3
        assert position[3] == 1

        # Extract rotation
        rotation = t.rotation_matrix
        assert isinstance(rotation, RotationMatrix)
        # Should have zero translation
        assert rotation[0, 3] == 0
        assert rotation[1, 3] == 0
        assert rotation[2, 3] == 0

        # Extract quaternion
        quaternion = t.quaternion
        assert isinstance(quaternion, Quaternion)

    def test_frame_properties(self):
        """
        Test reference frame and child frame properties.
        """
        t = HomogeneousTransformationMatrix3Dimensional()

        # Initially should be None
        assert t.reference_frame is None
        assert t.child_frame is None

        # Test frame preservation in operations
        t1 = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1, y=2, z=3, roll=0.1, pitch=0.2, yaw=0.3
        )
        t2 = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=4, y=5, z=6, roll=0.4, pitch=0.5, yaw=0.6
        )

        result = t1 @ t2
        # Frame handling depends on implementation
        assert hasattr(result, "reference_frame")
        assert hasattr(result, "child_frame")

    def test_pure_translation(self):
        x, y, z = 1, 2, 3
        t = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=x, y=y, z=z)

        # Should have identity rotation
        rotation_part = t[:3, :3]
        assert np.allclose(rotation_part, np.eye(3))

        # Should have correct translation
        assert np.allclose(t.x, x)
        assert np.allclose(t.y, y)
        assert np.allclose(t.z, z)

        # Bottom row should be [0, 0, 0, 1]
        assert t[3, 0] == 0
        assert t[3, 1] == 0
        assert t[3, 2] == 0
        assert t[3, 3] == 1

    def test_symbolic_operations(self):
        """
        Test operations with symbolic expressions.
        """
        x_sym = sm.FloatVariable(name="x")
        y_sym = sm.FloatVariable(name="y")
        angle_sym = sm.FloatVariable(name="theta")

        # Create symbolic transformation
        t_sym = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=x_sym, y=y_sym, z=0, roll=0, pitch=0, yaw=angle_sym
        )

        # Should be able to compose with other transformations
        t_numeric = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1, y=1, z=1
        )
        result = t_sym @ t_numeric

        assert isinstance(result, HomogeneousTransformationMatrix3Dimensional)

        # Should contain the variables
        variables = result.free_variables()
        variable_names = [s.name for s in variables if hasattr(s, "name")]
        assert "x" in variable_names
        assert "y" in variable_names
        assert "theta" in variable_names

    def test_compilation(self):
        """
        Test compilation and execution of transformation matrices.
        """
        # Test symbolic transformation compilation
        compiled_transform = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1, y=2, z=3, roll=0.1, pitch=0.2, yaw=0.3
        )

        # Should be a valid 4x4 transformation matrix
        assert compiled_transform.shape == (4, 4)
        assert np.allclose(compiled_transform[3, 3], 1)
        assert np.allclose(compiled_transform[3, 0], 0)
        assert np.allclose(compiled_transform[3, 1], 0)
        assert np.allclose(compiled_transform[3, 2], 0)

    def test_deepcopy(self):
        """
        Test deep copy functionality.
        """
        t = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1, y=2, z=3, roll=0.1, pitch=0.2, yaw=0.3
        )

        from copy import deepcopy

        t_copy = deepcopy(t)

        assert isinstance(t_copy, HomogeneousTransformationMatrix3Dimensional)
        assert np.allclose(t, t_copy)

        # Frames should be preserved but not deep copied (reference equality)
        assert t_copy.reference_frame == t.reference_frame
        assert t_copy.child_frame == t.child_frame

    def test_deepcopy_of_default_constructed_matrix(self):
        """
        The identity shortcut in the constructor still yields a copyable matrix.
        """
        transform = HomogeneousTransformationMatrix3Dimensional()

        transform_copy = deepcopy(transform)

        assert isinstance(transform_copy, HomogeneousTransformationMatrix3Dimensional)
        np.testing.assert_array_equal(transform_copy.to_np(), transform.to_np())

    def test_deepcopy_of_symbolic_matrix_keeps_free_variables(self):
        """
        A copied symbolic matrix keeps reporting the variables of its original.
        """
        transform = HomogeneousTransformationMatrix3Dimensional.create_with_variables(
            name="joint"
        )

        transform_copy = deepcopy(transform)

        assert [variable.name for variable in transform_copy.free_variables()] == [
            variable.name for variable in transform.free_variables()
        ]

    def test_pose_of_symbolic_matrix_keeps_its_free_variables(self):
        """
        The pose of a symbolic matrix keeps reporting the matrix's variables once
        nothing else holds the matrix.
        """
        transform = HomogeneousTransformationMatrix3Dimensional.create_with_variables(
            name="goal"
        )
        expected = [variable.name for variable in transform.free_variables()]
        pose = transform.pose
        del transform
        gc.collect()

        assert [variable.name for variable in pose.free_variables()] == expected

    def test_robot_kinematics(self):
        """
        Test transformation matrices in typical robotics scenarios.
        """
        # Forward kinematics chain: base -> link1 -> link2 -> end_effector
        base_T_link1 = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=0, y=0, z=1, roll=0, pitch=0, yaw=np.pi / 4
        )  # Lift and rotate
        link1_T_link2 = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1, y=0, z=0, roll=0, pitch=np.pi / 2, yaw=0
        )  # Extend and bend
        link2_T_ee = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=0.5, y=0, z=0
        )  # End effector offset

        # Forward kinematics
        base_T_ee = base_T_link1 @ link1_T_link2 @ link2_T_ee
        assert isinstance(base_T_ee, HomogeneousTransformationMatrix3Dimensional)

        # Test that inverse kinematics works
        ee_T_base = base_T_ee.inverse()
        identity_check = base_T_ee @ ee_T_base
        identity = HomogeneousTransformationMatrix3Dimensional()
        assert np.allclose(identity_check, identity, atol=1e-10)

    def test_coordinate_transformations(self):
        """
        Test coordinate frame transformations.
        """
        # Transform from world to robot base
        world_T_robot = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=2, y=3, z=0, roll=0, pitch=0, yaw=np.pi / 2
        )

        # Point in world coordinates
        world_point = Point3Dimensional(x=1, y=0, z=1)

        # Transform to robot coordinates
        robot_point = world_T_robot.inverse() @ world_point
        assert isinstance(robot_point, Point3Dimensional)

        # Transform back to world coordinates
        world_point_back = world_T_robot @ robot_point
        assert isinstance(world_point_back, Point3Dimensional)

        # Should get original point back
        assert np.allclose(world_point, world_point_back, atol=1e-10)

    def test_edge_cases(self):
        """
        Test edge cases and boundary conditions.
        """
        # Identity transformation
        t_identity = HomogeneousTransformationMatrix3Dimensional()
        point = Point3Dimensional(x=1, y=2, z=3)
        transformed = t_identity @ point
        assert np.allclose(point, transformed)

        # Zero translation, identity rotation
        t_zero = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=0, y=0, z=0, roll=0, pitch=0, yaw=0
        )
        assert np.allclose(t_zero, t_identity)

        # Large translation values
        t_large = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1e6, y=-1e6, z=1e6
        )
        assert t_large.x.to_np() == 1e6
        assert t_large.y.to_np() == -1e6
        assert t_large.z.to_np() == 1e6

        # Small rotation angles (numerical stability)
        t_small = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=0, y=0, z=0, roll=1e-8, pitch=1e-8, yaw=1e-8
        )
        rotation_part = t_small[:3, :3]
        assert np.allclose(rotation_part, np.eye(3), atol=1e-7)

    @pytest.mark.parametrize("q", quaternions)
    def test_quaternion_consistency(self, *, q):
        t = HomogeneousTransformationMatrix3Dimensional.from_xyz_quaternion(
            pos_x=1,
            pos_y=2,
            pos_z=3,
            quat_w=q[3],
            quat_x=q[0],
            quat_y=q[1],
            quat_z=q[2],
        )

        q_extracted = t.quaternion

        t_roundtrip = HomogeneousTransformationMatrix3Dimensional.from_xyz_quaternion(
            pos_x=1,
            pos_y=2,
            pos_z=3,
            quat_w=q_extracted[3],
            quat_x=q_extracted[0],
            quat_y=q_extracted[1],
            quat_z=q_extracted[2],
        )

        assert np.allclose(t, t_roundtrip, atol=1e-10)

    def test_homogeneous_properties(self):
        t = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1, y=2, z=3, roll=0.1, pitch=0.2, yaw=0.3
        )

        point = Point3Dimensional(x=4, y=5, z=6)
        transformed_point = t @ point
        assert transformed_point[3] == 1

        vector = Vector3Dimensional(x=1, y=1, z=1)
        transformed_vector = t @ vector
        assert transformed_vector[3] == 0

        transform_np = t.to_np()
        assert transform_np[3, 0] == 0
        assert transform_np[3, 1] == 0
        assert transform_np[3, 2] == 0
        assert transform_np[3, 3] == 1


class TestQuaternion:
    """
    Quaternions, their arithmetic and their conversion into other rotation
    representations.
    """

    def test_from_iterable_copies_a_symbolic_math_type_input(self):
        """
        `from_iterable` must not alias a SymbolicMathType input's casadi_sx: the result
        must own an independent container from the source.
        """
        source = Quaternion(x=0, y=0, z=0, w=1)
        result = Quaternion.from_iterable(data=source)
        assert result.casadi_sx is not source.casadi_sx

    def test_from_iterable_copies_a_raw_casadi_sx_input(self):
        """
        `from_iterable` must not alias a raw casadi_sx input: the result must own its
        own container rather than the one passed in.
        """
        source = Quaternion(x=0, y=0, z=0, w=1)
        result = Quaternion.from_iterable(data=source.casadi_sx)
        assert result.casadi_sx is not source.casadi_sx

    @pytest.mark.parametrize("q1", quaternions)
    @pytest.mark.parametrize("q2", quaternions)
    @pytest.mark.parametrize("t", numbers)
    def test_slerp(self, *, q1, q2, t):
        """
        Spherical linear interpolation between two quaternions matches the reference
        implementation.
        """
        r1 = Quaternion.from_iterable(data=q1).slerp(
            other=Quaternion.from_iterable(data=q2), t=t
        )
        r2 = quaternion_slerp(q1, q2, t)
        assert_same_orientation(r1, r2)

    @pytest.mark.parametrize("axis", unit_vectors3)
    @pytest.mark.parametrize("angle", numbers)
    def test_quaternion_from_axis_angle1(self, *, axis, angle):
        actual = Quaternion.from_axis_angle(
            axis_angle=AxisAngle(Vector3Dimensional.from_iterable(data=axis), angle)
        )
        expected = quaternion_from_axis_angle(axis, angle)
        assert np.allclose(actual, expected)

    @pytest.mark.parametrize("q", quaternions)
    @pytest.mark.parametrize("p", quaternions)
    def test_quaternion_multiply(self, *, q, p):
        """
        The product of two quaternions matches the reference implementation.
        """
        q_expr = Quaternion.from_iterable(data=q)
        p_expr = Quaternion.from_iterable(data=p)
        actual = q_expr.multiply(q=p_expr)
        expected = quaternion_multiply(q, p)
        assert_same_orientation(actual, expected)

    @pytest.mark.parametrize("q", quaternions)
    def test_quaternion_conjugate(self, *, q):
        """
        The conjugate of a quaternion matches the reference implementation.
        """
        actual = Quaternion.from_iterable(data=q).conjugate()
        expected = quaternion_conjugate(q)
        assert_same_orientation(actual, expected)

    @pytest.mark.parametrize("q1", quaternions)
    @pytest.mark.parametrize("q2", quaternions)
    def test_quaternion_diff(self, *, q1, q2):
        """
        The rotation from one quaternion to another matches the reference
        implementation.
        """
        q1_expr = Quaternion.from_iterable(data=q1)
        q2_expr = Quaternion.from_iterable(data=q2)
        actual = q1_expr.diff(q=q2_expr)
        expected = quaternion_multiply(quaternion_conjugate(q1), q2)
        assert_same_orientation(actual, expected)

    @pytest.mark.parametrize("q", quaternions)
    def test_axis_angle_from_quaternion(self, *, q):
        """
        The axis-angle pair of a quaternion is the one of the reference implementation.
        """
        axis2, angle2 = axis_angle_from_quaternion(*q)
        axis = Quaternion.from_iterable(data=q).axis_angle.axis
        angle = Quaternion.from_iterable(data=q).axis_angle.angle
        assert_same_axis_angle(angle, axis[:3], angle2, axis2)
        assert axis[-1] == 0

    def test_axis_angle_from_quaternion2(self):
        """
        A quaternion whose norm is a hair above one still yields the axis-angle pair of
        the reference implementation.
        """
        q = (0, 0, 0, 1.0000001)
        axis2, angle2 = axis_angle_from_quaternion(*q)
        axis = Quaternion.from_iterable(data=q).axis_angle.axis
        angle = Quaternion.from_iterable(data=q).axis_angle.angle
        assert_same_axis_angle(angle, axis[:3], angle2, axis2)
        assert axis[-1] == 0

    @pytest.mark.parametrize("roll", numbers)
    @pytest.mark.parametrize("pitch", numbers)
    @pytest.mark.parametrize("yaw", numbers)
    def test_quaternion_from_rpy(self, *, roll, pitch, yaw):
        """
        A quaternion built from roll, pitch and yaw matches the reference
        implementation.
        """
        q = Quaternion.from_rpy(roll=roll, pitch=pitch, yaw=yaw)
        q2 = quaternion_from_rpy(roll, pitch, yaw)
        assert_same_orientation(q, q2)

    @pytest.mark.parametrize("q", quaternions)
    def test_quaternion_from_matrix(self, *, q):
        """
        A quaternion built from a rotation matrix matches the reference implementation.
        """
        matrix = rotation_matrix_from_quaternion(*q)
        q2 = quaternion_from_rotation_matrix(matrix)
        q1_2 = Quaternion.from_rotation_matrix(
            rotation_matrix=RotationMatrix(data=matrix)
        )
        assert_same_orientation(q2, q1_2)

    @pytest.mark.parametrize("q1", quaternions)
    @pytest.mark.parametrize("q2", quaternions)
    def test_dot(self, *, q1, q2):
        result = Quaternion.from_iterable(data=q1).dot(
            other=Quaternion.from_iterable(data=q2)
        )
        q1 = np.array(q1)
        q2 = np.array(q2)
        expected = np.dot(q1.T, q2)
        assert np.allclose(result, expected)

    @pytest.mark.parametrize("q1", quaternions)
    @pytest.mark.parametrize("q2", quaternions)
    def test_rotational_distance_matches_the_rotation_matrices(self, *, q1, q2):
        """
        Two orientations are the same angle apart however they are described.
        """
        actual = Quaternion.from_iterable(data=q1).rotational_distance(
            other=Quaternion.from_iterable(data=q2)
        )
        expected = RotationMatrix(
            data=rotation_matrix_from_quaternion(*q1)
        ).rotational_distance(
            other=RotationMatrix(data=rotation_matrix_from_quaternion(*q2))
        )
        assert np.allclose(
            shortest_angular_distance(actual.to_np()[0], expected.to_np()[0]), 0
        )

    @pytest.mark.parametrize("q", quaternions)
    def test_rotational_distance_of_the_two_quaternions_of_one_rotation(self, *, q):
        """
        A quaternion and its negation describe the same rotation, so there is no angle
        between them.
        """
        quaternion = Quaternion.from_iterable(data=q)
        assert np.allclose(quaternion.rotational_distance(other=-quaternion).to_np(), 0)
        assert np.allclose(quaternion.rotational_distance(other=quaternion).to_np(), 0)


def test_underspecification_of_vector():
    q = a(Vector3Dimensional)(x=1, y=2, z=3)
    q = q.where(q.x > 0)
    v1 = q.construct_instance()
    assert v1.x == 1
    assert v1.y == 2
    assert v1.z == 3


def test_underspecification_of_transformation():
    q = a(HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy)(x=1)
    q = q.where(q.x > 0)
    t1 = q.construct_instance()
    assert t1.x == 1


# %% normalisation of the constant entries


class TestConstantEntriesAreNormalised:
    """
    The types whose matrices carry fixed entries repair those entries on construction,
    rather than trusting the data they are handed.
    """

    @staticmethod
    def _matrix_with_wrong_constant_entries() -> np.ndarray:
        data = np.eye(4)
        data[3, :] = [7.0, 7.0, 7.0, 7.0]
        data[:3, 3] = [5.0, 5.0, 5.0]
        return data

    def test_transformation_matrix_repairs_its_bottom_row(self):
        matrix = HomogeneousTransformationMatrix3Dimensional(
            data=self._matrix_with_wrong_constant_entries()
        )
        np.testing.assert_array_equal(matrix.to_np()[3, :], [0.0, 0.0, 0.0, 1.0])

    def test_transformation_matrix_keeps_its_translation(self):
        matrix = HomogeneousTransformationMatrix3Dimensional(
            data=self._matrix_with_wrong_constant_entries()
        )
        np.testing.assert_array_equal(matrix.to_np()[:3, 3], [5.0, 5.0, 5.0])

    def test_pose_repairs_its_bottom_row(self):
        pose = Pose3Dimensional.from_casadi_sx(
            casadi_sx=sm.to_sx(self._matrix_with_wrong_constant_entries())
        )
        np.testing.assert_array_equal(pose.to_np()[3, :], [0.0, 0.0, 0.0, 1.0])

    def test_rotation_matrix_repairs_its_bottom_row(self):
        rotation = RotationMatrix.from_casadi_sx(
            casadi_sx=sm.to_sx(self._matrix_with_wrong_constant_entries())
        )
        np.testing.assert_array_equal(rotation.to_np()[3, :], [0.0, 0.0, 0.0, 1.0])

    def test_rotation_matrix_drops_any_translation(self):
        rotation = RotationMatrix.from_casadi_sx(
            casadi_sx=sm.to_sx(self._matrix_with_wrong_constant_entries())
        )
        np.testing.assert_array_equal(rotation.to_np()[:3, 3], [0.0, 0.0, 0.0])


# %% the reference frame every spatial type inherits


class TestTheReferenceFrameIsInheritedAsAField:
    """
    ``SymbolicSpatialType`` declares the reference frame once, and only a dataclass
    turns that declaration into a field of the types inheriting it.

    Where it stays a plain class attribute, whoever reads it off the class finds the
    declaration itself instead of a frame.
    """

    spatial_types = [
        Point3Dimensional,
        Vector3Dimensional,
        RotationMatrix,
        Quaternion,
        HomogeneousTransformationMatrix3Dimensional,
        Pose3Dimensional,
    ]

    @pytest.mark.parametrize("spatial_type", spatial_types)
    def test_a_spatial_type_inherits_what_spatial_type_declares(self, *, spatial_type):
        """
        Every field of ``SymbolicSpatialType`` is a field of the type inheriting from
        it.
        """
        declared = {
            declaration.name for declaration in dataclasses.fields(SymbolicSpatialType)
        }
        inherited = {
            declaration.name for declaration in dataclasses.fields(spatial_type)
        }
        assert declared <= inherited
