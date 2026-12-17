"""
Tests for the frames MuJoCo renders of the cameras of a world, which hold what the ray
tracer's frames hold.
"""

from __future__ import annotations

# %% imports

from dataclasses import dataclass

import mujoco
import numpy
import pytest
from typing_extensions import Any, Iterator

from krrood_image.color import NamedColor
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Vector3Dimensional,
)
from physics_simulators.base_simulator import SimulatorState
from physics_simulators.mujoco_simulator import MujocoEnvironmentVariable
from semantic_digital_twin.adapters import mujoco_camera_rendering
from semantic_digital_twin.adapters.exceptions import (
    OffscreenRenderingUnavailableError,
)
from semantic_digital_twin.adapters.mujoco_camera_rendering import (
    MujocoCameraLighting,
    MujocoCameraRenderer,
)
from semantic_digital_twin.adapters.multi_sim import MujocoSim
from semantic_digital_twin.datastructures.camera_model import (
    CameraModel,
    CameraRange,
)
from semantic_digital_twin.datastructures.camera_rendering import RenderedRGBDFrame
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.pr2 import PR2, PR2Joint
from semantic_digital_twin.robots.robot_parts import Camera
from semantic_digital_twin.spatial_computations.exceptions import (
    UnsupportedCameraProjection,
)
from semantic_digital_twin.spatial_computations.raytracer import RayTracer
from semantic_digital_twin.specifications.connections import (
    Connection6DoFSpecification,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
    RegionSpecification,
)
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    Connection6DoF,
    ScrewAxisConnection,
)
from semantic_digital_twin.world_description.geometry import Scale
from semantic_digital_twin.world_description.world_entity import Body

from ...pytest_environment import runs_in_continuous_integration
from .conftest import (
    DISTORTED_CAMERA,
    OFF_CENTER_CAMERA,
    SMALL_CAMERA,
    CameraFacingABox,
    add_camera,
)

pytestmark = pytest.mark.skipif(
    not runs_in_continuous_integration(), reason="MuJoCo tests only run in CI"
)

# %% scenes and their renderer


@pytest.fixture
def camera_model() -> CameraModel:
    """
    The projection of the camera of a scene, unless a test states another: off-center
    with unequal focal lengths, so a frame that is turned, scaled or shifted shows.
    """
    return OFF_CENTER_CAMERA


@dataclass(kw_only=True)
class CameraOnAHinge:
    """
    A camera on an arm that a hinge turns about the vertical, facing an orange cube that
    floats freely behind a region.
    """

    camera: Camera
    """
    The camera, one meter above the hinge.
    """

    hinge: ScrewAxisConnection
    """
    The hinge between the root of the world and the arm the camera is mounted on.
    """

    cube_connection: Connection6DoF
    """
    The connection the cube floats on.
    """


@pytest.fixture
def camera_on_a_hinge(camera_model: CameraModel) -> CameraOnAHinge:
    """
    A camera on a hinge, facing a floating cube behind a region.
    """
    world = World.create_with_root_body()
    arm = Body(name=PrefixedName(name="arm"))
    with world.modify_world():
        hinge = ScrewAxisConnection.create_with_dofs(
            screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                axis=Vector3Dimensional.Z()
            ),
            world=world,
            parent=world.root,
            child=arm,
        )
        world.add_connection(connection=hinge)
    cube = BodySpecification.box(
        name="cube",
        scale=Scale(x=0.4, y=0.4, z=0.4),
        color=NamedColor.ORANGE.color,
        parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=2.0, y=0.5, z=1.3
        ),
        connection_specification=Connection6DoFSpecification(),
    ).spawn(world=world)
    RegionSpecification.box(
        name="region",
        scale=Scale(x=0.1, y=2.0, z=2.0),
        parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1.0, z=1.0
        ),
        connection_specification=Connection6DoFSpecification(),
    ).spawn(world=world)
    return CameraOnAHinge(
        camera=add_camera(world=world, mounting_body=arm, camera_model=camera_model),
        hinge=hinge,
        cube_connection=cube.parent_connection,
    )


@pytest.fixture
def created_renderers(monkeypatch: pytest.MonkeyPatch) -> list[mujoco.Renderer]:
    """
    Every :class:`mujoco.Renderer` created while the test runs, in order of creation.
    """
    renderers = []
    renderer_class = mujoco.Renderer

    def create_renderer(*arguments: Any, **keyword_arguments: Any) -> mujoco.Renderer:
        renderers.append(renderer_class(*arguments, **keyword_arguments))
        return renderers[-1]

    monkeypatch.setattr(mujoco, "Renderer", create_renderer)
    return renderers


@pytest.fixture
def built_simulations(monkeypatch: pytest.MonkeyPatch) -> list[MujocoSim]:
    """
    Every simulation the camera renderers build while the test runs, in order.
    """
    simulations = []

    def build_simulation(*arguments: Any, **keyword_arguments: Any) -> MujocoSim:
        simulations.append(MujocoSim(*arguments, **keyword_arguments))
        return simulations[-1]

    monkeypatch.setattr(mujoco_camera_rendering, "MujocoSim", build_simulation)
    return simulations


@pytest.fixture
def camera_renderers() -> Iterator[list[MujocoCameraRenderer]]:
    """
    The camera renderers of the test, closed after it.
    """
    renderers: list[MujocoCameraRenderer] = []
    yield renderers
    for renderer in renderers:
        renderer.close()


def render(
    *, camera: Camera, camera_renderers: list[MujocoCameraRenderer]
) -> RenderedRGBDFrame:
    """
    :param camera: A camera.
    :param camera_renderers: The camera renderers of the test.
    :return: The frame MuJoCo renders of ``camera``, by the first camera renderer of the
        test, which is created for the world of the camera with the first frame.
    """
    if not camera_renderers:
        camera_renderers.append(MujocoCameraRenderer(world=camera.root.space))
    return camera_renderers[0].render(camera=camera)


def assert_frame_shows_what_the_ray_tracer_sees(
    *, frame: RenderedRGBDFrame, camera: Camera
) -> None:
    """
    Assert that a frame shows the bodies of the world in the pixels the ray tracer sees
    them in, at the depths it measures, which both round to millimeters.

    :param frame: The frame MuJoCo rendered of ``camera``.
    :param camera: The camera, in the world as the frame showed it.
    """
    ray_traced_frame = camera.root.space.ray_tracer.render(camera=camera)
    numpy.testing.assert_array_equal(frame.segmentation, ray_traced_frame.segmentation)
    numpy.testing.assert_allclose(
        frame.depth_in_millimeters.astype(numpy.int64),
        ray_traced_frame.depth_in_millimeters.astype(numpy.int64),
        atol=1,
    )


# %% what a frame holds


def test_frame_is_laid_out_as_the_frame_of_the_ray_tracer(
    camera_facing_a_box: CameraFacingABox, camera_renderers: list[MujocoCameraRenderer]
) -> None:
    """
    The images have the shape and the type of the ray tracer's, and the frame names the
    projection it was rendered through and groups no bodies by color.
    """
    camera = camera_facing_a_box.camera
    ray_traced_frame = camera.root.space.ray_tracer.render(camera=camera)

    frame = render(camera=camera, camera_renderers=camera_renderers)

    for image, ray_traced_image in [
        (frame.color_bgr, ray_traced_frame.color_bgr),
        (frame.depth_in_millimeters, ray_traced_frame.depth_in_millimeters),
        (frame.segmentation, ray_traced_frame.segmentation),
    ]:
        assert image.shape == ray_traced_image.shape
        assert image.dtype == ray_traced_image.dtype
    assert frame.camera_model == ray_traced_frame.camera_model
    assert frame.body_colors == []


@pytest.mark.parametrize(
    "camera_model",
    [SMALL_CAMERA, OFF_CENTER_CAMERA],
    ids=["without a calibration", "with an off-center principal point"],
)
def test_frame_shows_the_bodies_where_the_ray_tracer_sees_them(
    camera_facing_a_box: CameraFacingABox, camera_renderers: list[MujocoCameraRenderer]
) -> None:
    """
    Each pixel names the body the ray tracer sees in it at the ray tracer's depth, also
    on the faces of the cube the camera sees at a grazing angle.
    """
    camera = camera_facing_a_box.camera

    frame = render(camera=camera, camera_renderers=camera_renderers)

    assert_frame_shows_what_the_ray_tracer_sees(frame=frame, camera=camera)


def test_pixels_that_show_nothing_hold_no_depth(
    camera_facing_a_box: CameraFacingABox, camera_renderers: list[MujocoCameraRenderer]
) -> None:
    """
    A pixel no body is seen in holds a depth of zero, not that of MuJoCo's far plane.
    """
    frame = render(camera=camera_facing_a_box.camera, camera_renderers=camera_renderers)

    assert numpy.count_nonzero(frame.depth_in_millimeters[frame.segmentation < 0]) == 0


def test_camera_with_lens_distortion_is_refused_as_by_the_ray_tracer(
    camera_facing_a_box: CameraFacingABox,
    camera_renderers: list[MujocoCameraRenderer],
    built_simulations: list[MujocoSim],
) -> None:
    """
    A camera with lens distortion is refused with the ray tracer's error, before
    anything is built.
    """
    camera = camera_facing_a_box.camera
    camera.camera_model = DISTORTED_CAMERA
    with pytest.raises(UnsupportedCameraProjection) as refusal_of_the_ray_tracer:
        camera.root.space.ray_tracer.render(camera=camera)

    with pytest.raises(type(refusal_of_the_ray_tracer.value)):
        render(camera=camera, camera_renderers=camera_renderers)

    assert built_simulations == []


def test_each_camera_renders_its_own_view(
    cameras_of_two_robots_of_one_model: list[Camera],
    camera_renderers: list[MujocoCameraRenderer],
) -> None:
    """
    The cameras of two robots of one model, whose optical frames share their name, each
    see the cube from where they are.
    """
    cameras = cameras_of_two_robots_of_one_model
    BodySpecification.box(
        name="cube",
        scale=Scale(x=0.4, y=0.4, z=0.4),
        parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=2.0, y=0.5, z=1.3
        ),
    ).spawn(world=cameras[0].root.space)

    for camera in cameras:
        frame = render(camera=camera, camera_renderers=camera_renderers)

        assert_frame_shows_what_the_ray_tracer_sees(frame=frame, camera=camera)


# %% the light of a frame


def test_colors_are_those_of_the_ray_tracer_in_the_default_lighting(
    camera_on_a_hinge: CameraOnAHinge, camera_renderers: list[MujocoCameraRenderer]
) -> None:
    """
    In the default lighting every face of the cube shows the color the ray tracer paints
    the cube in, each channel in its place.
    """
    camera = camera_on_a_hinge.camera
    ray_traced_frame = camera.root.space.ray_tracer.render(camera=camera)
    cube_pixels = ray_traced_frame.segmentation >= 0

    frame = render(camera=camera, camera_renderers=camera_renderers)

    numpy.testing.assert_array_equal(
        frame.color_bgr[cube_pixels], ray_traced_frame.color_bgr[cube_pixels]
    )


def test_lighting_that_shades_changes_the_colors_alone(
    camera_on_a_hinge: CameraOnAHinge, camera_renderers: list[MujocoCameraRenderer]
) -> None:
    """
    In a lighting that shades, given to a renderer after its first frame or when it is
    created, no pixel of the cube is brighter than in the default lighting and its faces
    differ in brightness, at the depths and with the bodies of before.
    """
    camera = camera_on_a_hinge.camera
    default_frame = render(camera=camera, camera_renderers=camera_renderers)
    cube_pixels = default_frame.segmentation >= 0
    lighting = MujocoCameraLighting(ambient_intensity=0.3, diffuse_intensity=0.7)
    camera_renderers.append(
        MujocoCameraRenderer(world=camera.root.space, lighting=lighting)
    )

    camera_renderers[0].lighting = lighting
    frames = [renderer.render(camera=camera) for renderer in camera_renderers]

    default_colors = default_frame.color_bgr[cube_pixels]
    for frame in frames:
        shaded_colors = frame.color_bgr[cube_pixels]
        assert numpy.all(shaded_colors <= default_colors)
        assert len(numpy.unique(shaded_colors, axis=0)) > len(
            numpy.unique(default_colors, axis=0)
        )
        numpy.testing.assert_array_equal(
            frame.depth_in_millimeters, default_frame.depth_in_millimeters
        )
        numpy.testing.assert_array_equal(frame.segmentation, default_frame.segmentation)
    numpy.testing.assert_array_equal(frames[0].color_bgr, frames[1].color_bgr)


# %% the range of the camera


def test_a_surface_beyond_the_range_of_the_camera_is_not_seen(
    camera_facing_a_box: CameraFacingABox, camera_renderers: list[MujocoCameraRenderer]
) -> None:
    """
    A range that ends inside the cube leaves the pixels whose surface lies beyond it
    without a body, as the ray tracer leaves them.
    """
    camera = camera_facing_a_box.camera
    camera.camera_range = CameraRange(
        maximum_distance=float(camera_facing_a_box.box_center[0])
    )

    frame = render(camera=camera, camera_renderers=camera_renderers)

    assert_frame_shows_what_the_ray_tracer_sees(frame=frame, camera=camera)


def test_a_surface_nearer_than_the_range_of_the_camera_hides_what_lies_behind_it(
    camera_facing_a_box: CameraFacingABox, camera_renderers: list[MujocoCameraRenderer]
) -> None:
    """
    A range that begins inside the cube leaves the pixels whose nearest surface lies
    before it without a body; the ray tracer sees the surfaces behind through them.
    """
    camera = camera_facing_a_box.camera
    distance_of_nearest_surface = (
        camera.root.space.ray_tracer.create_segmentation_and_depth(
            camera_pose=camera.world_T_forward_view,
            camera_model=camera.camera_model.to_pinhole(),
        ).depth
    )
    camera.camera_range = CameraRange(
        minimum_distance=float(camera_facing_a_box.box_center[0])
    )

    frame = render(camera=camera, camera_renderers=camera_renderers)

    numpy.testing.assert_array_equal(
        frame.segmentation >= 0,
        distance_of_nearest_surface >= camera.camera_range.minimum_distance,
    )


# %% the world a frame shows


def test_regions_are_not_rendered(
    camera_on_a_hinge: CameraOnAHinge, camera_renderers: list[MujocoCameraRenderer]
) -> None:
    """
    The cube behind a region is seen as the ray tracer sees it.
    """
    camera = camera_on_a_hinge.camera

    frame = render(camera=camera, camera_renderers=camera_renderers)

    assert_frame_shows_what_the_ray_tracer_sees(frame=frame, camera=camera)


def test_rendering_leaves_the_world_as_it_is(
    camera_on_a_hinge: CameraOnAHinge, camera_renderers: list[MujocoCameraRenderer]
) -> None:
    """
    Rendering a world, also after its state changed, changes neither its model nor its
    state and leaves nothing listening to it.
    """
    camera = camera_on_a_hinge.camera
    world = camera.root.space
    model_manager = world.get_world_model_manager()
    for hinge_position in [0.0, 0.1]:
        camera_on_a_hinge.hinge.position = hinge_position
        model_version = model_manager.version
        state_version = world.state.version
        state = world.state.data
        entities = world.kinematic_structure_entities
        listeners = (
            world.state.state_change_callbacks + model_manager.model_change_callbacks
        )

        render(camera=camera, camera_renderers=camera_renderers)

        assert model_manager.version == model_version
        assert world.state.version == state_version
        assert world.state.data == state
        assert world.kinematic_structure_entities == entities
        assert (
            world.state.state_change_callbacks + model_manager.model_change_callbacks
            == listeners
        )


def test_frame_follows_the_state_of_the_world(
    camera_on_a_hinge: CameraOnAHinge, camera_renderers: list[MujocoCameraRenderer]
) -> None:
    """
    A frame rendered after the hinge turned the camera, and one rendered after the cube
    was moved, show the cube where the camera sees it then.
    """
    camera = camera_on_a_hinge.camera
    render(camera=camera, camera_renderers=camera_renderers)

    camera_on_a_hinge.hinge.position = 0.1
    frame = render(camera=camera, camera_renderers=camera_renderers)

    assert_frame_shows_what_the_ray_tracer_sees(frame=frame, camera=camera)

    camera_on_a_hinge.cube_connection.origin = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=2.5, y=0.2, z=1.0, yaw=0.3, reference_frame=camera.root.space.root
        )
    )
    frame = render(camera=camera, camera_renderers=camera_renderers)

    assert_frame_shows_what_the_ray_tracer_sees(frame=frame, camera=camera)


def test_frame_follows_a_joint_that_mimics_another(
    camera_on_a_hinge: CameraOnAHinge,
    camera_model: CameraModel,
    camera_renderers: list[MujocoCameraRenderer],
) -> None:
    """
    A camera behind a hinge that turns by a scaled and offset share of the turn of
    another hinge is rendered where that share puts it.
    """
    hinge = camera_on_a_hinge.hinge
    world = hinge.child.space
    forearm = Body(name=PrefixedName(name="forearm", prefix="mimic"))
    with world.modify_world():
        world.add_connection(
            connection=ScrewAxisConnection(
                name=PrefixedName(name="mimicking_hinge"),
                parent=hinge.child,
                child=forearm,
                raw_dof=hinge.raw_dof,
                multiplier=-0.5,
                offset=0.2,
                screw_axis=hinge.screw_axis,
            )
        )
    camera = add_camera(world=world, mounting_body=forearm, camera_model=camera_model)

    hinge.position = 0.2
    frame = render(camera=camera, camera_renderers=camera_renderers)

    assert numpy.any(frame.segmentation >= 0)
    assert_frame_shows_what_the_ray_tracer_sees(frame=frame, camera=camera)


def test_frame_follows_a_robot_that_drives_and_moves_its_joints(
    camera_renderers: list[MujocoCameraRenderer],
) -> None:
    """
    After a robot drove towards a wall and raised its torso, its camera sees the wall at
    the depth the pose of the camera in the world puts it at.
    """
    world = World.create_with_root_body()
    pr2 = RobotSpecification(semantic_annotation_type=PR2).spawn(world=world)
    wall_distance, wall_thickness = 4.0, 0.1
    wall = BodySpecification.box(
        name="wall",
        scale=Scale(x=wall_thickness, y=6.0, z=6.0),
        parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=wall_distance
        ),
    ).spawn(world=world)
    camera = pr2.get_default_camera()
    render(camera=camera, camera_renderers=camera_renderers)

    pr2.drive.origin = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=1.0, y=0.3, yaw=0.2, reference_frame=world.root
    )
    world.get_connection_by_name(name=PR2Joint.TORSO_LIFT).position = 0.2
    frame = render(camera=camera, camera_renderers=camera_renderers)

    pinhole = camera.camera_model.to_pinhole()
    column, row = pinhole.resolution.width // 2, pinhole.resolution.height // 2
    world_T_camera = camera.root.global_transform.to_np()
    world_V_ray_per_depth = world_T_camera[:3, :3] @ numpy.linalg.solve(
        pinhole.intrinsic_matrix, [column + 0.5, row + 0.5, 1.0]
    )
    depth_of_wall = (
        wall_distance - wall_thickness / 2 - world_T_camera[0, 3]
    ) / world_V_ray_per_depth[0]
    assert frame.segmentation[column, row] == wall.index
    assert frame.depth_in_millimeters[column, row] == pytest.approx(
        depth_of_wall * RayTracer.millimeters_per_meter, abs=1
    )


def test_frame_follows_the_model_of_the_world(
    camera_facing_a_box: CameraFacingABox,
    camera_renderers: list[MujocoCameraRenderer],
    built_simulations: list[MujocoSim],
) -> None:
    """
    A frame rendered after a body was added to the world shows that body, from a
    simulation built anew, and the simulation of the model before is stopped.
    """
    camera = camera_facing_a_box.camera
    render(camera=camera, camera_renderers=camera_renderers)

    BodySpecification.box(
        name="added_cube",
        scale=Scale(x=0.2, y=0.2, z=0.2),
        parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1.0, y=0.2, z=1.1
        ),
    ).spawn(world=camera.root.space)
    frame = render(camera=camera, camera_renderers=camera_renderers)

    assert_frame_shows_what_the_ray_tracer_sees(frame=frame, camera=camera)
    assert [simulation.simulator.state for simulation in built_simulations] == [
        SimulatorState.STOPPED,
        SimulatorState.RUNNING,
    ]


def test_frame_follows_the_projection_of_the_camera(
    camera_facing_a_box: CameraFacingABox, camera_renderers: list[MujocoCameraRenderer]
) -> None:
    """
    A frame rendered after the camera was given another projection is rendered through
    that projection.
    """
    camera = camera_facing_a_box.camera
    render(camera=camera, camera_renderers=camera_renderers)

    camera.camera_model = SMALL_CAMERA
    frame = render(camera=camera, camera_renderers=camera_renderers)

    assert frame.camera_model == SMALL_CAMERA.to_pinhole()
    assert_frame_shows_what_the_ray_tracer_sees(frame=frame, camera=camera)


# %% what rendering builds and frees


def test_frames_of_one_model_share_one_simulation_and_one_renderer(
    camera_facing_a_box: CameraFacingABox,
    camera_renderers: list[MujocoCameraRenderer],
    built_simulations: list[MujocoSim],
    created_renderers: list[mujoco.Renderer],
) -> None:
    """
    The frames of one model of the world are rendered by one simulation and one
    renderer, which take far longer to build than a frame takes to render.
    """
    for _ in range(3):
        render(camera=camera_facing_a_box.camera, camera_renderers=camera_renderers)

    assert len(built_simulations) == 1
    assert len(created_renderers) == 1


def test_the_simulation_of_the_copy_does_not_listen_to_its_world(
    camera_facing_a_box: CameraFacingABox,
    camera_renderers: list[MujocoCameraRenderer],
    built_simulations: list[MujocoSim],
) -> None:
    """
    Nothing of the simulation hears of a change of the state or of the model of the
    world it was built of: the renderer alone moves it.
    """
    render(camera=camera_facing_a_box.camera, camera_renderers=camera_renderers)

    [simulation] = built_simulations
    listeners = (
        simulation.world.state.state_change_callbacks
        + simulation.world.get_world_model_manager().model_change_callbacks
    )
    assert [
        listener
        for listener in listeners
        if type(listener).__module__ == MujocoSim.__module__
    ] == []


def test_closing_stops_the_simulation_and_frees_its_renderers(
    camera_facing_a_box: CameraFacingABox,
    camera_renderers: list[MujocoCameraRenderer],
    built_simulations: list[MujocoSim],
    created_renderers: list[mujoco.Renderer],
) -> None:
    """
    A closed camera renderer leaves no simulation running and no renderer that can still
    render.
    """
    render(camera=camera_facing_a_box.camera, camera_renderers=camera_renderers)

    for camera_renderer in camera_renderers:
        camera_renderer.close()

    [simulation] = built_simulations
    assert simulation.simulator.state == SimulatorState.STOPPED
    [renderer] = created_renderers
    with pytest.raises(RuntimeError):
        renderer.render()


def test_frame_after_closing_is_rendered_of_a_new_simulation(
    camera_facing_a_box: CameraFacingABox,
    camera_renderers: list[MujocoCameraRenderer],
    built_simulations: list[MujocoSim],
) -> None:
    """
    A closed camera renderer builds a simulation anew for its next frame, which shows
    what the frame before closing showed.
    """
    camera = camera_facing_a_box.camera
    frame = render(camera=camera, camera_renderers=camera_renderers)
    camera_renderers[0].close()

    frame_after_closing = render(camera=camera, camera_renderers=camera_renderers)

    [closed_simulation, simulation] = built_simulations
    assert closed_simulation.simulator.state == SimulatorState.STOPPED
    assert simulation.simulator.state != SimulatorState.STOPPED
    numpy.testing.assert_array_equal(
        frame_after_closing.segmentation, frame.segmentation
    )


def test_rendering_without_an_opengl_context_is_refused(
    camera_facing_a_box: CameraFacingABox,
    camera_renderers: list[MujocoCameraRenderer],
    built_simulations: list[MujocoSim],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Where MuJoCo can create no OpenGL context, rendering is refused before a simulation
    is built.
    """
    monkeypatch.delenv(MujocoEnvironmentVariable.GRAPHICS_BACKEND, raising=False)
    monkeypatch.delenv(MujocoEnvironmentVariable.DISPLAY, raising=False)

    with pytest.raises(OffscreenRenderingUnavailableError):
        render(camera=camera_facing_a_box.camera, camera_renderers=camera_renderers)

    assert built_simulations == []
