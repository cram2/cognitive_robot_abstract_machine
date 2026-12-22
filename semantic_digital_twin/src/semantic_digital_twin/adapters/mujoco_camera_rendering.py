"""
Renders what the cameras of a world see with MuJoCo.
"""

from __future__ import annotations

# %% imports
from copy import deepcopy
from dataclasses import dataclass, field

import mujoco
import numpy
from typing_extensions import TYPE_CHECKING

from physics_simulators.mujoco_simulator import MujocoSimulator
from semantic_digital_twin.adapters.exceptions import (
    OffscreenRenderingUnavailableError,
)
from semantic_digital_twin.adapters.multi_sim import (
    MujocoConnectionJoints,
    MujocoSim,
    MujocoSingleJoint,
)
from semantic_digital_twin.datastructures.camera_model import NoCameraDistortion
from semantic_digital_twin.datastructures.camera_rendering import RenderedRGBDFrame
from semantic_digital_twin.robots.robot_parts import Camera
from semantic_digital_twin.spatial_computations.exceptions import (
    UnsupportedCameraProjection,
)
from semantic_digital_twin.spatial_computations.raytracer import RayTracer
from semantic_digital_twin.world_description.connections import ActiveConnection1DOF

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from semantic_digital_twin.datastructures.camera_model import PinholeCameraModel
    from semantic_digital_twin.datastructures.camera_resolution import CameraResolution
    from semantic_digital_twin.world import World


# %% rendering the cameras of a world
@dataclass(kw_only=True)
class MujocoCameraLighting:
    """
    The light MuJoCo renders the colors of a frame in, which shines from the camera.

    By default every shape shows its own color whichever way it faces, as the ray tracer
    paints it.
    """

    ambient_intensity: float = 1.0
    """
    The share of its own color a shape shows whichever way it faces.
    """

    diffuse_intensity: float = 0.0
    """
    The share of its own color a shape shows in addition where it faces the camera,
    falling to nothing where it turns away from it.
    """


@dataclass(eq=False, kw_only=True)
class MujocoCameraRenderer:
    """
    Renders what the cameras of a world see with MuJoCo, as frames laid out like those
    of :meth:`~semantic_digital_twin.spatial_computations.raytracer.RayTracer.render`.

    .. note:: Render every frame from one thread, to which the OpenGL context belongs,
        and call :meth:`close` once no more frames are needed.
    """

    world: World
    """
    The world whose cameras are rendered, which rendering never writes to.
    """

    lighting: MujocoCameraLighting = field(default_factory=MujocoCameraLighting)
    """
    The light the colors of the frames are rendered in.
    """

    _simulation: MujocoSim | None = field(init=False, default=None, repr=False)
    """
    The simulation of a copy of :attr:`world` without its regions, whose physics never
    runs.

    It is built with the first frame and anew once the model of :attr:`world` or the
    projection of a rendered camera changed.
    """

    _model_version: int = field(init=False, repr=False)
    """
    The version of the model of :attr:`world` the simulation was built of.
    """

    _connection_joints: list[MujocoConnectionJoints] = field(init=False, repr=False)
    """
    The joints each connection of the copy is built as, in the order of the joint
    positions of the simulation.
    """

    _body_index_of_geoms: NDArray[numpy.int32] = field(init=False, repr=False)
    """
    The index in :attr:`world` of the body each geom of the simulation belongs to, by
    the id of the geom, followed by a negative one for what is no geom of such a body.
    """

    _image_renderers: list[mujoco.Renderer] = field(
        init=False, default_factory=list, repr=False
    )
    """
    The renderers of the images of the simulation, one for each resolution rendered.
    """

    def render(self, *, camera: Camera) -> RenderedRGBDFrame:
        """
        Render camera colors, the body of the world each pixel shows and unsigned
        millimeter depths along the optical axis. A surface outside the range of the
        camera leaves its pixels without a body and hides what lies behind it.

        :param camera: A camera of :attr:`world`.
        :raises UnsupportedCameraProjection: If the camera has lens distortion.
        :raises OffscreenRenderingUnavailableError: If MuJoCo can create no OpenGL
            context.
        :return: Aligned BGR colors, millimeter depths, segmentation and the projection
            rendered through; no bodies grouped by color.
        """
        camera_model = camera.camera_model.to_pinhole()
        if not isinstance(camera_model.distortion, NoCameraDistortion):
            raise UnsupportedCameraProjection(
                reason="MuJoCo renders no lens distortion"
            )
        if not self._simulation_shows_model(camera=camera):
            self.close()
            self._build_simulation()
        self._show_state_of_world()
        self._show_lighting()
        renderer = self._image_renderer(resolution=camera_model.resolution)
        renderer.update_scene(
            self._simulation.simulator._mj_data,
            camera=self._simulation.simulated_camera_name(
                camera=self._copied_camera(camera=camera)
            ),
        )
        color = renderer.render()
        renderer.enable_depth_rendering()
        depth = renderer.render()
        renderer.disable_depth_rendering()
        renderer.enable_segmentation_rendering()
        labels = renderer.render()
        renderer.disable_segmentation_rendering()
        body_indices = self._body_index_of_geoms[
            numpy.where(
                labels[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM), labels[:, :, 0], -1
            )
        ]
        distance = depth * self._distance_per_depth(camera_model=camera_model)
        shows_body = (
            (body_indices >= 0)
            & (distance >= camera.camera_range.minimum_distance)
            & (distance <= camera.camera_range.maximum_distance)
        )
        return RenderedRGBDFrame(
            color_bgr=color.transpose(1, 0, 2)[:, :, ::-1].copy(),
            depth_in_millimeters=RayTracer.convert_depth_to_millimeters(
                depth_in_meters=numpy.where(shows_body, depth, -1.0).T
            ),
            segmentation=numpy.where(shows_body, body_indices, -1).T.copy(),
            body_colors=[],
            camera_model=camera_model,
        )

    def close(self) -> None:
        """
        Free what rendering built; the next frame builds it anew.
        """
        if self._simulation is None:
            return
        for renderer in self._image_renderers:
            renderer.close()
        self._image_renderers.clear()
        self._simulation.stop_simulation()
        self._simulation = None

    # %% the simulation of a copy of the world
    def _simulation_shows_model(self, *, camera: Camera) -> bool:
        """
        :param camera: A camera of :attr:`world`.
        :return: Whether the simulation was built of the model :attr:`world` has now and
            renders ``camera`` through the projection it has now.
        """
        if (
            self._simulation is None
            or self._model_version != self.world.get_world_model_manager().version
        ):
            return False
        copied_model = self._copied_camera(camera=camera).camera_model.to_pinhole()
        current_model = camera.camera_model.to_pinhole()
        return (
            copied_model.resolution == current_model.resolution
            and numpy.array_equal(
                copied_model.intrinsic_matrix, current_model.intrinsic_matrix
            )
        )

    def _build_simulation(self) -> None:
        """
        Build the simulation of a copy of :attr:`world` as its model is now.

        :raises OffscreenRenderingUnavailableError: If MuJoCo can create no OpenGL
            context.
        """
        if not MujocoSimulator.offscreen_rendering_available():
            raise OffscreenRenderingUnavailableError()
        with self.world.state.world_lock:
            self._model_version = self.world.get_world_model_manager().version
            copied_world = deepcopy(self.world)
            # A copy of a world holds each camera as it was added to the world.
            for camera in self.world.get_semantic_annotations_by_type(
                semantic_annotation_type=Camera
            ):
                copied_world.get_semantic_annotation_by_id(
                    entity_id=camera.id
                ).camera_model = deepcopy(camera.camera_model)
        with copied_world.modify_world():
            for region in copied_world.regions:
                copied_world.remove_kinematic_structure_entity(
                    kinematic_structure_entity=region
                )
        self._simulation = MujocoSim(world=copied_world, headless=True)
        self._simulation.simulator.start(
            simulate_in_thread=False, render_in_thread=False
        )
        # The renderer alone moves the simulation.
        self._simulation.synchronizer.stop()
        model = self._simulation.simulator._mj_model
        # Multisampling would take each depth away from the center of its pixel.
        model.vis.quality.offsamples = 0
        element_names = self._simulation.synchronizer.element_names
        self._connection_joints = [
            MujocoConnectionJoints.from_connection(
                connection=body.parent_connection,
                world=copied_world,
                element_names=element_names,
            )
            for body in copied_world.bodies_topologically_sorted
            if body.parent_connection is not None
        ]
        index_in_world = {body.id: body.index for body in self.world.bodies}
        body_indices = numpy.full(model.nbody, -1, dtype=numpy.int32)
        for body in copied_world.bodies:
            body_name = element_names.element_name(entity=body)
            body_indices[model.body(body_name).id] = index_in_world.get(body.id, -1)
        self._body_index_of_geoms = numpy.append(
            body_indices[model.geom_bodyid], numpy.int32(-1)
        )

    def _copied_camera(self, *, camera: Camera) -> Camera:
        """
        :param camera: A camera of :attr:`world`.
        :return: The camera of the copy of :attr:`world` that was copied from it.
        """
        return self._simulation.world.get_semantic_annotation_by_id(entity_id=camera.id)

    # %% what the simulation shows
    def _show_state_of_world(self) -> None:
        """
        Move the simulation to the state :attr:`world` is in now.
        """
        copied_world = self._simulation.world
        with self.world.state.world_lock:
            for degree_of_freedom_id in copied_world.state.ids:
                copied_world.state[degree_of_freedom_id] = self.world.state[
                    degree_of_freedom_id
                ]
        positions = []
        for joints in self._connection_joints:
            if isinstance(joints, MujocoSingleJoint) and isinstance(
                joints.connection, ActiveConnection1DOF
            ):
                # The connection may scale and offset the position of its degree of
                # freedom, as one that mimics another does.
                positions.append(joints.connection.position)
            else:
                positions.extend(joints.home_joint_positions())
        simulator = self._simulation.simulator
        simulator._mj_data.qpos[:] = positions
        mujoco.mj_forward(simulator._mj_model, simulator._mj_data)

    def _show_lighting(self) -> None:
        """
        Light the simulation as :attr:`lighting` says.
        """
        model = self._simulation.simulator._mj_model
        model.vis.headlight.ambient[:] = self.lighting.ambient_intensity
        model.vis.headlight.diffuse[:] = self.lighting.diffuse_intensity
        model.vis.headlight.specular[:] = 0.0

    def _image_renderer(self, *, resolution: CameraResolution) -> mujoco.Renderer:
        """
        :param resolution: The resolution of an image.
        :return: The renderer of the images of that resolution, created with the first.
        """
        for renderer in self._image_renderers:
            if (renderer.width, renderer.height) == (
                resolution.width,
                resolution.height,
            ):
                return renderer
        renderer = mujoco.Renderer(
            self._simulation.simulator._mj_model,
            height=resolution.height,
            width=resolution.width,
        )
        self._image_renderers.append(renderer)
        return renderer

    @staticmethod
    def _distance_per_depth(
        *, camera_model: PinholeCameraModel
    ) -> NDArray[numpy.float64]:
        """
        :param camera_model: The projection of an image.
        :return: For each pixel of the image, row first, how far what its center shows
            lies from the camera for each meter of its depth along the optical axis.
        """
        resolution = camera_model.resolution
        horizontal_offsets = (
            numpy.arange(resolution.width) + 0.5 - float(camera_model.principal_point.x)
        ) / camera_model.focal_length_x
        vertical_offsets = (
            numpy.arange(resolution.height)
            + 0.5
            - float(camera_model.principal_point.y)
        ) / camera_model.focal_length_y
        return numpy.sqrt(
            horizontal_offsets[numpy.newaxis, :] ** 2
            + vertical_offsets[:, numpy.newaxis] ** 2
            + 1.0
        )
