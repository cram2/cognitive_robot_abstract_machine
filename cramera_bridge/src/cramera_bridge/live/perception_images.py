"""
Images of what a perception step saw: the robot's camera view rendered from the world
model, and the images a RoboKudo pipeline published of the analysis that answered the
step.
"""

from __future__ import annotations

import struct
import threading
import zlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np
from typing_extensions import Callable, Dict, List, Optional, Sequence, Set, Tuple

from cramera_protocol.bundle.scene import PerceptionImage, PerceptionImageSource
from semantic_digital_twin.datastructures.camera_resolution import CameraResolution
from semantic_digital_twin.exceptions import MissingDefaultCameraError
from semantic_digital_twin.robots.robot_parts import AbstractRobot, Camera
from semantic_digital_twin.spatial_computations.raytracer import RayTracer
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body

PERCEPTION_DIRECTORY = "perception"
"""
The directory of a bundle that holds the images of its perception steps.
"""

PNG_SUFFIX = ".png"
"""
The suffix of an image's file.
"""

CAMERA_RESOLUTION = CameraResolution(width=320, height=240)
"""
The size of a rendered camera view, small enough to render while the plan waits.
"""

NEAREST_SURFACE = 0.2
"""
How close to a camera that names no usable range of its own, in metres, a surface may be
and still count as seen, as CRAM's check whether a camera sees a body has it.

Nearer surfaces belong to the robot's own camera housing, such as the head mount that
wraps a PR2's kinect up to 7 cm ahead of its lens.
"""

FARTHEST_SURFACE = 10.0
"""
How far from a camera, in metres, a rendered ray reaches at most; a camera that names a
nearer end of its usable range is traced only that far.
"""

AMBIENT_LIGHT = 0.35
"""
The share of a surface's color it shows when it faces away from the camera.
"""

BACKGROUND = (0.13, 0.15, 0.18)
"""
The color of a pixel whose ray hits nothing.
"""

OUTLINE = (0.05, 0.05, 0.06)
"""
The color of the line between two bodies in the camera view.
"""

PERCEIVED_OUTLINE = (1.0, 0.69, 0.0)
"""
The color of the line around an object the step reported.
"""

PERCEIVED_TINT = 0.25
"""
How strongly an object the step reported is tinted with :data:`PERCEIVED_OUTLINE`.
"""

DEPTH_COLORS = np.array(
    [
        [0.99, 0.91, 0.15],
        [0.35, 0.78, 0.39],
        [0.13, 0.57, 0.55],
        [0.23, 0.32, 0.55],
        [0.27, 0.0, 0.33],
    ]
)
"""
The colors of the depth view, from the nearest surface seen to the farthest.
"""

CAMERA_TITLE = "Camera"
"""
The title of the rendered camera view.
"""

DEPTH_TITLE = "Depth"
"""
The title of the rendered depth view.
"""

# %% images


@dataclass(frozen=True)
class SeenImage:
    """
    One image a source took of what a perception step saw.
    """

    title: str
    """
    What the image shows.
    """

    source: PerceptionImageSource
    """
    Where it comes from.
    """

    png: bytes
    """
    The image as a PNG file.
    """


@dataclass(frozen=True)
class TakenImage:
    """
    An image of one perception step, with the key it is served and written under.
    """

    key: str
    """
    The image's key: the step's identity and a number no other image's key has.
    """

    image: SeenImage
    """
    The image.
    """

    def document(self, file: str) -> PerceptionImage:
        """
        :param file: Where the image is: its key in a live plan, its path in a bundle.
        :return: The image as the protocol describes it.
        """
        return PerceptionImage(
            title=self.image.title, source=self.image.source, file=file
        )

    @property
    def bundle_file(self) -> str:
        """
        The image's path in a bundle.
        """
        return bundle_file(self.key)


def bundle_file(key: str) -> str:
    """
    :param key: An image's key.
    :return: The path a bundle keeps the image at.
    """
    return f"{PERCEPTION_DIRECTORY}/{key}{PNG_SUFFIX}"


class PngImage:
    """
    Writes an image as a PNG file.
    """

    @staticmethod
    def of_rgb(pixels: np.ndarray) -> bytes:
        """
        :param pixels: The image, rows from the top, as height × width × 3 values
            between 0 and 1.
        :return: The image as an 8-bit RGB PNG file.
        """
        data = (np.clip(pixels, 0.0, 1.0) * 255).round().astype(np.uint8)
        height, width, _ = data.shape
        rows = b"".join(b"\x00" + data[row].tobytes() for row in range(height))
        header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
        return b"".join(
            [
                b"\x89PNG\r\n\x1a\n",
                PngImage.chunk(b"IHDR", header),
                PngImage.chunk(b"IDAT", zlib.compress(rows)),
                PngImage.chunk(b"IEND", b""),
            ]
        )

    @staticmethod
    def chunk(kind: bytes, data: bytes) -> bytes:
        """
        :param kind: The chunk's type.
        :param data: Its data.
        :return: The chunk with its length and checksum.
        """
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        )


class ImageEncoding(StrEnum):
    """
    The pixel encodings of a ROS image a RoboKudo pipeline publishes that are read.
    """

    RGB8 = "rgb8"
    BGR8 = "bgr8"
    RGBA8 = "rgba8"
    BGRA8 = "bgra8"
    MONO8 = "mono8"
    OPENCV_8UC3 = "8UC3"
    OPENCV_8UC4 = "8UC4"
    OPENCV_8UC1 = "8UC1"


CHANNEL_ORDERS = {
    ImageEncoding.RGB8: (0, 1, 2),
    ImageEncoding.BGR8: (2, 1, 0),
    ImageEncoding.RGBA8: (0, 1, 2),
    ImageEncoding.BGRA8: (2, 1, 0),
    ImageEncoding.MONO8: (0, 0, 0),
    ImageEncoding.OPENCV_8UC3: (2, 1, 0),
    ImageEncoding.OPENCV_8UC4: (2, 1, 0),
    ImageEncoding.OPENCV_8UC1: (0, 0, 0),
}
"""
Which of an encoding's channels hold red, green and blue.
"""

CHANNEL_COUNTS = {
    ImageEncoding.RGB8: 3,
    ImageEncoding.BGR8: 3,
    ImageEncoding.RGBA8: 4,
    ImageEncoding.BGRA8: 4,
    ImageEncoding.MONO8: 1,
    ImageEncoding.OPENCV_8UC3: 3,
    ImageEncoding.OPENCV_8UC4: 4,
    ImageEncoding.OPENCV_8UC1: 1,
}
"""
How many bytes an encoding's pixel takes.
"""


@dataclass(frozen=True)
class RawImage:
    """
    The pixels of an image as a ROS image message carries them.
    """

    encoding: str
    """
    The pixel encoding, such as ``bgr8``.
    """

    width: int
    """
    The image's width in pixels.
    """

    height: int
    """
    The image's height in pixels.
    """

    step: int
    """
    How many bytes a row takes.
    """

    data: bytes
    """
    The rows, from the top.
    """

    def rgb(self) -> Optional[np.ndarray]:
        """
        :return: The image as height × width × 3 values between 0 and 1, or None for an
            encoding that is not read, or data that does not fill the image.
        """
        if self.encoding not in {encoding.value for encoding in ImageEncoding}:
            return None
        encoding = ImageEncoding(self.encoding)
        channels = CHANNEL_COUNTS[encoding]
        if (
            self.step < self.width * channels
            or len(self.data) < self.step * self.height
        ):
            return None
        rows = np.frombuffer(self.data, dtype=np.uint8)[: self.step * self.height]
        pixels = rows.reshape(self.height, self.step)[:, : self.width * channels]
        pixels = pixels.reshape(self.height, self.width, channels)
        return pixels[..., list(CHANNEL_ORDERS[encoding])] / 255.0


# %% sources


class PerceptionCamera(ABC):
    """
    Takes images of what a perception step saw.
    """

    def observe_started(self) -> None:
        """
        Note that a perception step started, so only what it saw is taken when it ends.
        """

    def observe_ended(
        self, *, identifier: str, perception_images: PerceptionImages
    ) -> None:
        """
        Note that the perception step that started last ended, before its images are
        taken; a camera that receives images of the step later hands them over with
        :meth:`PerceptionImages.observe_arrived`.

        :param identifier: The step's identity.
        :param perception_images: Keeps the images of every step.
        """

    @abstractmethod
    def images(
        self, world: World, robot: AbstractRobot, perceived: Sequence[Body]
    ) -> List[SeenImage]:
        """
        :param world: The world the step ran in.
        :param robot: The robot that perceived.
        :param perceived: The bodies the step reported.
        :return: The images of what the step saw, empty when the source saw nothing.
        """

    def stop(self) -> None:
        """
        Release what the source holds.
        """


@dataclass
class WorldModelCamera(PerceptionCamera):
    """
    Renders what the robot's default camera sees of the world model, as in simulation:
    the bodies in their own colors, shaded by how they face the camera, with the objects
    the step reported outlined, and the distance to every surface seen.

    It traces the bodies' collision shapes from :data:`NEAREST_SURFACE` ahead of the
    camera, as CRAM's check whether the camera sees an object does, so a body without
    any is not drawn and the robot's own camera housing does not hide the view. A camera
    that names the distances it can use is traced over them instead, as CRAM renders
    that camera's own images, though never farther than :data:`FARTHEST_SURFACE`.
    """

    tracer: Optional[RayTracer] = field(default=None, init=False)
    """
    The ray tracer of the world rendered last, kept because building one reads every
    body.
    """

    def images(
        self, world: World, robot: AbstractRobot, perceived: Sequence[Body]
    ) -> List[SeenImage]:
        try:
            camera = robot.get_default_camera()
        except MissingDefaultCameraError:
            return []
        hits = self.trace(world, camera)
        if hits is None:
            return []
        bodies, depth, normals, directions = hits
        return [
            SeenImage(
                CAMERA_TITLE,
                PerceptionImageSource.CAMERA,
                PngImage.of_rgb(
                    self.shaded(world, bodies, normals, directions, set(perceived))
                ),
            ),
            SeenImage(
                DEPTH_TITLE,
                PerceptionImageSource.CAMERA,
                PngImage.of_rgb(self.depth_view(depth)),
            ),
        ]

    def trace(
        self, world: World, camera: Camera
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """
        Cast one ray through every pixel of the camera and keep the nearest surface it
        hits between :meth:`nearest_surface`, beyond the camera's housing, and
        :meth:`farthest_surface`.

        The rays leave the camera's optical frame, so the image is upright as the
        camera's own axes have it: its x axis to the right, its y axis down.

        :param world: The world.
        :param camera: The camera.
        :return: Per pixel, rows from the top: the index of the body hit (-1 for none),
            the distance along the ray (-1 for none), the surface's normal and the ray's
            direction; None when the camera sees nothing at all.
        """
        if self.tracer is None or self.tracer.world is not world:
            self.tracer = RayTracer(world=world)
        camera_rays = self.tracer.create_camera_rays(
            camera_pose=camera.world_T_forward_view,
            resolution=CAMERA_RESOLUTION,
            field_of_view=camera.field_of_view,
        )
        origins = camera_rays.origin_points
        directions = camera_rays.direction_vectors
        pixels = camera_rays.pixel_coordinates
        near, far = self.nearest_surface(camera), self.farthest_surface(camera)
        intersections = self.tracer.ray_test(
            origin_points=origins,
            target_points=origins + directions,
            multiple_hits=True,
            min_distance=near,
            max_distance=far,
        )
        points, rays = intersections.hit_points, intersections.ray_indices
        hit_bodies = intersections.bodies
        if len(rays) == 0:
            return None
        distances = np.linalg.norm(points - origins[rays], axis=1)
        nearest = np.lexsort((distances, rays))
        first = nearest[np.unique(rays[nearest], return_index=True)[1]]
        width, height = CAMERA_RESOLUTION.width, CAMERA_RESOLUTION.height
        columns, rows = pixels[rays[first], 0], pixels[rays[first], 1]
        bodies = np.full((height, width), -1, dtype=np.int64)
        bodies[rows, columns] = [hit_bodies[index].index for index in first]
        depth = np.full((height, width), -1.0)
        depth[rows, columns] = distances[first]
        surface = np.zeros((height, width, 3))
        surface[rows, columns] = points[first]
        ray_directions = np.zeros((height, width, 3))
        ray_directions[pixels[:, 1], pixels[:, 0]] = directions
        return bodies, depth, self.normals(surface, depth >= 0), ray_directions

    @staticmethod
    def nearest_surface(camera: Camera) -> float:
        """
        :param camera: A camera.
        :return: How close to it, in metres, a surface may be and still count as seen:
            the nearest distance the camera names as usable, or :data:`NEAREST_SURFACE`
            for one that names none.
        """
        if camera.camera_range.minimum_distance > 0:
            return camera.camera_range.minimum_distance
        return NEAREST_SURFACE

    @staticmethod
    def farthest_surface(camera: Camera) -> float:
        """
        :param camera: A camera.
        :return: How far from it, in metres, a surface may be and still count as seen:
            the farthest distance the camera names as usable, but no farther than
            :data:`FARTHEST_SURFACE`.
        """
        return min(camera.camera_range.maximum_distance, FARTHEST_SURFACE)

    @staticmethod
    def normals(surface: np.ndarray, seen: np.ndarray) -> np.ndarray:
        """
        :param surface: Per pixel, the point seen.
        :param seen: Per pixel, whether a point was seen.
        :return: Per pixel, the unit normal of the surface seen, estimated from its
            neighbours; zero where nothing or no surface around it was seen.
        """
        across = np.gradient(surface, axis=1)
        down = np.gradient(surface, axis=0)
        normals = np.cross(across, down)
        lengths = np.linalg.norm(normals, axis=2, keepdims=True)
        usable = (lengths[..., 0] > 0) & seen
        normals[usable] /= lengths[usable]
        normals[~usable] = 0.0
        return normals

    @staticmethod
    def color_of(body: Body) -> Tuple[float, float, float]:
        """
        :param body: A body.
        :return: The color of its first visual shape.
        """
        for shape in body.visual.shapes:
            return shape.color.red, shape.color.green, shape.color.blue
        return 1.0, 1.0, 1.0

    def shaded(
        self,
        world: World,
        bodies: np.ndarray,
        normals: np.ndarray,
        directions: np.ndarray,
        perceived: Set[Body],
    ) -> np.ndarray:
        """
        :param world: The world.
        :param bodies: Per pixel, the index of the body seen.
        :param normals: Per pixel, the surface's normal.
        :param directions: Per pixel, the ray's direction.
        :param perceived: The bodies the step reported.
        :return: The camera view.
        """
        by_index = {body.index: body for body in world.bodies}
        seen = [index for index in np.unique(bodies) if index >= 0]
        colors = np.array(
            [[0.0, 0.0, 0.0]] + [self.color_of(by_index[index]) for index in seen]
        )
        lookup = np.zeros(bodies.max() + 2, dtype=np.int64)
        lookup[np.array(seen, dtype=np.int64) + 1] = np.arange(1, len(seen) + 1)
        base = colors[lookup[bodies + 1]]
        facing = np.abs(np.sum(normals * directions, axis=2))
        image = base * (AMBIENT_LIGHT + (1 - AMBIENT_LIGHT) * facing[..., None])
        image[bodies < 0] = BACKGROUND
        marked = np.isin(bodies, [body.index for body in perceived])
        image[marked] = (1 - PERCEIVED_TINT) * image[
            marked
        ] + PERCEIVED_TINT * np.array(PERCEIVED_OUTLINE)
        image[self.edges(bodies)] = OUTLINE
        image[self.edges(np.where(marked, 1, 0), width=2)] = PERCEIVED_OUTLINE
        return image

    @staticmethod
    def edges(labels: np.ndarray, width: int = 1) -> np.ndarray:
        """
        :param labels: Per pixel, a label.
        :param width: How many pixels the line is wide.
        :return: Per pixel, whether it lies on the line between two labels.
        """
        edges = np.zeros(labels.shape, dtype=bool)
        for shift in range(1, width + 1):
            edges[:, shift:] |= labels[:, shift:] != labels[:, :-shift]
            edges[shift:, :] |= labels[shift:, :] != labels[:-shift, :]
        return edges

    @staticmethod
    def depth_view(depth: np.ndarray) -> np.ndarray:
        """
        :param depth: Per pixel, the distance to the surface seen, -1 for none.
        :return: The depth view: near surfaces bright, far ones dark.
        """
        seen = depth >= 0
        image = np.zeros(depth.shape + (3,))
        image[:] = BACKGROUND
        if not seen.any():
            return image
        near, far = depth[seen].min(), depth[seen].max()
        scale = (depth[seen] - near) / max(far - near, 1e-6) * (len(DEPTH_COLORS) - 1)
        lower = np.floor(scale).astype(int).clip(0, len(DEPTH_COLORS) - 2)
        share = (scale - lower)[:, None]
        image[seen] = (1 - share) * DEPTH_COLORS[lower] + share * DEPTH_COLORS[
            lower + 1
        ]
        return image


# %% store


@dataclass
class PerceptionImages:
    """
    The images of every perception step, taken by every camera when the step ends, and
    those a camera hands over after it ended.
    """

    cameras: List[PerceptionCamera] = field(
        default_factory=lambda: [WorldModelCamera()]
    )
    """
    The cameras asked for images, in the order their images are shown.
    """

    steps: Dict[str, List[List[TakenImage]]] = field(default_factory=dict)
    """
    The images of every step that ended, by the step's identity: those of each camera,
    in the order of :attr:`cameras`.
    """

    change_listener: Callable[[], None] = lambda: None
    """
    Called, without :attr:`lock`, whenever a camera handed over images of a step that
    ended, so the plan shows them.
    """

    keys_given: int = field(default=0, init=False)
    """
    How many images were given a key; the next one's key ends in this number.
    """

    lock: threading.Lock = field(default_factory=threading.Lock, init=False)
    """
    Guards :attr:`steps` and :attr:`keys_given`, which a camera changes from its own
    thread too.
    """

    def observe_started(self) -> None:
        """
        Note that a perception step started.
        """
        for camera in self.cameras:
            camera.observe_started()

    def observe_ended(
        self,
        identifier: str,
        world: World,
        robot: Optional[AbstractRobot],
        perceived: Sequence[Body],
    ) -> None:
        """
        Take the images of a perception step that ended; a camera hands over the images
        of it that it receives later.

        :param identifier: The step's identity.
        :param world: The world it ran in.
        :param robot: The robot that perceived, None when the plan names none.
        :param perceived: The bodies the step reported.
        """
        if robot is None:
            return
        with self.lock:
            for camera in self.cameras:
                camera.observe_ended(identifier=identifier, perception_images=self)
            self.steps[identifier] = [
                self.key_images(
                    identifier=identifier,
                    images=camera.images(world, robot, perceived),
                    before=[],
                )
                for camera in self.cameras
            ]

    def observe_arrived(
        self,
        *,
        identifier: str,
        camera: PerceptionCamera,
        images: Sequence[SeenImage],
    ) -> None:
        """
        Keep the images a camera received of a step after it ended in place of those it
        had of the step before, if the step's images were taken.

        :param identifier: The step's identity.
        :param camera: The camera.
        :param images: Every image the camera has of the step now.
        """
        with self.lock:
            taken = self.steps.get(identifier)
            if taken is None:
                return
            place = next(
                place for place, known in enumerate(self.cameras) if known is camera
            )
            taken[place] = self.key_images(
                identifier=identifier, images=images, before=taken[place]
            )
        self.change_listener()

    def key_images(
        self,
        *,
        identifier: str,
        images: Sequence[SeenImage],
        before: Sequence[TakenImage],
    ) -> List[TakenImage]:
        """
        Give every image of a step a key, so that a key always names the same image; the
        caller holds :attr:`lock`.

        :param identifier: The step's identity.
        :param images: Images of the step.
        :param before: The images the same camera had of the step before.
        :return: The images, each keyed as before, or with a new key if it is new.
        """
        keys = {taken.image: taken for taken in before}
        for image in images:
            if image not in keys:
                keys[image] = TakenImage(
                    key=f"{identifier}_{self.keys_given}", image=image
                )
                self.keys_given += 1
        return [keys[image] for image in images]

    def of_step(self, identifier: str) -> List[TakenImage]:
        """
        :param identifier: A step's identity.
        :return: Its images, empty before it ended.
        """
        with self.lock:
            return [
                image for images in self.steps.get(identifier, []) for image in images
            ]

    def image(self, key: str) -> Optional[TakenImage]:
        """
        :param key: An image's key.
        :return: The image, or None when no step took one under the key.
        """
        with self.lock:
            return next(
                (
                    image
                    for taken in self.steps.values()
                    for images in taken
                    for image in images
                    if image.key == key
                ),
                None,
            )

    def stop(self) -> None:
        """
        Release what the cameras hold.
        """
        for camera in self.cameras:
            camera.stop()
