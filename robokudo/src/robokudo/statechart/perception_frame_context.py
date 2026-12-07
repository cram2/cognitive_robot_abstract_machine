"""
The context extension that holds the cameras the perception pipelines of a RoboKudo
statechart read and the perception frame of each pipeline: the CAS of its latest
capture.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field

from cramph.context import ContextExtension
from typing_extensions import TYPE_CHECKING

from robokudo.cas import CAS
from robokudo.statechart.exceptions import NoPerceptionFrameCaptured, UnknownCamera

if TYPE_CHECKING:
    from robokudo.io.camera_interface import CameraInterface
    from robokudo.statechart.nodes import PerceptionPipeline

# %% perception frame context


@dataclass(kw_only=True)
class PerceptionFrameContext(ContextExtension):
    """
    Holds the cameras the perception pipelines of a statechart read and the perception
    frame of each pipeline, which its camera reader replaces. A pipeline has no
    perception frame until its first capture.

    .. note:: The camera interfaces and the CAS live in the process that ticks the
        statechart and are never serialized with it; a pipeline only names its camera.
    """

    camera_interfaces: dict[str, CameraInterface]
    """
    The interface of every camera the pipelines can read, under the camera's name.
    """

    _cas_by_pipeline: dict[PerceptionPipeline, CAS] = field(
        default_factory=dict, init=False
    )
    """
    The CAS of the perception frame of every pipeline that captured one.
    """

    perception_frame_count: int = field(default=0, init=False)
    """
    How many perception frames :meth:`replace_perception_frame` made current; the CAS of
    the latest one has this as its id.
    """

    def find_cas(self, *, pipeline: PerceptionPipeline) -> CAS:
        """
        :param pipeline: The pipeline whose perception frame is asked for.
        :return: The CAS of the perception frame of `pipeline`.
        :raises NoPerceptionFrameCaptured: If `pipeline` captured no frame yet.
        """
        if pipeline not in self._cas_by_pipeline:
            raise NoPerceptionFrameCaptured(pipeline_name=pipeline.name)
        return self._cas_by_pipeline[pipeline]

    def replace_perception_frame(
        self, *, pipeline: PerceptionPipeline, cas: CAS
    ) -> None:
        """
        Replace the perception frame of `pipeline` with the one of `cas`, giving `cas`
        the next id.

        A node that still works on the CAS it took before keeps working on that one.

        :param pipeline: The pipeline that captured the frame.
        :param cas: The CAS of the new perception frame, filled by its capture.
        """
        self.perception_frame_count += 1
        cas.cas_id = self.perception_frame_count
        self._cas_by_pipeline[pipeline] = cas

    def drop_perception_frame(self, *, pipeline: PerceptionPipeline) -> None:
        """
        Forget the perception frame of `pipeline`, so it has none until its next
        capture.

        :param pipeline: The pipeline whose perception frame is dropped.
        """
        self._cas_by_pipeline.pop(pipeline, None)

    def find_camera_interface(self, *, camera_name: str) -> CameraInterface:
        """
        :param camera_name: The name the camera is held under.
        :return: The interface of the camera named `camera_name`.
        :raises UnknownCamera: If this context holds no camera of that name.
        """
        if camera_name not in self.camera_interfaces:
            raise UnknownCamera(
                camera_name=camera_name,
                known_camera_names=tuple(self.camera_interfaces),
            )
        return self.camera_interfaces[camera_name]
