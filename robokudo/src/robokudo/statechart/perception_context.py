"""
The context extension that holds the cameras the perception pipelines of a RoboKudo
statechart read and the CAS of each pipeline, which its camera reader fills from the
camera's latest frame.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field

from cramph.context import ContextExtension
from typing_extensions import TYPE_CHECKING

from robokudo.cas import CAS
from robokudo.statechart.exceptions import NoCasInPipeline, UnknownCamera

if TYPE_CHECKING:
    from robokudo.io.camera_interface import CameraInterface
    from robokudo.statechart.nodes import PerceptionPipeline

# %% perception context


@dataclass(kw_only=True)
class PerceptionContext(ContextExtension):
    """
    Holds the cameras the perception pipelines of a statechart read and the CAS of each
    pipeline, which its camera reader replaces with one filled from a new camera frame.
    A pipeline holds no CAS until its camera reader read the first frame.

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
    The CAS of every pipeline that holds one.
    """

    cas_count: int = field(default=0, init=False)
    """
    How many CAS :meth:`replace_cas` gave a pipeline; the latest one has this as its id.
    """

    def find_cas(self, *, pipeline: PerceptionPipeline) -> CAS:
        """
        :param pipeline: The pipeline whose CAS is asked for.
        :return: The CAS of `pipeline`.
        :raises NoCasInPipeline: If `pipeline` holds no CAS yet.
        """
        if pipeline not in self._cas_by_pipeline:
            raise NoCasInPipeline(pipeline_name=pipeline.name)
        return self._cas_by_pipeline[pipeline]

    def replace_cas(self, *, pipeline: PerceptionPipeline, cas: CAS) -> None:
        """
        Replace the CAS of `pipeline` with `cas`, giving `cas` the next id.

        A node that still works on the CAS it took before keeps working on that one.

        :param pipeline: The pipeline whose camera reader filled `cas`.
        :param cas: The new CAS, filled from a new camera frame.
        """
        self.cas_count += 1
        cas.cas_id = self.cas_count
        self._cas_by_pipeline[pipeline] = cas

    def drop_cas(self, *, pipeline: PerceptionPipeline) -> None:
        """
        Forget the CAS of `pipeline`, so it holds none until its camera reader reads the
        next frame.

        :param pipeline: The pipeline whose CAS is dropped.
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
