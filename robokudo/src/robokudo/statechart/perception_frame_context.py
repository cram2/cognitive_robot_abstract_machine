"""
The context extension that holds the cameras the nodes of a RoboKudo statechart capture
frames from and the perception frame they work on: the CAS of the latest capture.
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

# %% perception frame context


@dataclass(kw_only=True)
class PerceptionFrameContext(ContextExtension):
    """
    Holds the cameras the nodes of a statechart can capture frames from and the current
    perception frame, which the node that captures a frame replaces. There is no
    perception frame until the first capture.

    .. note:: The camera interfaces and the CAS live in the process that ticks the
        statechart and are never serialized with it; a node only names its camera.
    """

    camera_interfaces: dict[str, CameraInterface]
    """
    The interface of every camera the nodes can capture frames from, under the camera's
    name.
    """

    _cas: CAS | None = field(default=None, init=False)
    """
    The CAS of the current perception frame; :obj:`None` until the first capture.
    """

    perception_frame_count: int = field(default=0, init=False)
    """
    How many perception frames :meth:`replace_perception_frame` made current; the CAS of
    the latest one has this as its id.
    """

    @property
    def cas(self) -> CAS:
        """
        :return: The CAS of the current perception frame.
        :raises NoPerceptionFrameCaptured: If no frame was captured yet.
        """
        if self._cas is None:
            raise NoPerceptionFrameCaptured()
        return self._cas

    def replace_perception_frame(self, *, cas: CAS) -> None:
        """
        Replace the current perception frame with the one of `cas`, giving `cas` the
        next id.

        A node that still works on the CAS it took before keeps working on that one.

        :param cas: The CAS of the new perception frame, filled by its capture.
        """
        self.perception_frame_count += 1
        cas.cas_id = self.perception_frame_count
        self._cas = cas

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
