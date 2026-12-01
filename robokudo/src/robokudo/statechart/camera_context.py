"""
The context extension that holds the cameras the nodes of a RoboKudo statechart read
frames from.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field

from cramph.context import ContextExtension
from typing_extensions import TYPE_CHECKING

from robokudo.statechart.exceptions import UnknownCamera

if TYPE_CHECKING:
    from robokudo.io.camera_interface import CameraInterface

# %% camera context


@dataclass(kw_only=True)
class CameraContext(ContextExtension):
    """
    Holds the interfaces of the cameras of a RoboKudo process, each under the name a
    node reading that camera gives.

    .. note:: The camera interfaces live in the process that ticks the statechart and
        are never serialized with it; a node only names its camera.
    """

    camera_interfaces: dict[str, CameraInterface] = field(default_factory=dict)
    """
    The interface of every camera, under the camera's name.
    """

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
