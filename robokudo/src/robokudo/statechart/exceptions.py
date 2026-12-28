"""
Errors of the nodes and the perception context of a RoboKudo statechart.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from robokudo.exceptions import RoboKudoError

# %% cameras


@dataclass(kw_only=True)
class UnknownCamera(RoboKudoError, LookupError):
    """
    Raised when a node names a camera that the perception context of its statechart does
    not hold.
    """

    camera_name: str
    """
    The name of the camera that was asked for.
    """

    known_camera_names: tuple[str, ...]
    """
    The names of the cameras the perception context holds.
    """

    def error_message(self) -> str:
        return (
            f"No camera is named {self.camera_name!r}; the perception context holds "
            f"{list(self.known_camera_names)}."
        )

    def suggest_correction(self) -> str:
        return (
            "name one of the cameras the perception context holds, or add the camera's "
            "interface to it under this name."
        )


@dataclass(kw_only=True)
class CameraReadAtTheSameTime(RoboKudoError, ValueError):
    """
    Raised when two camera readers of a statechart can read the same camera at the same
    time, so each would take frames the other never sees.
    """

    camera_name: str
    """
    The name of the camera both readers read.
    """

    reader_names: tuple[str, str]
    """
    The names of the two camera readers.
    """

    def error_message(self) -> str:
        return (
            f"The camera readers {list(self.reader_names)} can read the camera "
            f"{self.camera_name!r} at the same time."
        )

    def suggest_correction(self) -> str:
        return (
            "read the camera in one perception pipeline and run everything that works "
            "on its frames in that pipeline, or read it in pipelines that run one after "
            "another."
        )


# %% the CAS of a pipeline


@dataclass(kw_only=True)
class NoCasInPipeline(RoboKudoError, RuntimeError):
    """
    Raised when the CAS of a pipeline is read before its camera reader read a frame in
    the pipeline's current run.
    """

    pipeline_name: str
    """
    The name of the pipeline whose CAS was read.
    """

    def error_message(self) -> str:
        return (
            f"The pipeline {self.pipeline_name!r} read no camera frame yet, so it holds "
            f"no CAS to work on."
        )

    def suggest_correction(self) -> str:
        return (
            "place a camera reader node in the pipeline before the nodes that work on "
            "its CAS."
        )


# %% perception pipelines


@dataclass(kw_only=True)
class NotInPerceptionPipeline(RoboKudoError, LookupError):
    """
    Raised when a perception node belongs to no perception pipeline, so there is no CAS
    it could work on.
    """

    node_name: str
    """
    The name of the node that belongs to no pipeline.
    """

    def error_message(self) -> str:
        return (
            f"The perception node {self.node_name!r} belongs to no perception pipeline."
        )

    def suggest_correction(self) -> str:
        return "place the node inside a perception pipeline that names its camera."


# %% process lifecycle


@dataclass(kw_only=True)
class StatechartProcessAlreadyStarted(RoboKudoError, RuntimeError):
    """
    Raised when a started statechart process is asked to start again.
    """

    def error_message(self) -> str:
        return "The statechart RoboKudo process has already started."

    def suggest_correction(self) -> str:
        return "Close the process before starting it again."


@dataclass(kw_only=True)
class StatechartProcessRunUnavailable(RoboKudoError, RuntimeError):
    """
    Raised when the process holds no compiled chart that is ready to run.
    """

    def error_message(self) -> str:
        return "The statechart RoboKudo process has no run ready."

    def suggest_correction(self) -> str:
        return "Start the process before running it. Close any previous run first."
