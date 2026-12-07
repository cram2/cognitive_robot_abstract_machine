"""
Errors of the nodes and the perception frame context of a RoboKudo statechart.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from robokudo.exceptions import RoboKudoError

# %% cameras


@dataclass(kw_only=True)
class UnknownCamera(RoboKudoError, LookupError):
    """
    Raised when a node names a camera that the perception frame context of its
    statechart does not hold.
    """

    camera_name: str
    """
    The name of the camera that was asked for.
    """

    known_camera_names: tuple[str, ...]
    """
    The names of the cameras the perception frame context holds.
    """

    def error_message(self) -> str:
        return (
            f"No camera is named {self.camera_name!r}; the perception frame context "
            f"holds {list(self.known_camera_names)}."
        )

    def suggest_correction(self) -> str:
        return (
            "name one of the cameras the perception frame context holds, or add the "
            "camera's interface to it under this name."
        )


# %% perception frames


@dataclass(kw_only=True)
class NoPerceptionFrameCaptured(RoboKudoError, RuntimeError):
    """
    Raised when the perception frame of a pipeline is read before the pipeline captured
    one in its current run.
    """

    pipeline_name: str
    """
    The name of the pipeline whose perception frame was read.
    """

    def error_message(self) -> str:
        return (
            f"The pipeline {self.pipeline_name!r} captured no perception frame yet, so "
            f"there is no CAS to work on."
        )

    def suggest_correction(self) -> str:
        return (
            "place a camera reader node in the pipeline before the nodes that work on "
            "its perception frame."
        )


# %% perception pipelines


@dataclass(kw_only=True)
class NotInPerceptionPipeline(RoboKudoError, LookupError):
    """
    Raised when a perception node belongs to no perception pipeline, so there is no
    perception frame it could work on.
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
