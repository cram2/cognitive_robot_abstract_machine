"""
What the processes of a test run read about the run they belong to.
"""

from __future__ import annotations

import os
from enum import StrEnum


class PytestEnvironmentVariable(StrEnum):
    """
    Environment variables the processes of a run read.
    """

    XDIST_WORKER = "PYTEST_XDIST_WORKER"
    """
    Names the xdist worker a process is; absent in the controller.
    """

    ROS_DOMAIN_ID = "ROS_DOMAIN_ID"
    """
    The ROS domain a process communicates in; ROS reads it when it starts.
    """

    ROS_AUTOMATIC_DISCOVERY_RANGE = "ROS_AUTOMATIC_DISCOVERY_RANGE"
    """
    Which hosts a process discovers other ROS processes on; ROS reads it when it starts.
    """

    ORM_BUILD = "CRAM_ORM_BUILD"
    """
    Names when the run builds the ORM interfaces, for runs that state no ``--orm-build``
    on their command line; absent, a run builds what is outdated.
    """

    CONTINUOUS_INTEGRATION = "CI"
    """
    Set to ``true`` by a continuous-integration run, where every simulator-backed test
    runs; absent on a developer's own machine.
    """


def runs_in_continuous_integration() -> bool:
    """
    :return: Whether this is a continuous-integration run.
    """
    return (
        os.environ.get(
            PytestEnvironmentVariable.CONTINUOUS_INTEGRATION, "false"
        ).lower()
        == "true"
    )
