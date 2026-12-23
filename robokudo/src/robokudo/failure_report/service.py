"""
The ROS service that writes a failure report of a running analysis engine on request.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass, field

from rclpy.node import Node
from rclpy.service import Service
from std_srvs.srv import Trigger

from krrood.patterns.called_positionally import called_positionally
from robokudo.failure_report.reporter import FailureReporter

# %% Service


@dataclass(kw_only=True, eq=False)
class FailureReportService:
    """
    Serves a :class:`std_srvs.srv.Trigger` service on :attr:`node` that writes a failure
    report with :attr:`reporter`, answering with the path of its archive, until
    :meth:`close`.
    """

    node: Node
    """
    The node the service is served on.
    """

    reporter: FailureReporter
    """
    The reporter that writes the requested reports.
    """

    service_name: str = "~/create_failure_report"
    """
    The name of the service, relative to :attr:`node` when it starts with ``~``.
    """

    service: Service = field(init=False, repr=False)
    """
    The service while it is served.
    """

    def __post_init__(self) -> None:
        """
        Start serving the service.
        """
        self.service = self.node.create_service(
            Trigger, self.service_name, self.write_requested_report
        )

    @called_positionally
    def write_requested_report(
        self, request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        """
        Write a report, whether or not anything failed.

        The answer comes as soon as the archive is decided on, without waiting for the
        report to be written; the archive appears at its path once complete.

        :return: The response, with the path of the archive as its message if a report
            is written, unsuccessful otherwise.
        """
        archive_path = self.reporter.write_report()
        if archive_path is None:
            response.success = False
            response.message = (
                f"No failure report written to {self.reporter.report_directory}; "
                "the log of RoboKudo says why."
            )
            return response
        response.success = True
        response.message = str(archive_path)
        return response

    def close(self) -> None:
        """
        Stop serving the service.
        """
        self.node.destroy_service(self.service)
