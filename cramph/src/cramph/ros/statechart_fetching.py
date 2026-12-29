"""
Serving the snapshot of a running statechart to the processes that join it, such as an
inspector, and fetching it there.
"""

from __future__ import annotations

import json
from concurrent.futures import wait
from dataclasses import dataclass, field
from datetime import timedelta
from enum import StrEnum

from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.node import Node as RosNode
from rclpy.service import Service
from std_srvs.srv import Trigger

from cramph.ros.exceptions import StatechartNotServedError
from cramph.statechart_stream import TickedStatechartSynchronizer
from krrood.adapters.json_serializer import JSONData
from krrood.patterns.called_positionally import called_positionally
from krrood_synchronization.messages import Sender

# %% the service


class StatechartServiceName(StrEnum):
    """
    The services the peers of every statechart offer.
    """

    FETCH = "/cramph/fetch_statechart"
    """
    The namespace of the services serving the snapshot of the statechart a peer runs,
    see :class:`StatechartFetchService`.
    """


@dataclass(kw_only=True, frozen=True)
class StatechartFetchService:
    """
    The service a peer serves the snapshot of the statechart it runs on.
    """

    peer: Sender
    """
    The peer offering the service.
    """

    @property
    def service_name(self) -> str:
        """
        The name of the service, unique to :attr:`peer`.
        """
        return (
            f"{StatechartServiceName.FETCH}/"
            f"{self.peer.node_name}_{self.peer.process_id}"
        )


# %% serving


@dataclass(kw_only=True)
class StatechartFetchServer:
    """
    Serves the snapshot of the statechart a ticked copy keeps in step, see
    :meth:`~cramph.statechart_stream.TickedStatechartSynchronizer.request_snapshot`.
    """

    node: RosNode
    """
    The node the service is offered on.
    """

    synchronizer: TickedStatechartSynchronizer
    """
    Keeps the copy whose snapshot is served, and names the peer serving it.
    """

    answer_timeout: timedelta = timedelta(seconds=2)
    """
    How long a request waits for the copy to publish next, which it does between two
    ticks; a copy that no longer ticks answers no request.
    """

    service: Service | None = field(init=False, default=None)
    """
    The service; ``None`` once closed.
    """

    def __post_init__(self) -> None:
        """
        Offer the service, on a callback group of its own, since a request waits for a
        tick.
        """
        self.service = self.node.create_service(
            Trigger,
            StatechartFetchService(peer=self.synchronizer.sender).service_name,
            self.answer_request,
            callback_group=ReentrantCallbackGroup(),
        )

    @called_positionally
    def answer_request(
        self, request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        """
        :param request: The request, which carries nothing.
        :param response: Carries the serialized snapshot as its message, if the copy
            took it within :attr:`answer_timeout`.
        :return: `response`.
        """
        snapshot = self.synchronizer.request_snapshot()
        if not wait([snapshot], timeout=self.answer_timeout.total_seconds()).done:
            snapshot.cancel()
            response.success = False
            return response
        response.success = True
        response.message = json.dumps(snapshot.result())
        return response

    def close(self) -> None:
        """
        Stop offering the service.
        """
        if self.service is not None:
            self.node.destroy_service(self.service)
            self.service = None


# %% fetching


@dataclass(kw_only=True)
class StatechartFetchClient:
    """
    Fetches the snapshot of the statechart a peer runs.
    """

    node: RosNode
    """
    The node the service is called from, which another thread spins.
    """

    timeout: timedelta = timedelta(seconds=5)
    """
    How long to wait for the service and for its answer.
    """

    def fetch_snapshot(self, *, peer: Sender) -> JSONData:
        """
        :return: The serialized snapshot of the statechart `peer` runs, see
            :class:`~cramph.statechart_stream.StatechartSnapshot`.
        :raises StatechartNotServedError: If `peer` serves none within
            :attr:`timeout`.
        """
        client = self.node.create_client(
            Trigger, StatechartFetchService(peer=peer).service_name
        )
        response = None
        if client.wait_for_service(timeout_sec=self.timeout.total_seconds()):
            response = client.call(
                Trigger.Request(), timeout_sec=self.timeout.total_seconds()
            )
        self.node.destroy_client(client)
        if response is None or not response.success:
            raise StatechartNotServedError(peer=peer, timeout=self.timeout)
        return json.loads(response.message)
