"""
Exercise cancellation and resource ownership while waiting for a served world.
"""

from __future__ import annotations

# %% Imports
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from threading import Event
from unittest.mock import Mock

import pytest
from rclpy.node import Node
from semantic_digital_twin.adapters.ros.exceptions import (
    WorldFetchCancelled,
    WorldFetchTimedOut,
)
from semantic_digital_twin.adapters.ros.world_fetcher import (
    FetchWorldServer,
    fetch_world_snapshot_json,
    find_world_fetcher_service,
    join_shared_world,
)
from semantic_digital_twin.world import World


# %% Discovery and service availability


def test_cancelled_discovery_does_not_report_a_missing_world(
    *, rclpy_node: Node
) -> None:
    """
    An outstanding stop request takes precedence over an expired discovery timeout.
    """
    stop = Event()
    stop.set()
    with pytest.raises(WorldFetchCancelled):
        find_world_fetcher_service(
            rclpy_node, timeout_seconds=0, stop_requested=stop.is_set
        )


def test_service_timeout_releases_client(
    *, rclpy_node: Node, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    A service that disappears after discovery leaves no client on the caller's node.
    """
    original_clients = tuple(rclpy_node.clients)
    server = FetchWorldServer(node=rclpy_node, world=World())
    try:
        assert find_world_fetcher_service(rclpy_node) == server.service_name
        monkeypatch.setattr(
            "rclpy.client.Client.service_is_ready", Mock(return_value=False)
        )
        with pytest.raises(WorldFetchTimedOut) as failure:
            fetch_world_snapshot_json(rclpy_node, timeout_seconds=0)
        assert failure.value.service_name == server.service_name
        assert tuple(rclpy_node.clients) == original_clients
    finally:
        server.close()


# %% In-flight service requests


@dataclass(kw_only=True)
class ServerHoldingResponse(FetchWorldServer):
    """
    Hold the snapshot until the test has inspected the cancelled join.
    """

    requested: Event = field(default_factory=Event, init=False)
    """
    The service has received the request and is preparing the snapshot.
    """

    release: Event = field(default_factory=Event, init=False)
    """
    The server may return the snapshot and resume processing other callbacks.
    """

    def get_payload_as_json(self) -> str:
        """
        Delay :meth:`FetchWorldServer.get_payload_as_json` until the caller stops
        waiting.
        """
        self.requested.set()
        self.release.wait(timeout=15)
        return super().get_payload_as_json()


def test_cancelled_join_releases_resources_before_the_server_replies(
    *, rclpy_node: Node
) -> None:
    """
    Cancellation releases the temporary client and world subscriptions while the service
    is still processing the request.
    """
    server = ServerHoldingResponse(node=rclpy_node, world=World())
    original_clients = tuple(rclpy_node.clients)
    original_subscriptions = tuple(rclpy_node.subscriptions)
    stop = Event()
    with ThreadPoolExecutor(max_workers=1) as worker:
        pending = worker.submit(
            join_shared_world,
            rclpy_node,
            timeout_seconds=10,
            stop_requested=stop.is_set,
        )
        try:
            assert server.requested.wait(timeout=5)
            stop.set()
            with pytest.raises(WorldFetchCancelled):
                pending.result(timeout=2)
            assert tuple(rclpy_node.clients) == original_clients
            assert tuple(rclpy_node.subscriptions) == original_subscriptions
        finally:
            server.release.set()

    try:
        assert fetch_world_snapshot_json(rclpy_node) == json.loads(
            server.get_payload_as_json()
        )
        assert tuple(rclpy_node.clients) == original_clients
    finally:
        server.close()
