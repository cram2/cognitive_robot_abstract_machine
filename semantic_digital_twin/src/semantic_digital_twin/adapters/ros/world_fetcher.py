"""
Serving a world to other processes, and finding, fetching or joining a world another
process serves.
"""

from __future__ import annotations

# %% Imports

import json
from contextlib import ExitStack
from dataclasses import dataclass, field
from time import monotonic, sleep

from krrood.patterns.called_positionally import called_positionally
from rclpy.node import Node
from rclpy.service import Service
from std_srvs.srv import Trigger
from typing_extensions import Any, Callable

from semantic_digital_twin.adapters.ros.exceptions import (
    WorldFetchCancelled,
    WorldFetchTimedOut,
)
from semantic_digital_twin.adapters.world_entity_kwargs_tracker import (
    WorldEntityWithIDKwargsTracker,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.adapters.ros.messages import WorldModelSnapshot
from semantic_digital_twin.adapters.ros.ros2_node import HasROS2Node
from semantic_digital_twin.adapters.ros.world_synchronizer import WorldSynchronizer


# %% World server


@dataclass(kw_only=True)
class FetchWorldServer(HasROS2Node):
    """
    A ros service that allows other processes to fetch the entire world modification
    list from this world.

    The modification list is sent via a JSON string message.
    """

    world: World
    """
    The world to fetch modifications from.
    """

    service_name: str = "/semantic_digital_twin/fetch_world"
    """
    The name of the service.
    """

    service: Service | None = field(default=None, init=False)
    """
    The ROS service object.
    """

    def __post_init__(self):
        """
        Initialize the ROS service.
        """
        self.service = self.node.create_service(
            Trigger, self.service_name, self.service_callback
        )

    @called_positionally
    def service_callback(self, request: Trigger.Request, response: Trigger.Response):
        """
        Handle service requests to fetch the world modification list.

        :param request: The service request (empty for Trigger service).
        :param response: The service response containing success status and message.
        :return: The populated response.
        """
        # Return a payload that contains both the modification blocks and the current state snapshot
        modifications_json = self.get_payload_as_json()
        response.success = True
        response.message = modifications_json
        return response

    def get_modifications_as_json(self) -> str:
        """
        Serialize all world modification blocks to JSON.

        :return: JSON string containing all modification blocks.
        """
        modifications_list = [
            block.to_json()
            for block in self.world.get_world_model_manager().model_modification_blocks
        ]
        return json.dumps(modifications_list)

    def get_payload_as_json(self) -> str:
        """
        Serialize the served world as a :class:`WorldModelSnapshot`, naming the stream
        positions the world contains.
        """
        model_manager = self.world.get_world_model_manager()
        # Every modification that ended before the snapshot has been published once its
        # turn in the publication order is free, so the positions match the content.
        with self.world._world_lock, model_manager.publishing_in_order():
            snapshot = WorldModelSnapshot(
                modifications=list(model_manager.model_modification_blocks),
                ids=list(self.world.state.keys()),
                states=list(self.world.state.positions),
                stream_positions=[
                    position
                    for synchronizer in WorldSynchronizer.all_callbacks_of_this_type_from_world(
                        world=self.world
                    )
                    for position in synchronizer.contained_positions
                ],
            )

        return json.dumps(snapshot.to_json())

    def close(self):
        """
        Clean up the service.
        """
        if self.service is not None:
            self.node.destroy_service(self.service)
            self.service = None


# %% World discovery and fetch


@dataclass(kw_only=True)
class NoServiceFoundError(Exception):
    """
    Raised when no world fetcher service with the given suffix is found in the ROS 2
    network.
    """

    service_suffix: str


@dataclass(kw_only=True, frozen=True)
class _WorldFetchWait:
    """
    Keep world service waits bounded and responsive to a caller's stop request.
    """

    deadline: float
    """
    Monotonic time at which the fetch expires.
    """

    stop_requested: Callable[[], bool] | None
    """
    Whether the caller no longer needs the world.
    """

    poll_interval: float = 0.1
    """
    Maximum interval between checks for a stop request.
    """

    def check_cancelled(self) -> None:
        """
        Raise when the caller has stopped waiting.
        """
        if self.stop_requested is not None and self.stop_requested():
            raise WorldFetchCancelled()

    def wait_to_retry(self) -> bool:
        """
        Give ROS time to make progress while there is time for another check.
        """
        self.check_cancelled()
        remaining = self.deadline - monotonic()
        if remaining <= 0:
            return False
        sleep(min(self.poll_interval, remaining))
        return True

    def wait_until(self, *, ready: Callable[[], bool]) -> bool:
        """
        Check readiness until it holds, the deadline expires, or the caller stops.

        :param ready: Predicate indicating that the pending ROS operation has completed.
        """
        self.check_cancelled()
        while not ready():
            if not self.wait_to_retry():
                return False
        self.check_cancelled()
        return True


def find_world_fetcher_service(
    node: Node,
    service_suffix: str = "fetch_world",
    timeout_seconds: float = 10.0,
    *,
    stop_requested: Callable[[], bool] | None = None,
) -> str | None:
    """
    Find a WorldFetcher service in the ROS2 network.

    :param node: The ROS2 node to use for discovery.
    :param service_suffix: The suffix (last part behind '/') of the WorldFetcher
        services to look for.
    :param timeout_seconds: How long to wait for a service to be discovered.
    :param stop_requested: Whether to stop waiting and raise
        :class:`WorldFetchCancelled`.
    :return: The name of the first WorldFetcher service discovered, or None if none was
        discovered within ``timeout_seconds``.
    """
    wait = _WorldFetchWait(
        deadline=monotonic() + timeout_seconds, stop_requested=stop_requested
    )
    while True:
        wait.check_cancelled()
        matching_services = [
            name
            for name, srv_type in node.get_service_names_and_types()
            if name.endswith(service_suffix) and srv_type == ["std_srvs/srv/Trigger"]
        ]
        if matching_services:
            return matching_services[0]
        if not wait.wait_to_retry():
            return None


def fetch_world_snapshot_json(
    node: Node,
    service_suffix: str = "fetch_world",
    timeout_seconds: float = 10.0,
    *,
    stop_requested: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """
    Fetch the snapshot of the world the first WorldFetcher service found serves.

    :param node: The ROS2 node to use for communication.
    :param service_suffix: The suffix (last part behind '/') of the WorldFetcher
        services to look for.
    :param timeout_seconds: Maximum time to wait for service availability and response.
    :param stop_requested: Whether to cancel discovery or snapshot retrieval.
    :return: The serialized :class:`WorldModelSnapshot`.
    """
    wait = _WorldFetchWait(
        deadline=monotonic() + timeout_seconds, stop_requested=stop_requested
    )
    chosen_service = find_world_fetcher_service(
        node, service_suffix, timeout_seconds, stop_requested=stop_requested
    )
    if chosen_service is None:
        raise NoServiceFoundError(service_suffix=service_suffix)
    with ExitStack() as cleanup:
        client = node.create_client(Trigger, chosen_service)
        cleanup.callback(node.destroy_client, client)
        if not wait.wait_until(ready=client.service_is_ready):
            raise WorldFetchTimedOut(
                service_name=chosen_service, timeout_seconds=timeout_seconds
            )
        response = client.call_async(Trigger.Request())
        cleanup.callback(client.remove_pending_request, response)
        if not wait.wait_until(ready=response.done):
            raise WorldFetchTimedOut(
                service_name=chosen_service, timeout_seconds=timeout_seconds
            )
        return json.loads(response.result().message)


def fetch_world_from_service(
    node: Node,
    service_suffix: str = "fetch_world",
    timeout_seconds: float = 10.0,
) -> World:
    """
    Fetch a world from any WorldFetcher Service.

    The fetched world is not kept in step with the served one; :func:`join_shared_world`
    does that.

    :param node: The ROS2 node to use for communication.
    :param service_suffix: The suffix (last part behind '/') of the WorldFetcher
        services to look for.
    :param timeout_seconds: Maximum time to wait for service availability and response.
    :return: The fetched world.
    """
    world = World()
    WorldModelSnapshot.apply_to_json_snapshot_to_world(
        world=world,
        json_data=fetch_world_snapshot_json(node, service_suffix, timeout_seconds),
        **WorldEntityWithIDKwargsTracker.from_world(world=world).create_kwargs(),
    )
    return world


def join_shared_world(
    node: Node,
    service_suffix: str = "fetch_world",
    timeout_seconds: float = 10.0,
    *,
    stop_requested: Callable[[], bool] | None = None,
) -> World:
    """
    Fetch the world a WorldFetcher service serves and keep it in step with the served
    world through a :class:`WorldSynchronizer`, see
    :meth:`WorldSynchronizer.from_world`. No update published while the world is fetched
    is lost or applied twice, and taking in the fetched world is not published.

    :param node: The ROS2 node to use for communication.
    :param service_suffix: The suffix (last part behind '/') of the WorldFetcher
        services to look for.
    :param timeout_seconds: Maximum time to wait for service availability and response.
    :param stop_requested: Whether to cancel discovery or snapshot retrieval.
    :return: The joined world.
    """
    world = World()
    synchronizer = WorldSynchronizer(
        node=node, _world=world, defer_incoming_updates=True
    )
    with ExitStack() as closing_on_failure:
        closing_on_failure.callback(synchronizer.close)
        snapshot_json = fetch_world_snapshot_json(
            node, service_suffix, timeout_seconds, stop_requested=stop_requested
        )
        synchronizer.pause()
        WorldModelSnapshot.apply_to_json_snapshot_to_world(
            world=world,
            json_data=snapshot_json,
            **WorldEntityWithIDKwargsTracker.from_world(world=world).create_kwargs(),
        )
        synchronizer.update_previous_world_state()
        synchronizer.resume()
        for position in WorldModelSnapshot.stream_positions_from_json(
            json_data=snapshot_json
        ):
            synchronizer.record_applied(position=position)
        synchronizer.stop_deferring_incoming_updates()
        closing_on_failure.pop_all()
    return world
