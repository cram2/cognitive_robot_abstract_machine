"""
Fixtures shared by the synchronization tests: processes that publish and receive counter
readings.
"""

from __future__ import annotations

import pytest

from krrood_synchronization.messages import MessageOrigin, Sender

from .dataset.counter_peers import CounterPeer

# %% processes


@pytest.fixture
def sender() -> CounterPeer:
    """
    A process that publishes counter readings.
    """
    return CounterPeer(
        own_origin=MessageOrigin(sender=Sender(node_name="sender", process_id=1))
    )


@pytest.fixture
def receiver() -> CounterPeer:
    """
    A process that receives the readings of others.
    """
    return CounterPeer(
        own_origin=MessageOrigin(sender=Sender(node_name="receiver", process_id=2))
    )
