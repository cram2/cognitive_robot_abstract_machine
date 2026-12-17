"""
The version the live publisher reports on every ``/info`` poll.
"""

from __future__ import annotations

import importlib.metadata
from importlib.metadata import PackageNotFoundError

import pytest
from typing_extensions import Iterator, List

import cramera_bridge.live.publisher as publisher_module
from cramera_bridge.live.publisher import (
    DISTRIBUTION,
    SOURCE_VERSION,
    LivePublisher,
    PublisherVersion,
)

POLLS = 5
"""
How often a viewer asks within one test.
"""


@pytest.fixture(autouse=True)
def fresh_lookup() -> Iterator[None]:
    """
    Look the version up anew for the test, and again for the tests after it, which must
    not see what a test made the lookup answer.
    """
    PublisherVersion.text.cache_clear()
    yield
    PublisherVersion.text.cache_clear()


@pytest.fixture
def opened_distributions(monkeypatch) -> List[object]:
    """
    :return: The paths of the distributions whose metadata a lookup opens, filled while
        the test runs.
    """
    paths = []
    opened = importlib.metadata.PathDistribution.__init__

    def record(self, path):
        paths.append(path)
        opened(self, path)

    monkeypatch.setattr(importlib.metadata.PathDistribution, "__init__", record)
    return paths


def test_a_publisher_not_installed_reports_the_source_trees_version(monkeypatch):
    def not_installed(name):
        raise PackageNotFoundError(name)

    monkeypatch.setattr(publisher_module, "version", not_installed)
    assert PublisherVersion().text() == SOURCE_VERSION


def test_the_version_is_looked_up_once(monkeypatch, locations):
    asked = []

    def installed(name):
        asked.append(name)
        return "7.8.9"

    monkeypatch.setattr(publisher_module, "version", installed)
    publisher = LivePublisher(locations=locations)
    for _ in range(POLLS):
        assert PublisherVersion().text() == "7.8.9"
        assert publisher.info().publisher == f"{DISTRIBUTION} 7.8.9"
    assert asked == [DISTRIBUTION]


def test_the_lookup_opens_only_the_publishers_own_distribution(
    monkeypatch, opened_distributions
):
    def scan():
        raise AssertionError("every installed distribution was scanned")

    monkeypatch.setattr(importlib.metadata, "distributions", scan)
    for _ in range(POLLS):
        PublisherVersion().text()
    assert len(opened_distributions) <= 1
    assert all(
        path.name.lower().startswith(DISTRIBUTION.replace("-", "_"))
        for path in opened_distributions
    )
