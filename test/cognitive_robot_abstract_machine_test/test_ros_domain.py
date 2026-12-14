"""
The ROS domain a test process claims, so that processes on one machine stay apart.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from cognitive_robot_abstract_machine.exceptions import NoFreeRosDomainError

from ..pytest_environment import PytestEnvironmentVariable
from ..ros_domain import RosAutomaticDiscoveryRange, RosDomainRange


# %% fixtures


@pytest.fixture
def domain_range(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RosDomainRange:
    """
    A range of three domain ids whose locks no other process shares, in a process whose
    ROS domain and discovery range the test may change.
    """
    monkeypatch.setenv(PytestEnvironmentVariable.ROS_DOMAIN_ID, "0")
    monkeypatch.setenv(
        PytestEnvironmentVariable.ROS_AUTOMATIC_DISCOVERY_RANGE, "SUBNET"
    )
    return RosDomainRange(lowest=80, highest=82, lock_directory=tmp_path)


# %% claiming


def test_claim_puts_process_into_claimed_domain(domain_range: RosDomainRange) -> None:
    claim = domain_range.claim_free_domain()

    assert domain_range.lowest <= claim.domain_id <= domain_range.highest
    assert os.environ[PytestEnvironmentVariable.ROS_DOMAIN_ID] == str(claim.domain_id)
    claim.release()


def test_claim_discovers_only_this_machine(domain_range: RosDomainRange) -> None:
    claim = domain_range.claim_free_domain()

    assert (
        os.environ[PytestEnvironmentVariable.ROS_AUTOMATIC_DISCOVERY_RANGE]
        == RosAutomaticDiscoveryRange.LOCALHOST
    )
    claim.release()


def test_release_restores_replaced_environment(domain_range: RosDomainRange) -> None:
    environment_before_claim = dict(os.environ)
    claim = domain_range.claim_free_domain()

    claim.release()

    assert dict(os.environ) == environment_before_claim


def test_release_unsets_variables_that_were_unset(
    domain_range: RosDomainRange, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(PytestEnvironmentVariable.ROS_AUTOMATIC_DISCOVERY_RANGE)
    claim = domain_range.claim_free_domain()

    claim.release()

    assert PytestEnvironmentVariable.ROS_AUTOMATIC_DISCOVERY_RANGE not in os.environ


def test_claims_take_distinct_domains_until_none_is_free(
    domain_range: RosDomainRange,
) -> None:
    claims = [domain_range.claim_free_domain() for _ in range(3)]

    with pytest.raises(NoFreeRosDomainError):
        domain_range.claim_free_domain()
    assert {claim.domain_id for claim in claims} == set(
        range(domain_range.lowest, domain_range.highest + 1)
    )
    for claim in claims:
        claim.release()


def test_released_domain_can_be_claimed_again(
    domain_range: RosDomainRange,
) -> None:
    claims = [domain_range.claim_free_domain() for _ in range(3)]
    released = claims.pop()
    released.release()

    reclaimed = domain_range.claim_free_domain()

    assert reclaimed.domain_id == released.domain_id
    for claim in [*claims, reclaimed]:
        claim.release()
