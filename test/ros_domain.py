"""
Separating the ROS traffic of test processes that share one machine.
"""

from __future__ import annotations

import fcntl
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from random import SystemRandom

from cognitive_robot_abstract_machine.exceptions import NoFreeRosDomainError

from .pytest_environment import PytestEnvironmentVariable


# %% claim


@dataclass(kw_only=True)
class RosDomainClaim:
    """
    A ROS domain id this process holds, which no other process claiming from the same
    lock directory enters until this process releases it or ends.
    """

    domain_id: int
    """
    The domain id this process communicates in.
    """

    lock_file_descriptor: int
    """
    The open lock file whose lock reserves the domain id.
    """

    def release(self) -> None:
        """
        Give the domain id back, so that other processes may claim it.
        """
        os.close(self.lock_file_descriptor)


# %% ROS domain range


@dataclass(kw_only=True)
class RosDomainRange:
    """
    The ROS domain ids test processes claim theirs from, so that processes running at
    the same time do not receive each other's messages.
    """

    lowest: int = 80
    """
    The lowest domain id a process may claim.
    """

    highest: int = 100
    """
    The highest domain id a process may claim.
    """

    lock_directory: Path = field(
        default_factory=lambda: Path(tempfile.gettempdir()) / "cram_ros_domain_locks"
    )
    """
    Where the lock file of each domain id lives; only processes sharing it stay apart.
    """

    def claim_free_domain(self) -> RosDomainClaim:
        """
        Claim a random domain id of the range that no other process holds, and put this
        process into it.

        :raises NoFreeRosDomainError: When other processes hold every domain id.
        """
        self.lock_directory.mkdir(parents=True, exist_ok=True)
        domain_ids = list(range(self.lowest, self.highest + 1))
        SystemRandom().shuffle(domain_ids)
        for domain_id in domain_ids:
            claim = self.try_claim(domain_id=domain_id)
            if claim is None:
                continue
            os.environ[PytestEnvironmentVariable.ROS_DOMAIN_ID] = str(domain_id)
            return claim
        raise NoFreeRosDomainError(
            lowest=self.lowest,
            highest=self.highest,
            lock_directory=self.lock_directory,
        )

    def try_claim(self, *, domain_id: int) -> RosDomainClaim | None:
        """
        :return: The claim on the domain id, or ``None`` when another process holds it.
        """
        lock_file_descriptor = os.open(
            self.lock_directory / f"{domain_id}.lock", os.O_RDWR | os.O_CREAT
        )
        try:
            fcntl.flock(lock_file_descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            # flock reports a lock another process holds only by raising.
            os.close(lock_file_descriptor)
            return None
        return RosDomainClaim(
            domain_id=domain_id, lock_file_descriptor=lock_file_descriptor
        )
