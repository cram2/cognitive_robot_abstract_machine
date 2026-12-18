"""
The lock the live publisher holds while it reads or writes the world.

semantic_digital_twin calls a world's state and model change callbacks while it holds
the world's own lock, which it documents as the outermost lock of its codebase, so the
publisher's callbacks take the publisher's lock inside the world's. Every other thread
has to take the two in the same order, or it holds the publisher's lock while the
simulation thread holds the world's, and each waits for the other for good.
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

from typing_extensions import TYPE_CHECKING, Iterator, List, Optional

if TYPE_CHECKING:
    from semantic_digital_twin.world import World

# %% lock


@dataclass(eq=False)
class WorldFirstLock:
    """
    The publisher's lock, which takes the lock of the attached world before its own, so
    it is always taken in the order the world's callbacks take it.

    Before a world is attached, it is the publisher's own lock alone. Like both locks it
    takes, it is reentrant.
    """

    own: threading.RLock = field(default_factory=threading.RLock, init=False)
    """
    The publisher's own lock, taken second.
    """

    world_lock: Optional[threading.RLock] = field(default=None, init=False)
    """
    The attached world's lock, taken first; None before a world is attached.
    """

    held: threading.local = field(default_factory=threading.local, init=False)
    """
    Per thread, the world's lock each acquisition holding this lock took, innermost
    last, so a release lets go of the lock its acquisition took even when another world
    was attached meanwhile.
    """

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        """
        Take the attached world's lock, then the publisher's own.

        :param blocking: Whether to wait for the locks.
        :param timeout: The longest wait for both together in seconds, or -1 to wait as
            long as it takes.
        :return: Whether both are held, as :meth:`threading.RLock.acquire` reports it.
        """
        deadline = None if timeout < 0 else time.monotonic() + timeout
        while True:
            world_lock = self.world_lock
            if world_lock is not None and not world_lock.acquire(
                blocking, self.remaining(blocking, deadline)
            ):
                return False
            if not self.own.acquire(blocking, self.remaining(blocking, deadline)):
                if world_lock is not None:
                    world_lock.release()
                return False
            if world_lock is self.world_lock:
                self.taken().append(world_lock)
                return True
            # a world was attached while this thread waited for the publisher's lock
            self.own.release()
            if world_lock is not None:
                world_lock.release()

    def release(self) -> None:
        """
        Release the publisher's own lock, then the world's lock the matching acquisition
        took.
        """
        world_lock = self.taken().pop()
        self.own.release()
        if world_lock is not None:
            world_lock.release()

    def __enter__(self) -> WorldFirstLock:
        self.acquire()
        return self

    def __exit__(self, *exception: object) -> None:
        self.release()

    @contextmanager
    def attaching(self, world: World) -> Iterator[None]:
        """
        Hold this lock while a world is attached, taking that world's lock first, and
        take that world's lock first from then on.

        :param world: The world being attached.
        """
        world_lock = world.state.world_lock
        with world_lock, self:
            self.world_lock = world_lock
            yield

    def taken(self) -> List[Optional[threading.RLock]]:
        """
        :return: The world's locks the calling thread's acquisitions took, innermost
            last.
        """
        if not hasattr(self.held, "locks"):
            self.held.locks = []
        return self.held.locks

    @staticmethod
    def remaining(blocking: bool, deadline: Optional[float]) -> float:
        """
        :param blocking: Whether the acquisition waits.
        :param deadline: When the wait ends on the monotonic clock, or None for no end.
        :return: The timeout the next lock is taken with: -1 for no end, as a lock that
            does not wait takes no timeout either.
        """
        if not blocking or deadline is None:
            return -1
        return max(0.0, deadline - time.monotonic())
