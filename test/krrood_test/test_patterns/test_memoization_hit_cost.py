"""
What a call costs whose result :func:`krrood.patterns.caching.memoize` has cached.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from types import FrameType

from typing_extensions import Any

from krrood.patterns.caching import memoize

# %% mimic


@dataclass(kw_only=True, eq=False)
class AddingOwner:
    """
    An owner of a memoized method that takes keyword arguments.
    """

    @memoize
    def add(self, *, first: int, second: int) -> int:
        """
        :return: The sum of both numbers.
        """
        return first + second


# %% a cached result is looked up without further Python calls


def test_a_cached_call_runs_no_python_function_but_the_wrapper() -> None:
    owner = AddingOwner()
    owner.add(first=1, second=2)
    called_functions = []

    def record_call(frame: FrameType, event: str, _: Any) -> None:
        if event == "call":
            called_functions.append(frame.f_code)

    profile_before = sys.getprofile()
    sys.setprofile(record_call)
    result = owner.add(first=1, second=2)
    sys.setprofile(profile_before)

    assert result == 3
    assert called_functions == [AddingOwner.add.__code__]
