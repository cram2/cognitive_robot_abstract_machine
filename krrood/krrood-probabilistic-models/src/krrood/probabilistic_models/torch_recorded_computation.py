"""
Computations on torch tensors that are recorded as a CUDA graph and replayed, after a
few calls operation by operation.
"""

from __future__ import annotations

# %% imports
import gc
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from types import TracebackType

import torch
from typing_extensions import Callable

# %% recorded computations


@dataclass(kw_only=True)
class RecordedComputation:
    """
    A computation on arguments of one shape, computed operation by operation for
    :attr:`warm_up_calls` calls, then recorded as a CUDA graph and replayed.
    """

    warm_up_calls: int = 3
    """
    The calls computed operation by operation before the computation is recorded, which
    lets torch, the optimizer and the circuit create their lazily created state.
    """

    calls_computed: int = 0
    """
    The calls computed operation by operation so far.
    """

    graph: torch.cuda.CUDAGraph | None = None
    """
    The recorded computation, ``None`` before it is recorded.
    """

    arguments: tuple[torch.Tensor, ...] = ()
    """
    The arrays the recorded computation reads its arguments from.
    """

    result: torch.Tensor | None = None
    """
    The tensor the recorded computation writes its result to.
    """

    def compute(
        self,
        *,
        computation: Callable[..., torch.Tensor],
        arguments: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        """
        :param computation: The computation operation by operation, called with
            ``arguments=``, which reads no tensor of the host.
        :param arguments: The arguments, of the shape of this computation.
        :return: The result of the computation, a tensor of its own.
        """
        if self.calls_computed < self.warm_up_calls:
            self.calls_computed += 1
            return self.compute_on_side_stream(
                computation=computation, arguments=arguments
            )
        if self.graph is None:
            self.record(computation=computation, arguments=arguments)
        for recorded, array in zip(self.arguments, arguments):
            recorded.copy_(array)
        self.graph.replay()
        return self.result.clone()

    @staticmethod
    def compute_on_side_stream(
        *,
        computation: Callable[..., torch.Tensor],
        arguments: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        """
        Compute operation by operation on a stream of its own, as recording a CUDA graph
        needs of the calls before it.

        :return: The result of the computation.
        """
        side_stream = torch.cuda.Stream()
        side_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side_stream):
            result = computation(arguments=arguments)
        torch.cuda.current_stream().wait_stream(side_stream)
        return result

    def record(
        self,
        *,
        computation: Callable[..., torch.Tensor],
        arguments: tuple[torch.Tensor, ...],
    ) -> None:
        """
        Record the computation on copies of the arguments as :attr:`graph`, without
        computing it, with the garbage collector paused, as freeing another recorded
        graph during the recording invalidates it.
        """
        self.arguments = tuple(array.clone() for array in arguments)
        self.graph = torch.cuda.CUDAGraph()
        with PausedGarbageCollection(), torch.cuda.graph(self.graph):
            self.result = computation(arguments=self.arguments)


@dataclass(kw_only=True)
class PausedGarbageCollection(AbstractContextManager):
    """
    Keeps the garbage collector from running automatically inside the context, and lets
    it run afterwards if it did before.
    """

    was_enabled: bool = field(default=False, init=False)
    """
    Whether the garbage collector ran automatically before the context was entered.
    """

    def __enter__(self) -> PausedGarbageCollection:
        """
        Stop the garbage collector from running automatically.
        """
        self.was_enabled = gc.isenabled()
        gc.disable()
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """
        Let the garbage collector run automatically again if it did before.
        """
        if self.was_enabled:
            gc.enable()
