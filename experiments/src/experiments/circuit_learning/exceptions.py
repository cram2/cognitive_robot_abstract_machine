"""
Exceptions of the circuit learning benchmark.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass

from krrood.exceptions import DataclassException
from typing_extensions import TYPE_CHECKING

if TYPE_CHECKING:
    from experiments.circuit_learning.methods import BenchmarkMethod
    from experiments.circuit_learning.records import BenchmarkRun

# %% exceptions


@dataclass(kw_only=True)
class NoShareForRunError(DataclassException, RuntimeError):
    """
    Exception raised when a run needs a kind of share of the machine of which the
    benchmark has none, so it could never start.
    """

    runs: list[BenchmarkRun]
    """
    The runs that could never start.
    """

    def error_message(self) -> str:
        keys = ", ".join(run.key for run in self.runs)
        return f"No share of the machine can carry out the runs {keys}."

    def suggest_correction(self) -> str:
        return (
            "Give the benchmark at least one share of the GPU for runs on the GPU and "
            "one share of the processor cores for runs on the processor cores."
        )


@dataclass(kw_only=True)
class UnnamedEnsembleError(DataclassException, ValueError):
    """
    Exception raised when an ensemble wraps a method for whose ensembles of that kind
    the benchmark has no name, so its runs could not be recorded.
    """

    method: BenchmarkMethod
    """
    The wrapped method.
    """

    ensemble_name: str
    """
    The name the ensemble would have.
    """

    def error_message(self) -> str:
        return (
            f"The benchmark has no learning method named {self.ensemble_name!r} for an "
            f"ensemble of {self.method.name}."
        )

    def suggest_correction(self) -> str:
        return (
            "Add a member for the ensemble to LearningMethod, its value derived from the "
            "wrapped method's member and the ensemble kind."
        )


@dataclass(kw_only=True)
class ChunkTooLargeForMemoryError(DataclassException, MemoryError):
    """
    Exception raised when the log-likelihood of not even a single row fits in the free
    memory of the device.
    """

    free_bytes: int
    """
    The bytes free on the device.
    """

    bytes_per_row: float
    """
    The bytes the log-likelihood of a chunk needs per row.
    """

    def error_message(self) -> str:
        return (
            f"The log-likelihood needs {self.bytes_per_row:.0f} bytes per row, but "
            f"only {self.free_bytes} bytes are free."
        )

    def suggest_correction(self) -> str:
        return "Free memory on the device, or evaluate a smaller circuit."
