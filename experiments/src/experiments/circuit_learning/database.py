"""
The database a run of the circuit learning benchmark keeps its records and measured rows
in, shared by every process of the run.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass
from pathlib import Path

from experiments.circuit_learning.records import BenchmarkRun, RunRecord
from experiments.experiment_definitions import ExperimentDatabase
from krrood.probabilistic_models.probabilistic_circuit.tensorized.layered_probabilistic_circuit import (
    LayeredProbabilisticCircuit,
)

# %% database


@dataclass(kw_only=True)
class BenchmarkDatabase(ExperimentDatabase):
    """
    An SQLite database of the runs, circuits and rows of one benchmark.
    """

    def run_records(self) -> list[RunRecord]:
        """
        :return: Every run that ended, in the order they were stored.
        """
        return self.stored(record_type=RunRecord)


# %% trained circuits


@dataclass(kw_only=True)
class TrainedCircuitFiles:
    """
    The circuits training runs learned, one database per run through the ORM of the
    experiments, apart from the measurements, kept for the runs that measure their
    queries.
    """

    directory: Path
    """
    The directory of the files.
    """

    def path(self, *, training_run: BenchmarkRun) -> Path:
        """
        :param training_run: A training run.
        :return: The database of the circuit it learned.
        """
        return self.directory / f"{training_run.key}.sqlite"

    def write(
        self, *, training_run: BenchmarkRun, circuit: LayeredProbabilisticCircuit
    ) -> None:
        """
        :param training_run: The training run that learned the circuit.
        :param circuit: The learned circuit, with host parameters. It replaces the
            circuit an earlier attempt of the run stored.
        """
        path = self.path(training_run=training_run)
        path.unlink(missing_ok=True)
        ExperimentDatabase(path=path).store(records=[circuit])

    def read(self, *, training_run: BenchmarkRun) -> LayeredProbabilisticCircuit:
        """
        :param training_run: A training run that finished.
        :return: The circuit it learned.
        """
        [circuit] = ExperimentDatabase(
            path=self.path(training_run=training_run)
        ).stored(record_type=LayeredProbabilisticCircuit)
        return circuit
