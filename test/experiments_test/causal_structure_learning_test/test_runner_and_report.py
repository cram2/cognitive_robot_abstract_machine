"""
Tests for running the benchmark and reporting its results.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from experiments.causal_structure_learning.datasets import Mechanism
from experiments.causal_structure_learning.learners import (
    BenchmarkLearner,
    KnowledgeCondition,
)
from experiments.causal_structure_learning.records import OutputDirectory
from experiments.causal_structure_learning.report import (
    AggregatedCell,
    BenchmarkReport,
    LearnerResults,
    Measurement,
    MeasurementSummary,
    ResultFile,
)
from experiments.causal_structure_learning.runner import BenchmarkRunner, Grid

# %% running


def test_the_quick_grid_writes_one_row_per_run_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    runner = BenchmarkRunner(
        grid=Grid.QUICK,
        learners=[BenchmarkLearner.PETER_CLARK_G_SQUARED],
        output=tmp_path,
        maximum_parallel_runs=2,
    )
    runner.run()
    written = sorted(path.name for path in (tmp_path / OutputDirectory.RUNS).iterdir())
    monkeypatch.setattr(
        BenchmarkRunner,
        "start",
        lambda *args, **kwargs: pytest.fail("a run with a row started again"),
    )

    runner.run()

    assert written == sorted(
        run.row_file(output=tmp_path).name for run in runner.runs()
    )


# %% reporting


def results_of(learner: BenchmarkLearner, adjacency_f1: float) -> LearnerResults:
    """
    :return: Results of one cell of two finished runs with the given mean adjacency F1.
    """
    return LearnerResults(
        learner=learner,
        cells=[
            AggregatedCell(
                learner=learner,
                knowledge=KnowledgeCondition.NONE,
                mechanism=Mechanism.NOISY_OR,
                node_count=6,
                hidden_count=0,
                sample_count=500,
                assumptions_hold=True,
                run_count=2,
                finished_count=2,
                summaries=[
                    MeasurementSummary(
                        measurement=Measurement.ADJACENCY_F1,
                        mean=adjacency_f1,
                        standard_deviation=0.1,
                        count=2,
                    )
                ],
            )
        ],
        paired_values=[],
    )


def test_the_report_writes_one_graph_row_per_learner(tmp_path: Path):
    results = tmp_path / "results"
    for learner, adjacency_f1 in zip(BenchmarkLearner, (0.5, 0.75)):
        results_of(learner, adjacency_f1).write(
            path=results / f"{learner.name.lower()}{ResultFile.LEARNER_SUFFIX}"
        )

    BenchmarkReport(runs=tmp_path / OutputDirectory.RUNS, results=results).write()

    graph_table = (results / ResultFile.RESULTS).read_text().split("## ")[1]
    assert graph_table.strip().splitlines()[-2:] == [
        "| Peter Clark G Squared | None | Noisy Or | 500 | 2/2 | 0.5 ± 0.1 | -- | -- |",
        "| Greedy Equivalence Search Bayesian Dirichlet | None | Noisy Or | 500 | 2/2 "
        "| 0.75 ± 0.1 | -- | -- |",
    ]
