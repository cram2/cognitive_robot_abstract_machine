"""
Tests for running the benchmark into its database and reporting its rows.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from krrood.probabilistic_models.seed_sequence import ComparableSeedSequence

from experiments.causal_structure_learning.datasets import (
    DatasetSpecification,
    Mechanism,
)
from experiments.causal_structure_learning.learners import (
    BenchmarkLearner,
    KnowledgeCondition,
)
from experiments.causal_structure_learning.metrics import (
    GraphScores,
    IdentificationShares,
    InterventionalErrors,
)
from experiments.causal_structure_learning.records import StructureLearningRun
from experiments.causal_structure_learning.report import BenchmarkReport
from experiments.causal_structure_learning.rows import RefusalReason, StructureRun
from experiments.causal_structure_learning.runner import (
    Grid,
    StructureLearningBenchmark,
    StructureLearningRunExecution,
)
from experiments.experiment_definitions import RunStatus

# %% running


def test_a_benchmark_with_every_row_stored_starts_no_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    benchmark = StructureLearningBenchmark(
        grid=Grid.QUICK,
        learners=[BenchmarkLearner.PETER_CLARK_G_SQUARED],
        output=tmp_path,
    )
    benchmark.database.store(
        records=[
            StructureLearningRunExecution(run=run).execute() for run in benchmark.runs()
        ]
    )
    monkeypatch.setattr(
        StructureLearningBenchmark,
        "start",
        lambda *args, **kwargs: pytest.fail("a run with a stored row started again"),
    )

    benchmark.run()

    assert benchmark.stored_keys() == {run.key for run in benchmark.runs()}


def test_a_run_whose_dataset_cannot_be_drawn_is_recorded_as_failed(tmp_path: Path):
    benchmark = StructureLearningBenchmark(
        grid=Grid.QUICK,
        learners=[BenchmarkLearner.PETER_CLARK_G_SQUARED],
        output=tmp_path,
    )
    run = StructureLearningRun(
        specification=DatasetSpecification(
            mechanism=Mechanism.NOISY_OR,
            node_count=6,
            hidden_count=0,
            sample_count=100,
            seed_sequence=ComparableSeedSequence(entropy=(0,)),
            deterministic_count=1,
        ),
        learner=BenchmarkLearner.PETER_CLARK_G_SQUARED,
        knowledge=KnowledgeCondition.NONE,
    )

    benchmark.record_unfinished(run=run, status=RunStatus.FAILED, refusal=None)

    assert benchmark.stored_keys() == {run.key}


def test_a_learner_on_the_pooled_rows_of_several_regimes_is_scored_like_one_with_them():
    """
    The pooled rows hide the regime, which leaves the learner's own class without a true
    graph; it is scored against the class with the regime observed instead.
    """
    run = StructureLearningRun(
        specification=DatasetSpecification(
            mechanism=Mechanism.NOISY_OR,
            node_count=6,
            hidden_count=0,
            sample_count=500,
            seed_sequence=ComparableSeedSequence(entropy=(0,)),
            regime_count=3,
        ),
        learner=BenchmarkLearner.PETER_CLARK_G_SQUARED,
        knowledge=KnowledgeCondition.NONE,
    )

    row = StructureLearningRunExecution(run=run).execute()

    assert row.graph_scores.structural_hamming_distance is not None


# %% reporting


def row_of(
    learner: BenchmarkLearner, adjacency_recall: float, deterministic_count: int = 0
) -> StructureRun:
    """
    :return: A finished run on a noisy-or dataset whose assumptions hold, with only its
        adjacency scores measured.
    """
    return StructureRun(
        learner=learner,
        knowledge=KnowledgeCondition.NONE,
        mechanism=Mechanism.NOISY_OR,
        node_count=6,
        hidden_count=0,
        expected_parent_count=1.5,
        regime_count=1,
        deterministic_count=deterministic_count,
        network=None,
        sample_count=500,
        seed_sequence=ComparableSeedSequence(entropy=(0,)),
        assumptions_hold=True,
        variance_sortability=None,
        coefficient_of_determination_sortability=None,
        status=RunStatus.FINISHED,
        refusal=None,
        learning_seconds=1.0,
        graph_scores=GraphScores(
            adjacency_precision=1.0,
            adjacency_recall=adjacency_recall,
            arrowhead_precision=None,
            arrowhead_recall=None,
            structural_hamming_distance=None,
        ),
        identification=IdentificationShares.absent(),
        interventional=InterventionalErrors.absent(),
    )


def test_the_report_summarizes_each_learners_runs_in_one_row():
    report = BenchmarkReport(
        rows=[
            row_of(BenchmarkLearner.PETER_CLARK_G_SQUARED, 1.0),
            row_of(BenchmarkLearner.PETER_CLARK_G_SQUARED, 0.0),
            row_of(BenchmarkLearner.GREEDY_EQUIVALENCE_SEARCH_BAYESIAN_DIRICHLET, 1.0),
        ]
    )

    [graph_section, *_] = report.sections()

    assert [
        (row.group.learner, row.group.finished, row.adjacency_f1.mean)
        for row in graph_section.table.experiments
    ] == [
        (BenchmarkLearner.PETER_CLARK_G_SQUARED, "2/2", 0.5),
        (BenchmarkLearner.GREEDY_EQUIVALENCE_SEARCH_BAYESIAN_DIRICHLET, "1/1", 1.0),
    ]


def test_runs_on_datasets_with_other_deterministic_counts_are_reported_apart():
    report = BenchmarkReport(
        rows=[
            row_of(BenchmarkLearner.PETER_CLARK_G_SQUARED, 1.0, deterministic_count=0),
            row_of(BenchmarkLearner.PETER_CLARK_G_SQUARED, 0.0, deterministic_count=1),
        ]
    )

    [graph_section, *_] = report.sections()

    assert [
        (row.group.deterministic_count, row.adjacency_f1.mean)
        for row in graph_section.table.experiments
    ] == [(0, 1.0), (1, 0.0)]


def test_datasets_with_other_deterministic_counts_are_paired_apart():
    report = BenchmarkReport(
        rows=[
            row_of(learner, recall, deterministic_count=count)
            for learner, recall in (
                (BenchmarkLearner.PETER_CLARK_G_SQUARED, 1.0),
                (BenchmarkLearner.GREEDY_EQUIVALENCE_SEARCH_BAYESIAN_DIRICHLET, 0.5),
            )
            for count in (0, 1)
        ]
    )

    assert [test.dataset_count for test in report.paired_tests()] == [2]


def test_a_run_ending_with_a_known_refusal_is_read_as_refused():
    output = "raise EquivalenceClassTooLarge(self.maximum_member_graphs)\n"

    assert (
        RefusalReason.found_in(output=output)
        is RefusalReason.EQUIVALENCE_CLASS_TOO_LARGE
    )


def test_a_run_whose_graph_breaks_the_edge_constraints_is_read_as_refused():
    output = "LearnedGraphViolatesEdgeConstraints: V1 → V0: directed a forbidden way\n"

    assert (
        RefusalReason.found_in(output=output)
        is RefusalReason.LEARNED_GRAPH_VIOLATES_EDGE_CONSTRAINTS
    )


def test_a_run_whose_graph_stands_for_no_member_graph_is_read_as_refused():
    output = "InconsistentGraph: None of the orientations of the graph's 1 undirected edges\n"

    assert RefusalReason.found_in(output=output) is RefusalReason.INCONSISTENT_GRAPH
