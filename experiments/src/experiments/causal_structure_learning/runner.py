"""
Runs the causal structure learning benchmark: every learner, in every knowledge
condition it takes, on every dataset of a grid, each run in a process of its own with a
time and a memory limit.

A restarted benchmark skips the runs whose rows it already wrote.
"""

from __future__ import annotations

import argparse
import resource
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import timedelta
from enum import StrEnum
from pathlib import Path

from krrood.probabilistic_models.causal_structure.domain_causal_knowledge import (
    DomainCausalKnowledge,
)
from krrood.probabilistic_models.causal_structure.identification import (
    AdjustmentSelector,
)
from krrood_compute_resources.workers import WorkerPool

from experiments.causal_structure_learning.datasets import (
    Dataset,
    DatasetGenerator,
    DatasetSpecification,
    Mechanism,
)
from experiments.causal_structure_learning.learners import (
    BenchmarkLearner,
    KnowledgeCondition,
)
from experiments.causal_structure_learning.metrics import (
    GraphScores,
    IdentificationOutcome,
    IdentificationShares,
    InterventionalErrors,
    InterventionalEstimator,
    QuestionChoice,
)
from experiments.causal_structure_learning.records import BenchmarkRun, OutputDirectory
from experiments.causal_structure_learning.report import BenchmarkReport
from experiments.causal_structure_learning.rows import StructureRun
from experiments.causal_structure_learning.truth import GraphTruth
from experiments.experiment_definitions import ExperimentsTable, RunStatus

# %% grids of datasets


class Grid(StrEnum):
    """
    The datasets a benchmark runs on.
    """

    QUICK = "quick"
    """
    One small dataset per mechanism used in the continuous integration tests.
    """

    FULL = "full"
    """
    Every mechanism over three graph sizes, three hidden node counts, three sample
    counts and ten seeds.
    """

    def specifications(self) -> list[DatasetSpecification]:
        """
        :return: The grid's datasets.
        """
        match self:
            case Grid.QUICK:
                return [
                    DatasetSpecification(
                        mechanism=mechanism,
                        node_count=5,
                        hidden_count=hidden_count,
                        sample_count=500,
                        seed=0,
                    )
                    for mechanism in (Mechanism.NOISY_OR, Mechanism.LINEAR_NON_GAUSSIAN)
                    for hidden_count in (0, 1)
                ]
            case Grid.FULL:
                return [
                    DatasetSpecification(
                        mechanism=mechanism,
                        node_count=node_count,
                        hidden_count=hidden_count,
                        sample_count=sample_count,
                        seed=seed,
                    )
                    for mechanism in Mechanism
                    for node_count in (6, 10, 15)
                    for hidden_count in (0, 1, 2)
                    for sample_count in (250, 1000, 4000)
                    for seed in range(10)
                ]


# %% one run


@dataclass(kw_only=True)
class RunExecution:
    """
    Carries out one run in the current process.
    """

    run: BenchmarkRun
    """
    The run.
    """

    maximum_adjustment_size: int = 3
    """
    The largest adjustment set the selector and the oracle consider.
    """

    def knowledge_of(self, *, dataset: Dataset) -> DomainCausalKnowledge:
        """
        :return: What the learner is told about the dataset.
        """
        match self.run.knowledge:
            case KnowledgeCondition.NONE:
                return DomainCausalKnowledge()
            case KnowledgeCondition.TRUE_ORDER_TIERS:
                return dataset.tiers()

    def execute(self) -> StructureRun:
        """
        :return: The run's row.
        """
        dataset = DatasetGenerator().dataset(specification=self.run.specification)
        truth = GraphTruth(graph=dataset.model.graph)
        knowledge = self.knowledge_of(dataset=dataset)
        rows = dataset.rows
        started = time.perf_counter()
        learned = self.run.learner.learner().learn(
            rows, truth.observed_nodes, knowledge
        )
        learning_seconds = time.perf_counter() - started
        selector = AdjustmentSelector(
            graph=learned, maximum_adjustment_size=self.maximum_adjustment_size
        )
        identifications = {
            (cause, effect): selector.identify(
                cause, effect, set(truth.observed_nodes), rows
            )
            for cause, effect in truth.ancestral_pairs()
        }
        interventional = None
        if self.run.specification.mechanism.is_discrete:
            interventional = InterventionalEstimator().errors(
                rows=rows,
                model=dataset.model,
                questions=QuestionChoice(
                    maximum_adjustment_size=self.maximum_adjustment_size
                ).questions(truth=truth, identifications=identifications),
            )
        return self.run.row(
            dataset=dataset,
            status=RunStatus.FINISHED,
            learning_seconds=learning_seconds,
            graph_scores=GraphScores.between(
                learned=learned, truth=truth, knowledge=knowledge
            ),
            identification=IdentificationShares.from_outcomes(
                outcomes=[
                    IdentificationOutcome.classify(
                        identification=identification,
                        truth=truth,
                        cause=cause,
                        effect=effect,
                        maximum_adjustment_size=self.maximum_adjustment_size,
                    )
                    for (cause, effect), identification in identifications.items()
                ]
            ),
            interventional=interventional,
        )


# %% running many runs


@dataclass(kw_only=True)
class RunInProgress:
    """
    A run carried out by a process of its own.
    """

    run: BenchmarkRun
    """
    The run.
    """

    process: subprocess.Popen
    """
    The process carrying it out.
    """

    start: float
    """
    When it started, by :func:`time.perf_counter`.
    """


@dataclass(kw_only=True)
class BenchmarkRunner:
    """
    Runs every run of a grid that has no row yet, several processes at once.
    """

    grid: Grid
    """
    The datasets.
    """

    learners: list[BenchmarkLearner]
    """
    The learner configurations.
    """

    output: Path
    """
    The output directory.
    """

    timeout: timedelta = timedelta(minutes=10)
    """
    The time after which a run is stopped.
    """

    memory_per_run: int = 4 * 1024**3
    """
    The most memory a run may take, in bytes.
    """

    maximum_parallel_runs: int = 8
    """
    How many runs go on at once at most; fewer where not that many fit into memory.
    """

    poll_interval: timedelta = timedelta(seconds=1)
    """
    How often running runs are checked.
    """

    running: list[RunInProgress] = field(default_factory=list)
    """
    The runs going on.
    """

    def runs(self) -> list[BenchmarkRun]:
        """
        :return: Every run of the grid, the learners' supported datasets only.
        """
        return [
            BenchmarkRun(
                specification=specification, learner=learner, knowledge=knowledge
            )
            for specification in self.grid.specifications()
            for learner in self.learners
            if learner.supports(specification=specification)
            for knowledge in learner.conditions()
        ]

    def log_file(self, *, run: BenchmarkRun) -> Path:
        """
        :return: The file the run's output is written to.
        """
        return self.output / OutputDirectory.LOGS / f"{run.key}.log"

    def limit_memory(self) -> None:
        """
        Limit the address space of the current process to :attr:`memory_per_run`.
        """
        resource.setrlimit(
            resource.RLIMIT_AS, (self.memory_per_run, self.memory_per_run)
        )

    def start(self, *, run: BenchmarkRun) -> RunInProgress:
        """
        :return: The run, started in a process of its own.
        """
        log = self.log_file(run=run)
        log.parent.mkdir(parents=True, exist_ok=True)
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "experiments.causal_structure_learning.runner",
                Command.EXECUTE,
                "--output",
                str(self.output),
                *run.arguments(),
            ],
            stdout=log.open("w"),
            stderr=subprocess.STDOUT,
            preexec_fn=self.limit_memory,
        )
        return RunInProgress(run=run, process=process, start=time.perf_counter())

    def ended_status(self, *, running: RunInProgress) -> RunStatus | None:
        """
        :return: How the run ended, stopping it if it ran out of time, ``None`` while it
            keeps running.
        """
        exit_code = running.process.poll()
        if exit_code is not None:
            return RunStatus.FINISHED if exit_code == 0 else RunStatus.FAILED
        if time.perf_counter() - running.start > self.timeout.total_seconds():
            running.process.kill()
            running.process.wait()
            return RunStatus.TIMED_OUT
        return None

    def record_unfinished(self, *, run: BenchmarkRun, status: RunStatus) -> None:
        """
        Write the row of a run that did not finish.
        """
        dataset = DatasetGenerator().dataset(specification=run.specification)
        run.row(dataset=dataset, status=status).write(
            path=run.row_file(output=self.output)
        )

    def run(self) -> None:
        """
        Carry out every run without a row.
        """
        pending = [
            run for run in self.runs() if not run.row_file(output=self.output).exists()
        ]
        parallel = WorkerPool(
            number_of_workers=self.maximum_parallel_runs,
            memory_per_worker=self.memory_per_run,
        ).workers_that_fit()
        while pending or self.running:
            for current in list(self.running):
                status = self.ended_status(running=current)
                if status is None:
                    continue
                self.running.remove(current)
                if status is not RunStatus.FINISHED:
                    self.record_unfinished(run=current.run, status=status)
                print(f"{status} {current.run.key}", flush=True)
            while pending and len(self.running) < parallel:
                self.running.append(self.start(run=pending.pop(0)))
            time.sleep(self.poll_interval.total_seconds())


# %% command line


class Command(StrEnum):
    """
    The commands of the command line.
    """

    RUN = "run"
    EXECUTE = "execute"
    REPORT = "report"


def main() -> None:
    """
    Parse the command line and run the benchmark, one of its runs, or its report.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=list(Command))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--grid", choices=[grid.name for grid in Grid], default="QUICK")
    parser.add_argument(
        "--learners",
        nargs="+",
        choices=[learner.name for learner in BenchmarkLearner],
        default=[learner.name for learner in BenchmarkLearner],
    )
    parser.add_argument("--results", type=Path)
    parser.add_argument("--learner")
    parser.add_argument("--knowledge")
    parser.add_argument("--mechanism")
    parser.add_argument("--node-count", type=int)
    parser.add_argument("--hidden-count", type=int)
    parser.add_argument("--sample-count", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--expected-parent-count", type=float)
    parser.add_argument("--maximum-parallel-runs", type=int, default=8)
    parser.add_argument("--timeout-minutes", type=float, default=10.0)
    arguments = parser.parse_args()
    match Command(arguments.command):
        case Command.EXECUTE:
            run = BenchmarkRun.from_arguments(arguments=arguments)
            RunExecution(run=run).execute().write(
                path=run.row_file(output=arguments.output)
            )
        case Command.RUN:
            BenchmarkRunner(
                grid=Grid[arguments.grid],
                learners=[BenchmarkLearner[name] for name in arguments.learners],
                output=arguments.output,
                timeout=timedelta(minutes=arguments.timeout_minutes),
                maximum_parallel_runs=arguments.maximum_parallel_runs,
            ).run()
        case Command.REPORT:
            BenchmarkReport(
                runs=arguments.output / OutputDirectory.RUNS,
                results=arguments.results,
            ).write()


if __name__ == "__main__":
    main()
