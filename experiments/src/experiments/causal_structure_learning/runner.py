"""
Runs the causal structure learning benchmark: every learner, in every knowledge
condition it takes, on every dataset of a grid, each run in a process of its own with a
time and a memory limit, its row stored in the benchmark's database.

A restarted benchmark skips the runs whose rows are stored.
"""

from __future__ import annotations

import argparse
import os
import signal
import functools
import json
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import timedelta
from enum import StrEnum
from pathlib import Path

import psutil
from krrood.adapters.json_serializer import from_json, to_json
from krrood.entity_query_language.backends import (
    EntityQueryLanguageGenerativeBackend,
)
from krrood.entity_query_language.factories import a, variable_from
from krrood.probabilistic_models.causal_structure.domain_causal_knowledge import (
    DomainCausalKnowledge,
)
from krrood.probabilistic_models.causal_structure.graph import (
    CausalGraph,
    GraphNode,
)
from krrood.probabilistic_models.causal_structure.identification import (
    AdjustmentSelector,
)
from krrood.probabilistic_models.seed_sequence import ComparableSeedSequence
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
    AdjustmentDistances,
    GraphScores,
    IdentificationOutcome,
    IdentificationShares,
    InterventionalEstimator,
    QuestionChoice,
)
from experiments.causal_structure_learning.networks import BayesianNetworkName
from experiments.causal_structure_learning.records import (
    OutputFile,
    StructureLearningRun,
)
from experiments.causal_structure_learning.report import BenchmarkReport
from experiments.causal_structure_learning.rows import RefusalReason, StructureRun
from experiments.causal_structure_learning.self_compatibility import SelfCompatibility
from experiments.causal_structure_learning.truth import GraphTruth
from experiments.experiment_definitions import ExperimentDatabase, RunStatus

# %% grids of datasets


class Grid(StrEnum):
    """
    The datasets a benchmark runs on.
    """

    QUICK = "quick"
    """
    Two small random datasets, one discrete and one continuous with a hidden node, for
    the continuous integration tests.
    """

    NETWORKS = "networks"
    """
    Every bnlearn network with one and two hidden nodes, three sample counts and five
    seeds.
    """

    REGIMES = "regimes"
    """
    Random discrete graphs whose rows come from three regimes, for learners that take
    the regime as a context and their pooled baselines.
    """

    DETERMINISTIC = "deterministic"
    """
    Random continuous graphs without hidden nodes in which none, one or two nodes are
    functions of their parents without noise.
    """

    EVALUATION = "evaluation"
    """
    Random graphs of 10 nodes, two discrete mechanisms and a linear Gaussian one,
    without hidden nodes, their columns handed to the learners in five orders.
    """

    FULL = "full"
    """
    Random graphs of every mechanism over three sizes, three hidden node counts, three
    sample counts and ten seeds, for the mechanisms and hidden nodes no network has.
    """

    def specifications(self) -> list[DatasetSpecification]:
        """
        :return: The grid's datasets.
        """
        match self:
            case Grid.QUICK:
                return [
                    DatasetSpecification(
                        mechanism=Mechanism.NOISY_OR,
                        node_count=5,
                        hidden_count=0,
                        sample_count=500,
                        seed_sequence=ComparableSeedSequence(entropy=(0,)),
                    ),
                    DatasetSpecification(
                        mechanism=Mechanism.LINEAR_NON_GAUSSIAN,
                        node_count=5,
                        hidden_count=1,
                        sample_count=500,
                        seed_sequence=ComparableSeedSequence(entropy=(0,)),
                    ),
                ]
            case Grid.NETWORKS:
                specifications = a(DatasetSpecification)(
                    mechanism=variable_from((Mechanism.CATEGORICAL,)),
                    node_count=variable_from((None,)),
                    network=variable_from(tuple(BayesianNetworkName)),
                    hidden_count=variable_from((1, 2)),
                    sample_count=variable_from((1000, 5000, 20000)),
                    seed_sequence=variable_from(self.seed_sequences(count=5)),
                )
            case Grid.REGIMES:
                specifications = a(DatasetSpecification)(
                    mechanism=variable_from(
                        (Mechanism.NOISY_OR, Mechanism.CATEGORICAL)
                    ),
                    node_count=variable_from((6, 10)),
                    hidden_count=variable_from((0,)),
                    sample_count=variable_from((1000, 4000)),
                    regime_count=variable_from((3,)),
                    seed_sequence=variable_from(self.seed_sequences(count=10)),
                )
            case Grid.DETERMINISTIC:
                specifications = a(DatasetSpecification)(
                    mechanism=variable_from(
                        tuple(
                            mechanism
                            for mechanism in Mechanism
                            if not mechanism.is_discrete
                        )
                    ),
                    node_count=variable_from((6, 10, 15)),
                    hidden_count=variable_from((0,)),
                    sample_count=variable_from((1000, 4000)),
                    deterministic_count=variable_from((0, 1, 2)),
                    seed_sequence=variable_from(self.seed_sequences(count=10)),
                )
            case Grid.EVALUATION:
                specifications = a(DatasetSpecification)(
                    mechanism=variable_from(
                        (
                            Mechanism.NOISY_OR,
                            Mechanism.CATEGORICAL,
                            Mechanism.LINEAR_GAUSSIAN,
                        )
                    ),
                    node_count=variable_from((10,)),
                    hidden_count=variable_from((0,)),
                    sample_count=variable_from((1000,)),
                    column_order_seed_sequence=variable_from(
                        (None, *self.seed_sequences(count=4))
                    ),
                    seed_sequence=variable_from(self.seed_sequences(count=10)),
                )
            case Grid.FULL:
                specifications = a(DatasetSpecification)(
                    mechanism=variable_from(tuple(Mechanism)),
                    node_count=variable_from((6, 10, 15)),
                    hidden_count=variable_from((0, 1, 2)),
                    sample_count=variable_from((250, 1000, 4000)),
                    seed_sequence=variable_from(self.seed_sequences(count=10)),
                )
        return list(
            specifications.evaluate(backend=EntityQueryLanguageGenerativeBackend())
        )

    @staticmethod
    def seed_sequences(*, count: int) -> tuple[ComparableSeedSequence, ...]:
        """
        :param count: How many seeds a configuration is drawn with.
        :return: That many seed sequences, one per seed.
        """
        return tuple(ComparableSeedSequence(entropy=(seed,)) for seed in range(count))


# %% one run


@dataclass(kw_only=True)
class StructureLearningRunExecution:
    """
    Carries out one run in the current process.
    """

    run: StructureLearningRun
    """
    The run.
    """

    maximum_adjustment_size: int = 3
    """
    The largest adjustment set the selector and the oracle consider.
    """

    maximum_network_pair_count: int = 25
    """
    How many ancestral pairs of a network's dataset are asked about at most, drawn by
    the dataset's seed sequence.
    """

    def asked_pairs(self, *, truth: GraphTruth) -> list[tuple[GraphNode, GraphNode]]:
        """
        :return: Every ancestral pair of the truth; for a network, at most
            :attr:`maximum_network_pair_count` of them, drawn at random.
        """
        pairs = truth.ancestral_pairs()
        if (
            self.run.specification.network is None
            or len(pairs) <= self.maximum_network_pair_count
        ):
            return pairs
        chosen = self.run.specification.seed_sequence.random_number_generator().choice(
            len(pairs), size=self.maximum_network_pair_count, replace=False
        )
        return [pairs[index] for index in sorted(chosen)]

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
        drawn = DatasetGenerator().dataset(specification=self.run.specification)
        context_name = (
            DatasetSpecification.context_name
            if self.run.specification.regime_count > 1
            else None
        )
        scored_truth = GraphTruth(graph=drawn.model.graph, context_name=context_name)
        dataset = drawn
        if context_name is not None and not self.run.learner.takes_context:
            dataset = drawn.hiding_context()
        truth = GraphTruth(graph=dataset.model.graph, context_name=context_name)
        knowledge = self.knowledge_of(dataset=dataset)
        rows = dataset.rows
        learner = self.run.learner.learner()
        started = time.perf_counter()
        learned = learner.learn(
            rows=rows,
            nodes=self.run.specification.learning_order(nodes=truth.observed_nodes),
            domain_knowledge=knowledge,
        )
        learning_seconds = time.perf_counter() - started
        self_incompatibility = None
        if self.run.self_compatibility is not None and isinstance(learned, CausalGraph):
            self_incompatibility = self.run.self_compatibility.incompatibility(
                learner=learner,
                learned=learned,
                rows=rows,
                domain_knowledge=knowledge,
                generator=self.run.specification.seed_sequence.random_number_generator(),
            )
        selector = AdjustmentSelector(
            graph=learned, maximum_adjustment_size=self.maximum_adjustment_size
        )
        identifications = {
            (cause, effect): selector.identify(
                cause=cause,
                effect=effect,
                eligible=set(truth.observed_nodes),
                training_rows=rows,
            )
            for cause, effect in self.asked_pairs(truth=truth)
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
                learned=learned,
                learner=self.run.learner,
                truth=scored_truth,
                knowledge=knowledge,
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
            self_incompatibility=self_incompatibility,
            adjustment_distances=AdjustmentDistances.between(
                learned=learned, truth=scored_truth
            ),
        )


# %% running many runs


@dataclass(kw_only=True)
class StructureLearningRunInProgress:
    """
    A run carried out by a process of its own.
    """

    run: StructureLearningRun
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
class StructureLearningBenchmark:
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
    The most resident memory a run's processes may hold together, in bytes.
    """

    maximum_parallel_runs: int = 8
    """
    How many runs go on at once at most; fewer where not that many fit into memory.
    """

    self_compatibility: SelfCompatibility | None = None
    """
    How each learner's self-compatibility is measured; ``None`` leaves it unmeasured.
    """

    poll_interval: timedelta = timedelta(seconds=1)
    """
    How often running runs are checked.
    """

    running: list[StructureLearningRunInProgress] = field(default_factory=list)
    """
    The runs going on.
    """

    @functools.cached_property
    def database(self) -> ExperimentDatabase:
        """
        :return: The database of the output directory.
        """
        return ExperimentDatabase(
            path=self.output / OutputFile.DATABASE, record_types=[StructureRun]
        )

    def runs(self) -> list[StructureLearningRun]:
        """
        :return: Every run of the grid, the learners' supported datasets only.
        """
        return [
            StructureLearningRun(
                specification=specification,
                learner=learner,
                knowledge=knowledge,
                self_compatibility=self.self_compatibility,
            )
            for specification in self.grid.specifications()
            for learner in self.learners
            if learner.supports(specification=specification)
            for knowledge in learner.conditions()
        ]

    def stored_keys(self) -> set[str]:
        """
        :return: The keys of the runs whose rows are stored.
        """
        return {
            StructureLearningRun.from_row(row=row).key
            for row in self.database.stored(record_type=StructureRun)
        }

    def log_file(self, *, run: StructureLearningRun) -> Path:
        """
        :return: The file the run's output is written to.
        """
        return self.output / OutputFile.LOGS / f"{run.key}.log"

    def start(self, *, run: StructureLearningRun) -> StructureLearningRunInProgress:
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
                "--run",
                json.dumps(to_json(run)),
            ],
            stdout=log.open("w"),
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        return StructureLearningRunInProgress(
            run=run, process=process, start=time.perf_counter()
        )

    def ended_status(
        self, *, running: StructureLearningRunInProgress
    ) -> RunStatus | None:
        """
        :return: How the run ended, stopping it if it ran out of time or its processes
            hold more than :attr:`memory_per_run` resident, ``None`` while it keeps
            running.
        """
        exit_code = running.process.poll()
        if exit_code is not None:
            return RunStatus.FINISHED if exit_code == 0 else RunStatus.FAILED
        if time.perf_counter() - running.start > self.timeout.total_seconds():
            self.stop(running=running)
            return RunStatus.TIMED_OUT
        if self.resident_memory_of(running=running) > self.memory_per_run:
            self.stop(running=running)
            return RunStatus.OUT_OF_MEMORY
        return None

    @staticmethod
    def resident_memory_of(*, running: StructureLearningRunInProgress) -> int:
        """
        :return: The resident memory of the run's process and every process it started,
            in bytes, read from one snapshot of the processes, which leaves out any that
            ends while it is taken.
        """
        snapshot = {
            process.info["pid"]: process.info
            for process in psutil.process_iter(["pid", "ppid", "memory_info"])
        }
        tree = {running.process.pid}
        while (
            started := {pid for pid, info in snapshot.items() if info["ppid"] in tree}
            - tree
        ):
            tree |= started
        return sum(
            snapshot[pid]["memory_info"].rss
            for pid in tree
            if pid in snapshot and snapshot[pid]["memory_info"] is not None
        )

    @staticmethod
    def stop(*, running: StructureLearningRunInProgress) -> None:
        """
        Kill the run's process group, which holds every process it started, then reap
        the run's process.
        """
        os.killpg(running.process.pid, signal.SIGKILL)
        running.process.wait()

    def record_unfinished(
        self,
        *,
        run: StructureLearningRun,
        status: RunStatus,
        refusal: RefusalReason | None,
    ) -> None:
        """
        Store the row of a run that did not finish, with why it was refused if it was,
        and without its dataset's sortabilities.
        """
        self.database.store(
            records=[run.row(dataset=None, status=status, refusal=refusal)]
        )

    def run(self) -> None:
        """
        Carry out every run without a stored row.
        """
        stored = self.stored_keys()
        pending = [run for run in self.runs() if run.key not in stored]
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
                refusal = None
                if status is RunStatus.FAILED:
                    refusal = RefusalReason.found_in(
                        output=self.log_file(run=current.run).read_text()[-5000:]
                    )
                if refusal is not None:
                    status = RunStatus.REFUSED
                if status is not RunStatus.FINISHED:
                    self.record_unfinished(
                        run=current.run, status=status, refusal=refusal
                    )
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
    parser.add_argument("--run")
    parser.add_argument("--maximum-parallel-runs", type=int, default=8)
    parser.add_argument("--timeout-minutes", type=float, default=10.0)
    parser.add_argument("--memory-per-run-gigabytes", type=float, default=4.0)
    parser.add_argument("--self-compatibility-subsets", type=int, default=0)
    arguments = parser.parse_args()
    database = ExperimentDatabase(
        path=arguments.output / OutputFile.DATABASE, record_types=[StructureRun]
    )
    match Command(arguments.command):
        case Command.EXECUTE:
            run = from_json(json.loads(arguments.run))
            database.store(records=[StructureLearningRunExecution(run=run).execute()])
        case Command.RUN:
            StructureLearningBenchmark(
                grid=Grid[arguments.grid],
                learners=[BenchmarkLearner[name] for name in arguments.learners],
                output=arguments.output,
                timeout=timedelta(minutes=arguments.timeout_minutes),
                maximum_parallel_runs=arguments.maximum_parallel_runs,
                memory_per_run=int(arguments.memory_per_run_gigabytes * 1024**3),
                self_compatibility=(
                    SelfCompatibility(subset_count=arguments.self_compatibility_subsets)
                    if arguments.self_compatibility_subsets > 0
                    else None
                ),
            ).run()
        case Command.REPORT:
            BenchmarkReport(rows=database.stored(record_type=StructureRun)).write(
                path=arguments.output / OutputFile.REPORT
            )


if __name__ == "__main__":
    main()
