"""
The report of the causal structure learning benchmark: each learner's runs aggregated
into a small committed file, and every committed file rendered into tables, split by
whether the learners' assumptions hold, with paired tests between the learners.
"""

from __future__ import annotations

import gzip
import itertools
import json
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

import numpy as np
import pandas as pd
from krrood.adapters.json_serializer import from_json, to_json

from experiments.causal_structure_learning.datasets import Mechanism
from experiments.causal_structure_learning.learners import (
    BenchmarkLearner,
    KnowledgeCondition,
)
from experiments.causal_structure_learning.metrics import IdentificationOutcome
from experiments.causal_structure_learning.statistics import PairedTest, PairedTests
from experiments.experiment_definitions import (
    ExperimentResult,
    ExperimentsTable,
    MarkdownRenderer,
    MeanAndStandardDeviation,
    RunStatus,
    TypstRenderer,
)

# %% what is reported


class MeasurementFamily(StrEnum):
    """
    The tables the measurements are reported in.
    """

    GRAPH = "graph"
    IDENTIFICATION = "identification"
    INTERVENTIONAL = "interventional error"
    RUNTIME = "runtime"
    SORTABILITY = "sortability"


class Measurement(StrEnum):
    """
    A measurement reported per run.
    """

    ADJACENCY_F1 = "adjacency F1"
    ARROWHEAD_F1 = "arrowhead F1"
    STRUCTURAL_HAMMING_DISTANCE = "SHD"
    IDENTIFIED_VALID = IdentificationOutcome.IDENTIFIED_VALID.value
    IDENTIFIED_INVALID = IdentificationOutcome.IDENTIFIED_INVALID.value
    PARTIAL_COVERS_VALID = IdentificationOutcome.PARTIAL_COVERS_VALID.value
    PARTIAL_ALL_INVALID = IdentificationOutcome.PARTIAL_ALL_INVALID.value
    REFUSED_WHERE_VALID_SET_EXISTS = (
        IdentificationOutcome.REFUSED_WHERE_VALID_SET_EXISTS.value
    )
    REFUSED_CORRECTLY = IdentificationOutcome.REFUSED_CORRECTLY.value
    LEARNED_ERROR = "error, learned set"
    ORACLE_ERROR = "error, oracle set"
    UNADJUSTED_ERROR = "error, no set"
    LEARNING_SECONDS = "learning seconds"
    VARIANCE_SORTABILITY = "var-sortability"
    COEFFICIENT_OF_DETERMINATION_SORTABILITY = "R²-sortability"

    @property
    def family(self) -> MeasurementFamily:
        """
        :return: The table the measurement is reported in.
        """
        if self in (
            Measurement.ADJACENCY_F1,
            Measurement.ARROWHEAD_F1,
            Measurement.STRUCTURAL_HAMMING_DISTANCE,
        ):
            return MeasurementFamily.GRAPH
        if self.name in IdentificationOutcome.__members__:
            return MeasurementFamily.IDENTIFICATION
        if self in (
            Measurement.LEARNED_ERROR,
            Measurement.ORACLE_ERROR,
            Measurement.UNADJUSTED_ERROR,
        ):
            return MeasurementFamily.INTERVENTIONAL
        if self is Measurement.LEARNING_SECONDS:
            return MeasurementFamily.RUNTIME
        return MeasurementFamily.SORTABILITY

    @property
    def is_tested(self) -> bool:
        """
        :return: Whether learners are tested for a difference in it.
        """
        return self in (
            Measurement.ADJACENCY_F1,
            Measurement.ARROWHEAD_F1,
            Measurement.STRUCTURAL_HAMMING_DISTANCE,
            Measurement.IDENTIFIED_INVALID,
        )

    def values(self, *, runs: pd.DataFrame) -> pd.Series:
        """
        :param runs: Run rows as their manifests record them.
        :return: The measurement of each, ``NaN`` where it is absent.
        """
        match self:
            case Measurement.ADJACENCY_F1:
                return self.harmonic_mean(
                    precision=runs["adjacency_precision"],
                    recall=runs["adjacency_recall"],
                )
            case Measurement.ARROWHEAD_F1:
                return self.harmonic_mean(
                    precision=runs["arrowhead_precision"],
                    recall=runs["arrowhead_recall"],
                )
            case Measurement.STRUCTURAL_HAMMING_DISTANCE:
                column = "structural_hamming_distance"
            case Measurement.LEARNED_ERROR:
                column = "learned_error"
            case Measurement.ORACLE_ERROR:
                column = "oracle_error"
            case Measurement.UNADJUSTED_ERROR:
                column = "unadjusted_error"
            case Measurement.LEARNING_SECONDS:
                column = "learning_seconds"
            case Measurement.VARIANCE_SORTABILITY:
                column = "variance_sortability"
            case Measurement.COEFFICIENT_OF_DETERMINATION_SORTABILITY:
                column = "coefficient_of_determination_sortability"
            case _:
                column = self.name.lower()
        return pd.to_numeric(runs[column], errors="coerce")

    @staticmethod
    def harmonic_mean(*, precision: pd.Series, recall: pd.Series) -> pd.Series:
        """
        :return: The F1 score of each precision and recall, zero where both are zero.
        """
        precision = pd.to_numeric(precision, errors="coerce")
        recall = pd.to_numeric(recall, errors="coerce")
        total = precision + recall
        return (2 * precision * recall / total.where(total > 0)).where(total != 0, 0.0)


# %% aggregated results of one learner


@dataclass(kw_only=True)
class MeasurementSummary:
    """
    The mean and spread of one measurement over the runs of a cell.
    """

    measurement: Measurement
    """
    The measurement.
    """

    mean: float
    """
    Its mean.
    """

    standard_deviation: float
    """
    Its sample standard deviation, zero for a single value.
    """

    count: int
    """
    How many runs it was measured on.
    """

    @classmethod
    def summarize(
        cls, *, measurement: Measurement, values: pd.Series
    ) -> MeasurementSummary | None:
        """
        :return: The summary of the values that are present; ``None`` if none are.
        """
        present = values.dropna()
        if present.empty:
            return None
        return cls(
            measurement=measurement,
            mean=float(present.mean()),
            standard_deviation=float(present.std()) if len(present) > 1 else 0.0,
            count=len(present),
        )

    @classmethod
    def pooled(cls, *, summaries: list[MeasurementSummary]) -> MeasurementSummary:
        """
        :param summaries: Summaries of one measurement over disjoint sets of runs.
        :return: The summary over all those runs together.
        """
        count = sum(summary.count for summary in summaries)
        mean = sum(summary.mean * summary.count for summary in summaries) / count
        squares = sum(
            (summary.count - 1) * summary.standard_deviation**2
            + summary.count * (summary.mean - mean) ** 2
            for summary in summaries
        )
        return cls(
            measurement=summaries[0].measurement,
            mean=mean,
            standard_deviation=float(np.sqrt(squares / (count - 1)))
            if count > 1
            else 0.0,
            count=count,
        )

    def to_mean_and_standard_deviation(self) -> MeanAndStandardDeviation:
        """
        :return: The summary as a table reports it.
        """
        return MeanAndStandardDeviation(
            mean=self.mean, standard_deviation=self.standard_deviation
        )


@dataclass(kw_only=True)
class AggregatedCell:
    """
    The runs of one learner, in one knowledge condition, on the datasets of one
    configuration, summarized over their seeds.
    """

    learner: BenchmarkLearner
    """
    The learner configuration.
    """

    knowledge: KnowledgeCondition
    """
    What it was told in advance.
    """

    mechanism: Mechanism
    """
    The datasets' mechanism.
    """

    node_count: int
    """
    How many nodes their true graphs have.
    """

    hidden_count: int
    """
    How many of them are hidden.
    """

    sample_count: int
    """
    How many rows they have.
    """

    assumptions_hold: bool
    """
    Whether the learner's assumptions hold for them.
    """

    run_count: int
    """
    How many runs there were.
    """

    finished_count: int
    """
    How many of them finished.
    """

    summaries: list[MeasurementSummary] = field(default_factory=list)
    """
    The summary of every measurement present in a finished run.
    """

    def summary_of(self, *, measurement: Measurement) -> MeasurementSummary | None:
        """
        :return: The cell's summary of the measurement, ``None`` if it has none.
        """
        return next(
            (
                summary
                for summary in self.summaries
                if summary.measurement is measurement
            ),
            None,
        )


@dataclass(kw_only=True)
class PairedValue:
    """
    One measurement of one finished run, kept for the paired tests.
    """

    knowledge: KnowledgeCondition
    """
    What the learner was told in advance.
    """

    dataset: str
    """
    The key of the dataset.
    """

    measurement: Measurement
    """
    The measurement.
    """

    value: float
    """
    Its value.
    """


@dataclass(kw_only=True)
class LearnerResults:
    """
    One learner's aggregated runs and the values its paired tests need.
    """

    learner: BenchmarkLearner
    """
    The learner configuration.
    """

    cells: list[AggregatedCell]
    """
    Its runs, summarized per configuration of datasets.
    """

    paired_values: list[PairedValue]
    """
    Its tested measurements on every dataset where its assumptions hold.
    """

    @classmethod
    def from_runs(
        cls, *, learner: BenchmarkLearner, runs: pd.DataFrame
    ) -> LearnerResults:
        """
        :param learner: The learner configuration.
        :param runs: Its run rows as their manifests record them.
        :return: Its aggregated results.
        """
        configuration = [
            "knowledge",
            "mechanism",
            "node_count",
            "hidden_count",
            "sample_count",
            "assumptions_hold",
        ]
        finished = runs["status"] == RunStatus.FINISHED.name
        cells = []
        for values, group in runs.groupby(configuration, sort=True):
            knowledge, mechanism, node_count, hidden_count, sample_count, holds = values
            done = group[finished.loc[group.index]]
            cells.append(
                AggregatedCell(
                    learner=learner,
                    knowledge=KnowledgeCondition[knowledge],
                    mechanism=Mechanism[mechanism],
                    node_count=int(node_count),
                    hidden_count=int(hidden_count),
                    sample_count=int(sample_count),
                    assumptions_hold=bool(holds),
                    run_count=len(group),
                    finished_count=len(done),
                    summaries=[
                        summary
                        for measurement in Measurement
                        if (
                            summary := MeasurementSummary.summarize(
                                measurement=measurement,
                                values=measurement.values(runs=done),
                            )
                        )
                        is not None
                    ],
                )
            )
        holding = runs[finished & runs["assumptions_hold"].astype(bool)]
        dataset_keys = holding.apply(lambda run: cls.dataset_key(run=run), axis=1)
        paired_values = [
            PairedValue(
                knowledge=KnowledgeCondition[knowledge],
                dataset=dataset,
                measurement=measurement,
                value=float(value),
            )
            for measurement in Measurement
            if measurement.is_tested
            for knowledge, dataset, value in zip(
                holding["knowledge"], dataset_keys, measurement.values(runs=holding)
            )
            if not np.isnan(value)
        ]
        return cls(learner=learner, cells=cells, paired_values=paired_values)

    @staticmethod
    def dataset_key(*, run: pd.Series) -> str:
        """
        :param run: A run row as its manifest records it.
        :return: The key of its dataset, the same for every learner.
        """
        return (
            f"{run['mechanism']}.{run['node_count']}.{run['hidden_count']}"
            f".{run['expected_parent_count']}.{run['sample_count']}.{run['seed']}"
        )

    def write(self, *, path: Path) -> None:
        """
        Write the results as gzip-compressed JSON.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(
            gzip.compress(
                json.dumps(to_json(self), separators=(",", ":")).encode(), mtime=0
            )
        )

    @staticmethod
    def read(*, path: Path) -> LearnerResults:
        """
        :return: The results written to the path.
        """
        return from_json(json.loads(gzip.decompress(path.read_bytes())))


# %% the rows of the reported tables


@dataclass(kw_only=True)
class CellGroup:
    """
    The cells pooled into one row of a reported table.
    """

    learner: BenchmarkLearner
    """
    The learner configuration.
    """

    knowledge: KnowledgeCondition
    """
    What it was told in advance.
    """

    mechanism: Mechanism
    """
    The datasets' mechanism.
    """

    sample_count: int | None
    """
    How many rows the datasets have; ``None`` where every sample count is pooled.
    """

    cells: list[AggregatedCell]
    """
    The pooled cells.
    """

    def finished(self) -> str:
        """
        :return: How many runs finished, of how many.
        """
        return (
            f"{sum(cell.finished_count for cell in self.cells)}"
            f"/{sum(cell.run_count for cell in self.cells)}"
        )

    def pooled(self, *, measurement: Measurement) -> MeanAndStandardDeviation | None:
        """
        :return: The measurement pooled over the cells, ``None`` if none has it.
        """
        summaries = [
            summary
            for cell in self.cells
            if (summary := cell.summary_of(measurement=measurement)) is not None
        ]
        if not summaries:
            return None
        return MeasurementSummary.pooled(
            summaries=summaries
        ).to_mean_and_standard_deviation()


@dataclass(kw_only=True)
class GroupColumns(ExperimentResult):
    """
    The columns that name a row of a reported table.
    """

    learner: BenchmarkLearner
    """
    The learner configuration.
    """

    knowledge: KnowledgeCondition
    """
    What it was told in advance.
    """

    mechanism: Mechanism
    """
    The datasets' mechanism.
    """

    rows: int | None
    """
    How many rows the datasets have; absent where every sample count is pooled.
    """

    finished: str
    """
    How many runs finished, of how many.
    """

    @classmethod
    def from_group(cls, *, group: CellGroup) -> GroupColumns:
        """
        :return: The columns naming the group.
        """
        return cls(
            learner=group.learner,
            knowledge=group.knowledge,
            mechanism=group.mechanism,
            rows=group.sample_count,
            finished=group.finished(),
        )


@dataclass(kw_only=True)
class GraphRow(ExperimentResult):
    """
    How close the learned graphs are to the true graphs.
    """

    group: GroupColumns
    """
    The row's group.
    """

    adjacency_f1: MeanAndStandardDeviation | None
    """
    The F1 score of the learned adjacencies.
    """

    arrowhead_f1: MeanAndStandardDeviation | None
    """
    The F1 score of the learned arrowheads.
    """

    structural_hamming_distance: MeanAndStandardDeviation | None
    """
    The structural Hamming distance to the true graph of the learned graph's class.
    """

    @classmethod
    def from_group(cls, *, group: CellGroup) -> GraphRow:
        """
        :return: The group's row.
        """
        return cls(
            group=GroupColumns.from_group(group=group),
            adjacency_f1=group.pooled(measurement=Measurement.ADJACENCY_F1),
            arrowhead_f1=group.pooled(measurement=Measurement.ARROWHEAD_F1),
            structural_hamming_distance=group.pooled(
                measurement=Measurement.STRUCTURAL_HAMMING_DISTANCE
            ),
        )


@dataclass(kw_only=True)
class IdentificationRow(ExperimentResult):
    """
    The share of each identification outcome.
    """

    group: GroupColumns
    """
    The row's group.
    """

    identified_valid: MeanAndStandardDeviation | None
    """
    The share identified with a set valid in the true graph.
    """

    identified_invalid: MeanAndStandardDeviation | None
    """
    The share identified with a set invalid in the true graph.
    """

    partial_covers_valid: MeanAndStandardDeviation | None
    """
    The share answered with several sets, one valid.
    """

    partial_all_invalid: MeanAndStandardDeviation | None
    """
    The share answered with several sets, none valid.
    """

    refused_where_valid_set_exists: MeanAndStandardDeviation | None
    """
    The share refused though a valid set exists.
    """

    refused_correctly: MeanAndStandardDeviation | None
    """
    The share refused where no valid set exists.
    """

    @classmethod
    def from_group(cls, *, group: CellGroup) -> IdentificationRow:
        """
        :return: The group's row.
        """
        return cls(
            group=GroupColumns.from_group(group=group),
            **{
                outcome.name.lower(): group.pooled(
                    measurement=Measurement[outcome.name]
                )
                for outcome in IdentificationOutcome
            },
        )


@dataclass(kw_only=True)
class InterventionalRow(ExperimentResult):
    """
    The mean absolute error of the estimated interventional distributions.
    """

    group: GroupColumns
    """
    The row's group.
    """

    learned_set: MeanAndStandardDeviation | None
    """
    The error with the learned set, over the effects it identified.
    """

    oracle_set: MeanAndStandardDeviation | None
    """
    The error with the smallest valid set of the true graph.
    """

    no_set: MeanAndStandardDeviation | None
    """
    The error without adjustment.
    """

    @classmethod
    def from_group(cls, *, group: CellGroup) -> InterventionalRow:
        """
        :return: The group's row.
        """
        return cls(
            group=GroupColumns.from_group(group=group),
            learned_set=group.pooled(measurement=Measurement.LEARNED_ERROR),
            oracle_set=group.pooled(measurement=Measurement.ORACLE_ERROR),
            no_set=group.pooled(measurement=Measurement.UNADJUSTED_ERROR),
        )


@dataclass(kw_only=True)
class RuntimeRow(ExperimentResult):
    """
    How long learning a graph took.
    """

    group: GroupColumns
    """
    The row's group.
    """

    learning_seconds: MeanAndStandardDeviation | None
    """
    The seconds learning took.
    """

    @classmethod
    def from_group(cls, *, group: CellGroup) -> RuntimeRow:
        """
        :return: The group's row.
        """
        return cls(
            group=GroupColumns.from_group(group=group),
            learning_seconds=group.pooled(measurement=Measurement.LEARNING_SECONDS),
        )


@dataclass(kw_only=True)
class SortabilityRow(ExperimentResult):
    """
    How strongly the columns' scale reveals the causal order of a mechanism's datasets.
    """

    mechanism: Mechanism
    """
    The mechanism.
    """

    variance_sortability: MeanAndStandardDeviation | None
    """
    The share of directed paths along which the unscaled variance grows.
    """

    coefficient_of_determination_sortability: MeanAndStandardDeviation | None
    """
    The share of directed paths along which the coefficient of determination grows.
    """


# %% the report


@dataclass(kw_only=True)
class ReportSection:
    """
    One table of the report under its heading.
    """

    heading: str
    """
    The heading.
    """

    table: ExperimentsTable
    """
    The table.
    """

    reported_decimals: int = 2
    """
    How many decimals its measured quantities are reported to.
    """


class ReportText(StrEnum):
    """
    Fixed text of the report, each in a file of its own beside this module.
    """

    INTRODUCTION = "results_introduction.md"

    @property
    def path(self) -> Path:
        """
        :return: The file holding the text.
        """
        return Path(__file__).parent / self.value


class ResultFile(StrEnum):
    """
    The files of the committed results, and how each learner's file ends.
    """

    RESULTS = "results.md"
    TABLES = "tables.typ"
    LEARNER_SUFFIX = ".json.gz"


@dataclass(kw_only=True)
class BenchmarkReport:
    """
    Aggregates the runs of a benchmark into one file per learner and renders every
    learner's file into tables.
    """

    runs: Path
    """
    The directory of the run rows.
    """

    results: Path
    """
    The directory of the committed results.
    """

    tests: PairedTests = field(default_factory=PairedTests)
    """
    The paired tests between learners.
    """

    def aggregate(self) -> None:
        """
        Write one results file per learner that has runs.
        """
        runs = pd.DataFrame(
            [
                row
                for path in sorted(self.runs.glob("*.json"))
                for row in json.loads(path.read_text())
            ]
        )
        if runs.empty:
            return
        for name, learner_runs in runs.groupby("learner"):
            learner = BenchmarkLearner[name]
            LearnerResults.from_runs(learner=learner, runs=learner_runs).write(
                path=self.results / f"{learner.name.lower()}{ResultFile.LEARNER_SUFFIX}"
            )

    def learner_results(self) -> list[LearnerResults]:
        """
        :return: Every committed learner's results, in the order of the learners.
        """
        found = {
            results.learner: results
            for results in (
                LearnerResults.read(path=path)
                for path in sorted(self.results.glob(f"*{ResultFile.LEARNER_SUFFIX}"))
            )
        }
        return [found[learner] for learner in BenchmarkLearner if learner in found]

    @staticmethod
    def groups(
        *, results: list[LearnerResults], assumptions_hold: bool
    ) -> list[CellGroup]:
        """
        :return: The cells of every learner, split by whether their assumptions hold,
            pooled per learner, knowledge and mechanism, and per sample count where they
            hold.
        """
        groups = []
        for learner_results in results:
            cells = [
                cell
                for cell in learner_results.cells
                if cell.assumptions_hold is assumptions_hold
            ]

            pooling = not assumptions_hold
            for _, group_iterator in itertools.groupby(
                sorted(
                    cells,
                    key=lambda cell: BenchmarkReport.group_key(
                        cell=cell, pooling_sample_counts=pooling
                    ),
                ),
                key=lambda cell: BenchmarkReport.group_key(
                    cell=cell, pooling_sample_counts=pooling
                ),
            ):
                grouped = list(group_iterator)
                groups.append(
                    CellGroup(
                        learner=learner_results.learner,
                        knowledge=grouped[0].knowledge,
                        mechanism=grouped[0].mechanism,
                        sample_count=grouped[0].sample_count
                        if assumptions_hold
                        else None,
                        cells=grouped,
                    )
                )
        return groups

    @staticmethod
    def group_key(
        *, cell: AggregatedCell, pooling_sample_counts: bool
    ) -> tuple[int, int, int]:
        """
        :return: What orders and groups the cells of one learner: the knowledge, the
            mechanism and, unless pooled, the sample count.
        """
        return (
            list(KnowledgeCondition).index(cell.knowledge),
            list(Mechanism).index(cell.mechanism),
            0 if pooling_sample_counts else cell.sample_count,
        )

    def paired_tests(self, *, results: list[LearnerResults]) -> list[PairedTest]:
        """
        :return: For every knowledge condition and tested measurement, a test over the
            datasets where every learner that has values finished with its assumptions
            holding; Holm-corrected across all of them.
        """
        tests = []
        for knowledge, measurement in itertools.product(
            KnowledgeCondition, [each for each in Measurement if each.is_tested]
        ):
            values = {
                learner_results.learner: {
                    value.dataset: value.value
                    for value in learner_results.paired_values
                    if value.knowledge is knowledge and value.measurement is measurement
                }
                for learner_results in results
            }
            values = {
                learner: by_dataset
                for learner, by_dataset in values.items()
                if by_dataset
            }
            if len(values) < 2:
                continue
            datasets = sorted(
                set.intersection(*(set(each) for each in values.values()))
            )
            matrix = np.array(
                [
                    [by_dataset[dataset] for dataset in datasets]
                    for by_dataset in values.values()
                ]
            )
            if len(datasets) < 2 or np.all(matrix == matrix[0]):
                continue
            if len(values) == 2:
                name = "Wilcoxon signed-rank"
                result = self.tests.wilcoxon(first=matrix[0], second=matrix[1])
            else:
                name = "Friedman"
                result = self.tests.friedman(measurements=matrix)
            tests.append(
                PairedTest(
                    measurement=f"{measurement.value} ({knowledge.value})",
                    learners=", ".join(learner.value for learner in values),
                    test=name,
                    dataset_count=len(datasets),
                    mean_difference=(
                        float(np.mean(matrix[0] - matrix[1]))
                        if len(values) == 2
                        else None
                    ),
                    statistic=result.statistic,
                    p_value=result.p_value,
                    holm_adjusted_p_value=result.p_value,
                )
            )
        for test, adjusted in zip(
            tests, self.tests.holm_adjusted(p_values=[test.p_value for test in tests])
        ):
            test.holm_adjusted_p_value = adjusted
        return tests

    def sortability_rows(
        self, *, results: list[LearnerResults]
    ) -> list[SortabilityRow]:
        """
        :return: The sortability of each continuous mechanism's datasets, read from the
            first learner's results, since every learner runs on the same datasets.
        """
        if not results:
            return []
        rows = []
        for mechanism in Mechanism:
            cells = [
                cell
                for cell in results[0].cells
                if cell.mechanism is mechanism
                and cell.knowledge is KnowledgeCondition.NONE
            ]
            group = CellGroup(
                learner=results[0].learner,
                knowledge=KnowledgeCondition.NONE,
                mechanism=mechanism,
                sample_count=None,
                cells=cells,
            )
            variance = group.pooled(measurement=Measurement.VARIANCE_SORTABILITY)
            if variance is None:
                continue
            rows.append(
                SortabilityRow(
                    mechanism=mechanism,
                    variance_sortability=variance,
                    coefficient_of_determination_sortability=group.pooled(
                        measurement=Measurement.COEFFICIENT_OF_DETERMINATION_SORTABILITY
                    ),
                )
            )
        return rows

    def sections(self) -> list[ReportSection]:
        """
        :return: Every reported table with its heading.
        """
        results = self.learner_results()
        sections = []
        for holds, title in (
            (True, "assumptions hold"),
            (False, "assumptions do not hold"),
        ):
            groups = self.groups(results=results, assumptions_hold=holds)
            for heading, row_class in (
                ("Graph", GraphRow),
                ("Identification", IdentificationRow),
                ("Interventional error", InterventionalRow),
                ("Runtime", RuntimeRow),
            ):
                rows = [row_class.from_group(group=group) for group in groups]
                if row_class is InterventionalRow:
                    rows = [row for row in rows if row.oracle_set is not None]
                if rows:
                    sections.append(
                        ReportSection(
                            heading=f"{heading}, {title}", table=ExperimentsTable(rows)
                        )
                    )
        tests = self.paired_tests(results=results)
        if tests:
            sections.append(
                ReportSection(
                    heading="Paired tests, assumptions hold",
                    table=ExperimentsTable(tests),
                    reported_decimals=4,
                )
            )
        sortability = self.sortability_rows(results=results)
        if sortability:
            sections.append(
                ReportSection(
                    heading="Sortability of the continuous datasets",
                    table=ExperimentsTable(sortability),
                )
            )
        return sections

    def write(self) -> None:
        """
        Aggregate the runs, then write the markdown and Typst tables of every learner's
        results.
        """
        self.aggregate()
        sections = self.sections()
        (self.results / ResultFile.RESULTS).write_text(
            "\n\n".join(
                [
                    ReportText.INTRODUCTION.path.read_text().strip(),
                    *(
                        f"## {section.heading}\n\n"
                        f"{
                            MarkdownRenderer(
                                experiments_table=section.table,
                                reported_decimals=section.reported_decimals,
                            ).render_table()
                        }"
                        for section in sections
                    ),
                ]
            )
            + "\n"
        )
        (self.results / ResultFile.TABLES).write_text(
            "\n\n".join(
                TypstRenderer(
                    section.table, reported_decimals=section.reported_decimals
                ).render_figure(caption=section.heading)
                for section in sections
            )
            + "\n"
        )
