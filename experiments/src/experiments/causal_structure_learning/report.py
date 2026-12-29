"""
The report of the causal structure learning benchmark: the stored rows summarized into
tables, split by whether the learners' assumptions hold, with paired tests between the
learners.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

import numpy as np
import pandas as pd
from krrood.patterns.classproperty import classproperty

from experiments.causal_structure_learning.datasets import Mechanism
from experiments.causal_structure_learning.learners import (
    BenchmarkLearner,
    KnowledgeCondition,
)
from experiments.causal_structure_learning.metrics import IdentificationOutcome
from experiments.causal_structure_learning.networks import BayesianNetworkName
from experiments.causal_structure_learning.rows import StructureRun
from experiments.causal_structure_learning.statistics import PairedTest, PairedTests
from experiments.experiment_definitions import (
    ExperimentResult,
    ExperimentsTable,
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
    ADJUSTMENT_DISTANCE = "adjustment identification distance"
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
    SELF_INCOMPATIBILITY = "self-incompatibility"
    IDENTIFIED_VALID = IdentificationOutcome.IDENTIFIED_VALID
    IDENTIFIED_INVALID = IdentificationOutcome.IDENTIFIED_INVALID
    PARTIAL_COVERS_VALID = IdentificationOutcome.PARTIAL_COVERS_VALID
    PARTIAL_ALL_INVALID = IdentificationOutcome.PARTIAL_ALL_INVALID
    REFUSED_WHERE_VALID_SET_EXISTS = (
        IdentificationOutcome.REFUSED_WHERE_VALID_SET_EXISTS
    )
    REFUSED_CORRECTLY = IdentificationOutcome.REFUSED_CORRECTLY
    PARENT_ADJUSTMENT_DISTANCE = "AID, parent"
    ANCESTOR_ADJUSTMENT_DISTANCE = "AID, ancestor"
    OPTIMAL_ADJUSTMENT_DISTANCE = "AID, optimal"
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
            Measurement.SELF_INCOMPATIBILITY,
        ):
            return MeasurementFamily.GRAPH
        if self.name in IdentificationOutcome.__members__:
            return MeasurementFamily.IDENTIFICATION
        if self in self.adjustment_distances:
            return MeasurementFamily.ADJUSTMENT_DISTANCE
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
            *self.adjustment_distances,
        )

    @classproperty
    def adjustment_distances(cls) -> tuple[Measurement, ...]:
        """
        :return: The adjustment identification distances, one per strategy.
        """
        return (
            Measurement.PARENT_ADJUSTMENT_DISTANCE,
            Measurement.ANCESTOR_ADJUSTMENT_DISTANCE,
            Measurement.OPTIMAL_ADJUSTMENT_DISTANCE,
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


# %% groups of runs


@dataclass(kw_only=True)
class RunGroup:
    """
    The runs summarized into one row of a reported table.
    """

    learner: BenchmarkLearner
    """
    The learner configuration.
    """

    knowledge: KnowledgeCondition
    """
    What it was told in advance.
    """

    network: BayesianNetworkName | None
    """
    The datasets' network; ``None`` for random graphs.
    """

    mechanism: Mechanism
    """
    The datasets' mechanism.
    """

    regime_count: int
    """
    How many regimes the datasets were recorded under.
    """

    deterministic_count: int
    """
    How many of the datasets' nodes are functions of their parents without noise.
    """

    sample_count: int | None
    """
    How many rows the datasets have; ``None`` where every sample count is pooled.
    """

    runs: pd.DataFrame
    """
    The runs, as :meth:`ExperimentsTable.to_json_rows` records them.
    """

    def finished(self) -> str:
        """
        :return: How many runs finished, of how many.
        """
        finished = (self.runs["status"] == RunStatus.FINISHED.name).sum()
        return f"{finished}/{len(self.runs)}"

    def refused(self) -> int:
        """
        :return: How many runs the learner or the selector refused.
        """
        return int((self.runs["status"] == RunStatus.REFUSED.name).sum())

    def summarize(self, *, measurement: Measurement) -> MeanAndStandardDeviation | None:
        """
        :return: The measurement over the finished runs that have it, ``None`` if none
            does.
        """
        finished = self.runs[self.runs["status"] == RunStatus.FINISHED.name]
        values = measurement.values(runs=finished).dropna().tolist()
        if not values:
            return None
        return MeanAndStandardDeviation.from_measurements(measurements=values)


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

    network: BayesianNetworkName | None
    """
    The datasets' network; ``None`` for random graphs.
    """

    mechanism: Mechanism
    """
    The datasets' mechanism.
    """

    regime_count: int
    """
    How many regimes the datasets were recorded under.
    """

    deterministic_count: int
    """
    How many of the datasets' nodes are functions of their parents without noise.
    """

    rows: int | None
    """
    How many rows the datasets have; absent where every sample count is pooled.
    """

    finished: str
    """
    How many runs finished, of how many.
    """

    refused: int
    """
    How many of them the learner or the selector refused.
    """

    @classmethod
    def from_group(cls, *, group: RunGroup) -> GroupColumns:
        """
        :return: The columns naming the group.
        """
        return cls(
            learner=group.learner,
            knowledge=group.knowledge,
            network=group.network,
            mechanism=group.mechanism,
            regime_count=group.regime_count,
            deterministic_count=group.deterministic_count,
            rows=group.sample_count,
            finished=group.finished(),
            refused=group.refused(),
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

    self_incompatibility: MeanAndStandardDeviation | None
    """
    The mean structural Hamming distance between the graphs learned over subsets of the
    variables and the learned graph projected onto them.
    """

    @classmethod
    def from_group(cls, *, group: RunGroup) -> GraphRow:
        """
        :return: The group's row.
        """
        return cls(
            group=GroupColumns.from_group(group=group),
            adjacency_f1=group.summarize(measurement=Measurement.ADJACENCY_F1),
            arrowhead_f1=group.summarize(measurement=Measurement.ARROWHEAD_F1),
            structural_hamming_distance=group.summarize(
                measurement=Measurement.STRUCTURAL_HAMMING_DISTANCE
            ),
            self_incompatibility=group.summarize(
                measurement=Measurement.SELF_INCOMPATIBILITY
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
    def from_group(cls, *, group: RunGroup) -> IdentificationRow:
        """
        :return: The group's row.
        """
        return cls(
            group=GroupColumns.from_group(group=group),
            **{
                outcome.name.lower(): group.summarize(
                    measurement=Measurement[outcome.name]
                )
                for outcome in IdentificationOutcome
            },
        )


@dataclass(kw_only=True)
class AdjustmentDistanceRow(ExperimentResult):
    """
    The share of ordered pairs of nodes whose effect the learned graphs infer wrongly,
    by each adjustment strategy.
    """

    group: GroupColumns
    """
    The row's group.
    """

    parent_adjustment_distance: MeanAndStandardDeviation | None
    """
    The share by adjusting for the cause's parents.
    """

    ancestor_adjustment_distance: MeanAndStandardDeviation | None
    """
    The share by adjusting for the cause's ancestors.
    """

    optimal_adjustment_distance: MeanAndStandardDeviation | None
    """
    The share by adjusting for the optimal set.
    """

    @classmethod
    def from_group(cls, *, group: RunGroup) -> AdjustmentDistanceRow:
        """
        :return: The group's row.
        """
        return cls(
            group=GroupColumns.from_group(group=group),
            **{
                measurement.name.lower(): group.summarize(measurement=measurement)
                for measurement in Measurement.adjustment_distances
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
    def from_group(cls, *, group: RunGroup) -> InterventionalRow:
        """
        :return: The group's row.
        """
        return cls(
            group=GroupColumns.from_group(group=group),
            learned_set=group.summarize(measurement=Measurement.LEARNED_ERROR),
            oracle_set=group.summarize(measurement=Measurement.ORACLE_ERROR),
            no_set=group.summarize(measurement=Measurement.UNADJUSTED_ERROR),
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
    def from_group(cls, *, group: RunGroup) -> RuntimeRow:
        """
        :return: The group's row.
        """
        return cls(
            group=GroupColumns.from_group(group=group),
            learning_seconds=group.summarize(measurement=Measurement.LEARNING_SECONDS),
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


@dataclass(kw_only=True)
class BenchmarkReport:
    """
    The tables of a benchmark's stored rows.
    """

    rows: list[StructureRun]
    """
    The stored rows of the runs.
    """

    tests: PairedTests = field(default_factory=PairedTests)
    """
    The paired tests between learners.
    """

    @property
    def runs(self) -> pd.DataFrame:
        """
        :return: The rows as :meth:`ExperimentsTable.to_json_rows` records them.
        """
        return pd.DataFrame(ExperimentsTable(experiments=self.rows).to_json_rows())

    def groups(self, *, assumptions_hold: bool) -> list[RunGroup]:
        """
        :return: The runs whose learners' assumptions hold or not, grouped per learner,
            knowledge, network, mechanism, regime count and deterministic count, and per
            sample count where they hold; a group pools the orders of the columns.
        """
        runs = self.runs
        runs = runs[runs["assumptions_hold"] == assumptions_hold].fillna(
            {"network": ""}
        )
        keys = [
            "learner",
            "knowledge",
            "network",
            "mechanism",
            "regime_count",
            "deterministic_count",
        ]
        if assumptions_hold:
            keys.append("sample_count")
        groups = []
        for values, grouped in runs.groupby(keys, sort=False):
            (
                learner,
                knowledge,
                network,
                mechanism,
                regime_count,
                deterministic_count,
                *sample_count,
            ) = values
            groups.append(
                RunGroup(
                    learner=BenchmarkLearner[learner],
                    knowledge=KnowledgeCondition[knowledge],
                    network=BayesianNetworkName[network] if network else None,
                    mechanism=Mechanism[mechanism],
                    regime_count=int(regime_count),
                    deterministic_count=int(deterministic_count),
                    sample_count=int(sample_count[0]) if sample_count else None,
                    runs=grouped,
                )
            )
        return sorted(groups, key=lambda group: self.group_order(group=group))

    @staticmethod
    def group_order(*, group: RunGroup) -> tuple[int, int, int, int, int, int, int]:
        """
        :return: Where the group stands in a table: by learner, knowledge, network,
            mechanism, regime count, deterministic count and sample count.
        """
        return (
            list(BenchmarkLearner).index(group.learner),
            list(KnowledgeCondition).index(group.knowledge),
            (
                -1
                if group.network is None
                else list(BayesianNetworkName).index(group.network)
            ),
            list(Mechanism).index(group.mechanism),
            group.regime_count,
            group.deterministic_count,
            group.sample_count or 0,
        )

    def paired_tests(self) -> list[PairedTest]:
        """
        :return: For every knowledge condition and tested measurement, a test over the
            datasets where every learner finished with its assumptions holding;
            Holm-corrected across all of them.
        """
        runs = self.runs
        runs = runs[
            (runs["status"] == RunStatus.FINISHED.name) & runs["assumptions_hold"]
        ].fillna({"network": "", "column_order_seed_sequence": ""})
        dataset = runs[
            [
                "network",
                "mechanism",
                "node_count",
                "hidden_count",
                "regime_count",
                "deterministic_count",
                "column_order_seed_sequence",
                "sample_count",
            ]
        ].astype(str).agg(".".join, axis=1) + runs["seed_sequence"].astype(str)
        tests = []
        for knowledge, measurement in itertools.product(
            KnowledgeCondition, [each for each in Measurement if each.is_tested]
        ):
            chosen = runs["knowledge"] == knowledge.name
            table = (
                pd.DataFrame(
                    {
                        "learner": runs["learner"][chosen],
                        "dataset": dataset[chosen],
                        "value": measurement.values(runs=runs[chosen]),
                    }
                )
                .dropna()
                .pivot_table(index="dataset", columns="learner", values="value")
                .dropna()
            )
            if table.shape[1] < 2 or len(table) < 2:
                continue
            learners = [BenchmarkLearner[name] for name in table.columns]
            matrix = table.to_numpy().T
            if np.all(matrix == matrix[0]):
                continue
            if len(learners) == 2:
                name = "Wilcoxon signed-rank"
                result = self.tests.wilcoxon(first=matrix[0], second=matrix[1])
            else:
                name = "Friedman"
                result = self.tests.friedman(measurements=matrix)
            tests.append(
                PairedTest(
                    measurement=f"{measurement} ({knowledge})",
                    learners=", ".join(learners),
                    test=name,
                    dataset_count=len(table),
                    mean_difference=(
                        float(np.mean(matrix[0] - matrix[1]))
                        if len(learners) == 2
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

    def sortability_rows(self) -> list[SortabilityRow]:
        """
        :return: The sortability of each continuous mechanism's random datasets.
        """
        runs = self.runs
        rows = []
        for mechanism in Mechanism:
            of_mechanism = runs[runs["mechanism"] == mechanism.name]
            variance = Measurement.VARIANCE_SORTABILITY.values(runs=of_mechanism)
            if variance.dropna().empty:
                continue
            rows.append(
                SortabilityRow(
                    mechanism=mechanism,
                    variance_sortability=MeanAndStandardDeviation.from_measurements(
                        measurements=variance.dropna().tolist()
                    ),
                    coefficient_of_determination_sortability=MeanAndStandardDeviation.from_measurements(
                        measurements=Measurement.COEFFICIENT_OF_DETERMINATION_SORTABILITY.values(
                            runs=of_mechanism
                        )
                        .dropna()
                        .tolist()
                    ),
                )
            )
        return rows

    def sections(self) -> list[ReportSection]:
        """
        :return: Every reported table with its heading.
        """
        sections = []
        for holds, title in (
            (True, "assumptions hold"),
            (False, "assumptions do not hold"),
        ):
            groups = self.groups(assumptions_hold=holds)
            for heading, row_class in (
                ("Graph", GraphRow),
                ("Identification", IdentificationRow),
                ("Adjustment identification distance", AdjustmentDistanceRow),
                ("Interventional error", InterventionalRow),
                ("Runtime", RuntimeRow),
            ):
                rows = [row_class.from_group(group=group) for group in groups]
                if row_class is InterventionalRow:
                    rows = [row for row in rows if row.oracle_set is not None]
                if row_class is AdjustmentDistanceRow:
                    rows = [
                        row
                        for row in rows
                        if row.optimal_adjustment_distance is not None
                    ]
                if rows:
                    sections.append(
                        ReportSection(
                            heading=f"{heading}, {title}",
                            table=ExperimentsTable(experiments=rows),
                        )
                    )
        tests = self.paired_tests()
        if tests:
            sections.append(
                ReportSection(
                    heading="Paired tests, assumptions hold",
                    table=ExperimentsTable(experiments=tests),
                    reported_decimals=4,
                )
            )
        sortability = self.sortability_rows()
        if sortability:
            sections.append(
                ReportSection(
                    heading="Sortability of the continuous datasets",
                    table=ExperimentsTable(experiments=sortability),
                )
            )
        return sections

    def write(self, *, path: Path) -> None:
        """
        Write every table as a Typst figure.
        """
        path.write_text(
            "\n\n".join(
                TypstRenderer(
                    experiments_table=section.table,
                    reported_decimals=section.reported_decimals,
                ).render_figure(caption=section.heading)
                for section in self.sections()
            )
            + "\n"
        )
