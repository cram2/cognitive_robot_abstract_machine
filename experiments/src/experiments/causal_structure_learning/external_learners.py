"""
Learners of other libraries run as external programs, Tetrad's causal-cmd
(https://github.com/bd2kccd/causal-cmd) and the R package pcalg, each only where an
environment variable names its program.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
from causallearn.utils.PCUtils.BackgroundKnowledge import (
    BackgroundKnowledge as CausalLearnKnowledge,
)

from krrood.probabilistic_models.causal_structure.ancestral_graph import AncestralGraph
from krrood.probabilistic_models.causal_structure.graph import (
    EdgeMark,
    GraphEdge,
    GraphNode,
)
from krrood.probabilistic_models.causal_structure.learning import (
    DiscretizedTableStructureLearner,
)

from experiments.causal_structure_learning.exceptions import ExternalLearnerFailed

# %% the external programs


class ExternalProgram(StrEnum):
    """
    An external program, by the environment variable that names its path.
    """

    CAUSAL_COMMAND_JAR = "CAUSAL_CMD_JAR"
    """
    Tetrad's causal-cmd jar.
    """

    R_SCRIPT = "RSCRIPT"
    """
    An Rscript whose library has pcalg and jsonlite.
    """

    @property
    def path(self) -> Path | None:
        """
        :return: The program, ``None`` if the environment does not name it.
        """
        value = os.environ.get(self)
        return None if value is None else Path(value)


# %% Tetrad


class TetradAlgorithm(StrEnum):
    """
    An algorithm of Tetrad's causal-cmd that learns a partial ancestral graph, by its
    command line name.
    """

    FAST_CAUSAL_INFERENCE = "fci"
    REALLY_FAST_CAUSAL_INFERENCE = "rfci"
    GREEDY_FAST_CAUSAL_INFERENCE = "gfci"
    GREEDY_RELAXATIONS_FAST_CAUSAL_INFERENCE = "grasp-fci"

    @property
    def options(self) -> list[str]:
        """
        :return: The algorithm's options: the G² test, BDeu for the score-based ones, and
            the complete orientation rules where it has them.
        """
        complete_rules = ["--completeRuleSetUsed", "--doDiscriminatingPathRule"]
        match self:
            case TetradAlgorithm.FAST_CAUSAL_INFERENCE:
                return [
                    "--test",
                    "g-square-test",
                    *complete_rules,
                    "--possibleMsepDone",
                ]
            case TetradAlgorithm.REALLY_FAST_CAUSAL_INFERENCE:
                return ["--test", "g-square-test"]
            case _:
                return [
                    "--test",
                    "g-square-test",
                    "--score",
                    "bdeu-score",
                    *complete_rules,
                ]


class TetradEndpoint(StrEnum):
    """
    How causal-cmd writes the end of an edge.
    """

    CIRCLE = "o"
    ARROW_AT_START = "<"
    ARROW_AT_END = ">"
    TAIL = "-"

    @property
    def mark(self) -> EdgeMark:
        """
        :return: The same mark on a :class:`GraphEdge`.
        """
        match self:
            case TetradEndpoint.CIRCLE:
                return EdgeMark.CIRCLE
            case TetradEndpoint.TAIL:
                return EdgeMark.TAIL
            case _:
                return EdgeMark.ARROW


@dataclass(kw_only=True)
class TetradStructureLearner(DiscretizedTableStructureLearner[AncestralGraph]):
    """
    A partial ancestral graph learned by Tetrad's causal-cmd from discrete columns.

    It ignores domain knowledge.
    """

    algorithm: TetradAlgorithm
    """
    The algorithm.
    """

    significance_level: float = 0.05
    """
    The level below which a test's p-value rejects independence.
    """

    def learn_edges(
        self,
        *,
        levels: npt.NDArray[np.integer],
        nodes: list[GraphNode],
        domain_knowledge: CausalLearnKnowledge,
    ) -> list[GraphEdge]:
        """
        :raises ExternalLearnerFailed: If causal-cmd ends with an error.
        """
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            pd.DataFrame(levels, columns=[node.name for node in nodes]).to_csv(
                directory / "rows.csv", index=False
            )
            done = subprocess.run(
                [
                    "java",
                    "-Xmx2g",
                    "-jar",
                    str(ExternalProgram.CAUSAL_COMMAND_JAR.path),
                    "--algorithm",
                    self.algorithm,
                    "--data-type",
                    "discrete",
                    "--dataset",
                    str(directory / "rows.csv"),
                    "--delimiter",
                    "comma",
                    "--alpha",
                    str(self.significance_level),
                    "--prefix",
                    "graph",
                    "--out",
                    str(directory),
                    "--skip-validation",
                    *self.algorithm.options,
                ],
                capture_output=True,
                text=True,
            )
            if done.returncode != 0:
                raise ExternalLearnerFailed(
                    program=ExternalProgram.CAUSAL_COMMAND_JAR,
                    output=(done.stderr or done.stdout)[-2000:],
                )
            text = (directory / "graph_out.txt").read_text()
        node_of = {node.name: node for node in nodes}
        listed = text.split("Graph Edges:")[1].split("Graph Attributes:")[0]
        return [
            GraphEdge(
                first=node_of[first],
                second=node_of[second],
                mark_at_first=TetradEndpoint(at_first).mark,
                mark_at_second=TetradEndpoint(at_second).mark,
            )
            for first, at_first, at_second, second in re.findall(
                r"^\d+\.\s+(\S+)\s+([o<-])-([o>-])\s+(\S+)", listed, re.M
            )
        ]


# %% pcalg


class PcalgMethod(StrEnum):
    """
    A pcalg function that learns a partial ancestral graph.
    """

    FAST_CAUSAL_INFERENCE = "fci"
    REALLY_FAST_CAUSAL_INFERENCE = "rfci"


class PcalgMark(IntEnum):
    """
    How pcalg's adjacency matrix marks an end: entry ``[i, j]`` is the mark the edge
    between nodes ``i`` and ``j`` shows at ``j``.
    """

    CIRCLE = 1
    ARROW = 2
    TAIL = 3

    @property
    def mark(self) -> EdgeMark:
        """
        :return: The same mark on a :class:`GraphEdge`.
        """
        return EdgeMark[self.name]


@dataclass(kw_only=True)
class PcalgStructureLearner(DiscretizedTableStructureLearner[AncestralGraph]):
    """
    A partial ancestral graph learned by pcalg with the G² test on discrete columns.

    It ignores domain knowledge.
    """

    method: PcalgMethod
    """
    The pcalg function.
    """

    significance_level: float = 0.05
    """
    The level below which a test's p-value rejects independence.
    """

    def learn_edges(
        self,
        *,
        levels: npt.NDArray[np.integer],
        nodes: list[GraphNode],
        domain_knowledge: CausalLearnKnowledge,
    ) -> list[GraphEdge]:
        """
        :raises ExternalLearnerFailed: If the R script ends with an error.
        """
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            pd.DataFrame(levels, columns=[node.name for node in nodes]).to_csv(
                directory / "rows.csv", index=False
            )
            done = subprocess.run(
                [
                    str(ExternalProgram.R_SCRIPT.path),
                    str(Path(__file__).parent / "pcalg_learner.R"),
                    str(directory / "rows.csv"),
                    self.method,
                    str(self.significance_level),
                    str(directory / "graph.json"),
                ],
                capture_output=True,
                text=True,
            )
            if done.returncode != 0:
                raise ExternalLearnerFailed(
                    program=ExternalProgram.R_SCRIPT, output=done.stderr[-2000:]
                )
            learned = json.loads((directory / "graph.json").read_text())
        node_of = {node.name: node for node in nodes}
        names, matrix = learned["nodes"], learned["amat"]
        return [
            GraphEdge(
                first=node_of[names[first]],
                second=node_of[names[second]],
                mark_at_first=PcalgMark(matrix[second][first]).mark,
                mark_at_second=PcalgMark(matrix[first][second]).mark,
            )
            for first in range(len(names))
            for second in range(first + 1, len(names))
            if matrix[first][second]
        ]
