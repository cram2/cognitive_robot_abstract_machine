"""
Tests for reading the graphs of the external learners, their programs replaced by
writing an output they would write.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pandas as pd
import pytest
from typing_extensions import Callable

from krrood.probabilistic_models.causal_structure.domain_causal_knowledge import (
    DomainCausalKnowledge,
)
from krrood.probabilistic_models.causal_structure.graph import (
    EdgeMark,
    EdgeMarkedGraph,
    GraphNode,
)
from krrood.probabilistic_models.causal_structure.hidden_variable_graph import (
    DirectedGraphWithHiddenNodes,
)

from experiments.causal_structure_learning.exceptions import ExternalLearnerFailed
from experiments.causal_structure_learning.external_learners import (
    PcalgMethod,
    PcalgStructureLearner,
    TetradAlgorithm,
    TetradStructureLearner,
)

# %% replacing the programs


def output_named(name: str) -> Path:
    """
    :return: The stored output of that name.
    """
    return Path(__file__).parent / "external_outputs" / name


def program_writing(
    *,
    output: Path,
    file_name_of: Callable[[list[str]], str | Path],
    return_code: int = 0,
) -> Callable[..., subprocess.CompletedProcess]:
    """
    :param output: The file the program would write.
    :param file_name_of: Where in its arguments the program is told to write it.
    :param return_code: How the program ends.
    :return: A stand-in for :func:`subprocess.run` that copies the file there.
    """

    def run(arguments: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        if return_code == 0:
            shutil.copy(output, file_name_of(arguments))
        return subprocess.CompletedProcess(arguments, return_code, "", "failed")

    return run


def marks_of(graph: EdgeMarkedGraph) -> set[tuple[str, EdgeMark, EdgeMark, str]]:
    """
    :return: Each edge as its ends' names and marks, its first end first by name.
    """
    return {
        (edge.first.name, edge.mark_at_first, edge.mark_at_second, edge.second.name)
        if edge.first.name < edge.second.name
        else (
            edge.second.name,
            edge.mark_at_second,
            edge.mark_at_first,
            edge.first.name,
        )
        for edge in graph.edges()
    }


@pytest.fixture
def nodes() -> list[GraphNode]:
    """
    :return: Nodes A, B and C.
    """
    return [DirectedGraphWithHiddenNodes.node_named(name=name) for name in "ABC"]


@pytest.fixture
def rows() -> pd.DataFrame:
    """
    :return: Two rows over A, B and C.
    """
    return pd.DataFrame({"A": [0, 1], "B": [1, 0], "C": [0, 1]})


# %% Tetrad


def test_tetrads_edges_are_read_with_their_marks(
    nodes, rows, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        subprocess,
        "run",
        program_writing(
            output=output_named("tetrad_graph.tetrad"),
            file_name_of=lambda arguments: (
                Path(arguments[arguments.index("--out") + 1]) / "graph_out.txt"
            ),
        ),
    )

    graph = TetradStructureLearner(
        algorithm=TetradAlgorithm.FAST_CAUSAL_INFERENCE
    ).learn(rows=rows, nodes=nodes, domain_knowledge=DomainCausalKnowledge())

    assert marks_of(graph) == {
        ("A", EdgeMark.CIRCLE, EdgeMark.ARROW, "B"),
        ("B", EdgeMark.ARROW, EdgeMark.TAIL, "C"),
    }


def test_a_failing_program_raises(nodes, rows, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        subprocess,
        "run",
        program_writing(
            output=output_named("tetrad_graph.tetrad"), file_name_of=str, return_code=1
        ),
    )

    with pytest.raises(ExternalLearnerFailed):
        TetradStructureLearner(algorithm=TetradAlgorithm.FAST_CAUSAL_INFERENCE).learn(
            rows=rows, nodes=nodes, domain_knowledge=DomainCausalKnowledge()
        )


# %% pcalg


def test_pcalgs_matrix_is_read_with_the_mark_at_the_column(
    nodes, rows, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        subprocess,
        "run",
        program_writing(
            output=output_named("pcalg_graph.json"),
            file_name_of=lambda arguments: arguments[-1],
        ),
    )

    graph = PcalgStructureLearner(method=PcalgMethod.FAST_CAUSAL_INFERENCE).learn(
        rows=rows, nodes=nodes, domain_knowledge=DomainCausalKnowledge()
    )

    assert marks_of(graph) == {
        ("A", EdgeMark.CIRCLE, EdgeMark.ARROW, "B"),
        ("B", EdgeMark.ARROW, EdgeMark.TAIL, "C"),
    }
