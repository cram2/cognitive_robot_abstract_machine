"""
Discrete Bayesian networks of the bnlearn repository :cite:p:`scutari2010learning`,
downloaded once into a cache and read into structural causal models, so the benchmark
also runs on structures that domain experts drew rather than a random generator.
"""

from __future__ import annotations

import gzip
import re
import urllib.request
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np

from krrood.probabilistic_models.causal_structure.hidden_variable_graph import (
    DirectedGraphWithHiddenNodes,
)

from experiments.causal_structure_learning.structural_causal_models import (
    CategoricalMechanism,
    StructuralCausalModel,
)

# %% the networks


class BayesianNetworkName(StrEnum):
    """
    A discrete network of the bnlearn repository.
    """

    ASIA = "asia"
    SACHS = "sachs"
    CHILD = "child"
    INSURANCE = "insurance"
    ALARM = "alarm"

    @property
    def url(self) -> str:
        """
        :return: Where the repository serves the network in the Bayesian interchange
            format, compressed.
        """
        return f"https://www.bnlearn.com/bnrepository/{self.value}/{self.value}.bif.gz"


# %% reading a network


@dataclass(kw_only=True)
class BayesianNetworkFile:
    """
    A network's file in the Bayesian interchange format, downloaded into a cache the
    first time it is read.
    """

    name: BayesianNetworkName
    """
    The network.
    """

    cache_directory: Path
    """
    The directory the downloaded files are kept in.
    """

    @property
    def path(self) -> Path:
        """
        :return: The file, downloaded if the cache does not hold it yet.
        """
        path = self.cache_directory / f"{self.name.value}.bif"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(self.name.url) as response:
                path.write_bytes(gzip.decompress(response.read()))
        return path

    def model(self) -> StructuralCausalModel:
        """
        :return: The network as a structural causal model, each node's levels numbered
            in the order the file lists its states, with no hidden node.
        """
        text = self.path.read_text()
        levels = {
            name: [state.strip() for state in states.split(",")]
            for name, states in re.findall(
                r"variable\s+(\S+)\s*\{[^{]*\{([^}]*)\}", text
            )
        }
        mechanisms = {}
        for head, body in re.findall(
            r"probability\s*\(\s*(.*?)\s*\)\s*\{(.*?)\}", text, re.S
        ):
            child, _, parent_text = head.partition("|")
            child = child.strip()
            parents = [name.strip() for name in parent_text.split(",") if name.strip()]
            table = np.zeros([len(levels[name]) for name in [*parents, child]])
            if not parents:
                table[:] = self.numbers(
                    text=re.search(r"table\s+(.*?);", body, re.S).group(1)
                )
            for states, values in re.findall(r"\((.*?)\)\s*(.*?);", body, re.S):
                index = tuple(
                    levels[parent].index(state.strip())
                    for parent, state in zip(parents, states.split(","))
                )
                table[index] = self.numbers(text=values)
            mechanisms[child] = CategoricalMechanism(
                parents=parents, table=table / table.sum(axis=-1, keepdims=True)
            )
        return StructuralCausalModel(
            graph=DirectedGraphWithHiddenNodes(
                directed=[
                    (parent, child)
                    for child, mechanism in mechanisms.items()
                    for parent in mechanism.parents
                ],
                isolated=list(levels),
            ),
            mechanisms=mechanisms,
        )

    @staticmethod
    def numbers(*, text: str) -> list[float]:
        """
        :param text: Probabilities separated by commas.
        :return: The probabilities.
        """
        return [float(value) for value in text.split(",")]
