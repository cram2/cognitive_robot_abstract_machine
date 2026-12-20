"""
How far a learner's graph over every variable disagrees with the graphs it learns over
subsets of them, measured without the true graph :cite:p:`faller2024self`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from causallearn.graph.GeneralGraph import GeneralGraph
from causallearn.graph.SHD import SHD
from causallearn.utils.DAG2CPDAG import dag2cpdag

from krrood.probabilistic_models.causal_structure.domain_causal_knowledge import (
    DomainCausalKnowledge,
)
from krrood.probabilistic_models.causal_structure.graph import (
    CausalGraph,
    MemberGraph,
)
from krrood.probabilistic_models.causal_structure.hidden_variable_graph import (
    DirectedGraphWithHiddenNodes,
)
from krrood.probabilistic_models.causal_structure.learning import (
    CausalStructureLearner,
)

# %% the graphical incompatibility score


@dataclass(kw_only=True)
class SelfCompatibility:
    """
    The graphical incompatibility score :cite:p:`faller2024self`: the mean structural
    Hamming distance between the graph a learner learns over a subset of half the
    variables and the projection of its graph over every variable onto that subset.

    .. note::
        As in the experiments of Faller et al., the projection of a causal graph is the
        latent projection of its first member graph without the bidirected edges, as
        the completed partially directed graph of the directed acyclic graph left.
    """

    subset_count: int
    """
    How many subsets of half the variables, rounded up, are drawn.
    """

    def incompatibility(
        self,
        *,
        learner: CausalStructureLearner,
        learned: CausalGraph,
        rows: pd.DataFrame,
        domain_knowledge: DomainCausalKnowledge,
        generator: np.random.Generator,
    ) -> float | None:
        """
        :param learner: What learned the graph.
        :param learned: The graph it learned over every column.
        :param rows: The rows it learned from.
        :param domain_knowledge: The tiers and required and forbidden edges it was
            given.
        :param generator: The source of the subsets.
        :return: The mean distance over the subsets; ``None`` for a graph that stands
            for no member graph or too many to list.
        """
        if not learned.has_member_graphs or learned.has_too_many_member_graphs:
            return None
        member = learned.member_graphs()[0]
        names = learned.node_names
        size = math.ceil(len(names) / 2)
        distances = []
        for _ in range(self.subset_count):
            subset = sorted(
                str(name) for name in generator.choice(names, size=size, replace=False)
            )
            relearned = learner.learn(
                rows=rows[subset],
                nodes=[learned.node(name=name) for name in subset],
                domain_knowledge=domain_knowledge.restricted_to(names=subset),
            )
            distances.append(
                SHD(
                    self.projection(member=member, subset=subset),
                    relearned.to_causal_learn_graph(),
                ).get_shd()
            )
        return float(np.mean(distances))

    @staticmethod
    def projection(*, member: MemberGraph, subset: list[str]) -> GeneralGraph:
        """
        :param member: A member graph of the graph over every variable.
        :param subset: The names of the variables to project onto.
        :return: The completed partially directed graph of the member's latent
            projection onto them without its bidirected edges, as causal-learn holds
            it.
        """
        names = [node.name for node in member.nodes()]
        projection = DirectedGraphWithHiddenNodes(
            directed=[(parent.name, child.name) for parent, child in member.edges()],
            hidden=[name for name in names if name not in subset],
            isolated=names,
        ).latent_projection()
        return dag2cpdag(
            DirectedGraphWithHiddenNodes(
                directed=[
                    (edge.parent.name, edge.child.name)
                    for edge in projection.edges()
                    if edge.is_directed
                ],
                isolated=subset,
            ).causal_learn_graph()
        )
