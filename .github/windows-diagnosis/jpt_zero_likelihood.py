"""Temporary: print a seeded real+symbol tree's splits, leaf bounds and zero-likelihood rows."""
from enum import Enum

import numpy as np
import pandas as pd

import krrood.probabilistic_models.learning.structure.jpt.jpt as jpt_module
from krrood.probabilistic_models.learning.structure.jpt.variables import infer_variables_from_dataframe
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import UnivariateContinuousLeaf


class Letter(Enum):
    A = 0
    B = 1
    C = 2

    def __hash__(self):
        return hash(self.value)


splits = []
Original = jpt_module.Impurity


class RecordingImpurity:
    def __init__(self, **kw):
        self._impurity = Original(**kw)

    def compute_best_split(self, start, end):
        gain = self._impurity.compute_best_split(start, end)
        splits.append((start, end, float(gain).hex(), self._impurity.best_split_pos, self._impurity.best_var))
        return gain

    def __getattr__(self, name):
        return getattr(self._impurity, name)


jpt_module.Impurity = RecordingImpurity
print("numpy", np.__version__, "pandas", pd.__version__)
generator = np.random.default_rng(1)
letters = list(Letter)
data = pd.DataFrame({
    "integer": np.concatenate((generator.integers(0, 4, 50), generator.integers(7, 10, 50))).astype(int),
    "real": generator.normal(2, 4, 100).astype(np.float32),
    "symbol": [letters[i] for i in generator.integers(0, 3, 100)],
})[["real", "symbol"]]
print("data sha", __import__("hashlib").sha256(data["real"].to_numpy().tobytes()).hexdigest())
tree = jpt_module.JointProbabilityTree(
    annotated_variables=infer_variables_from_dataframe(data), minimum_samples_per_leaf=10, keep_sample_indices=True
)
circuit = tree.fit(data)
for split in splits:
    print("split", split)
for index, leaf in enumerate(tree.root.subcircuits):
    print("leaf", index, sorted(int(i) for i in leaf.sample_indices))
for node in circuit.leaves:
    if isinstance(node, UnivariateContinuousLeaf):
        interval = node.distribution.interval
        print("continuous", type(node.distribution).__name__, float(interval.lower).hex(), interval.left, float(interval.upper).hex(), interval.right)
events = data.to_numpy()
likelihood = circuit.likelihood(events)
as_float = circuit.likelihood(np.column_stack([data["real"].to_numpy(np.float64).astype(object), events[:, 1]]))
for row in np.flatnonzero(likelihood == 0):
    print("zero row", row, repr(events[row, 0]), type(events[row, 0]).__name__, float(events[row, 0]).hex(), "float64 likelihood", as_float[row])
print("zero rows", int((likelihood == 0).sum()), "with float64 values", int((as_float == 0).sum()))

# per product: children, their parameters and their log-likelihood of the first zero row (or row 19)
zero = np.flatnonzero(likelihood == 0)
row = int(zero[0]) if len(zero) else 19
circuit.log_likelihood(events=events)
graph = circuit.graph
print("nodes", len(circuit.nodes()), "in-degree-0", [i for i in graph.node_indices() if graph.in_degree(i) == 0], "root", circuit.root.index, "layers", [len(layer) for layer in circuit.layers])
print("layered nodes", sum(len(layer) for layer in circuit.layers))
for product_index, (log_weight, product) in enumerate(circuit.root.log_weighted_subcircuits):
    contains = row in set(int(i) for i in tree.root.subcircuits[product_index].sample_indices) if hasattr(tree.root.subcircuits[product_index], "sample_indices") else None
    print("product", product_index, product.index, float(log_weight).hex(), "has row", contains, "result", float(product.result_of_current_query[row]))
    for child in product.subcircuits:
        distribution = getattr(child, "distribution", None)
        detail = None
        if distribution is not None and hasattr(distribution, "interval"):
            detail = (float(distribution.interval.lower).hex(), float(distribution.interval.upper).hex())
        elif distribution is not None and hasattr(distribution, "probabilities"):
            detail = dict(distribution.probabilities)
        print("   child", child.index, type(child).__name__, type(distribution).__name__, [v.name for v in child.variables], detail, "result", float(child.result_of_current_query[row]))
