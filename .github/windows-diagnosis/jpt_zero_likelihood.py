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
