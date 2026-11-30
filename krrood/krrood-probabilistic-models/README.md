# krrood-probabilistic-models

A clean, unifying and documented interface to probabilistic models, such as probabilistic circuits, Bayesian networks and joint probability trees.

krrood-probabilistic-models is one of the distributions of [krrood](https://pypi.org/project/krrood/), Knowledge Representation & Reasoning Through Object Oriented Design. All krrood distributions share the `krrood` namespace package, so their import paths do not depend on which distributions are installed. `pip install krrood` installs all of them.

## Installation

```bash
pip install krrood-probabilistic-models
```

Optional features:

- `pip install "krrood-probabilistic-models[jax]"`
- `pip install "krrood-probabilistic-models[torch]"`
- `pip install "krrood-probabilistic-models[jpt]"` for joint probability trees, the default learning method of relational circuits
- `pip install "krrood-probabilistic-models[gui]"` for the Qt GUI in `krrood.probabilistic_models.gui`

## Modules

- `krrood.probabilistic_models`

## Documentation

See the [probabilistic models documentation](https://cram2.github.io/cognitive_robot_abstract_machine/probabilistic_model/).
