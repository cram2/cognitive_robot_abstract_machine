# krrood-random-events

Random variables, events and their sigma algebras, shared by the probabilistic models.

krrood-random-events is one of the distributions of [krrood](https://pypi.org/project/krrood/), Knowledge Representation & Reasoning Through Object Oriented Design. All krrood distributions share the `krrood` namespace package, so their import paths do not depend on which distributions are installed. `pip install krrood` installs all of them.

It ships a C++ extension, compiled by pybind11, whose sources are in `src/random_events_lib`.

## Installation

```bash
pip install krrood-random-events
```

## Modules

- `krrood.random_events`

## Documentation

See the [random events documentation](https://cram2.github.io/cognitive_robot_abstract_machine/random_events/).
