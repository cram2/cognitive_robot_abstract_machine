# Technical Guide

This document gives a structural overview of the pm package.
The abstract base class ProbabilisticModel defines an interface for probabilistic models that support all tractable
query types.

The class inheritance diagram for parametric distributions is shown below.

```{eval-rst}
    .. autoclasstree:: krrood.probabilistic_models.probabilistic_model krrood.probabilistic_models.distributions.distributions krrood.probabilistic_models.distributions.uniform krrood.probabilistic_models.distributions.gaussian krrood.probabilistic_models.distributions.multinomial
        :zoom:
        :namespace: krrood.probabilistic_models
        :strict:
        :caption: Inheritance Diagram for parametric distributions.
```

For bayesian networks, the next class diagram is relevant.

```{eval-rst}
    .. autoclasstree:: krrood.probabilistic_models.bayesian_network.bayesian_network
        :zoom:
        :namespace: krrood.probabilistic_models
        :strict:
        :caption: Inheritance Diagram for baysian networks.
```

For rustworkx based probabilistic circuits the next class diagram is relevant.

```{eval-rst}
    .. autoclasstree:: krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit krrood.probabilistic_models.probabilistic_circuit.rx.helper
        :zoom:
        :namespace: krrood.probabilistic_models
        :strict:
        :caption: Inheritance Diagram for probabilistic circuits implemented with rustworkx.
```
