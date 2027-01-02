---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.16.4
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Underspecified Queries and Generative Backends

A match built with {py:func}`~krrood.entity_query_language.factories.an` is **selective by
default**: `an(Type)(field=value).from_(domain=...)` selects from the given domain, and a domain-less
`an(Type)` selects from the SymbolGraph (for `Symbol` types). To instead **construct new
instances** from an
underspecified match, evaluate it with an explicit *generative backend* — either
{py:class}`~krrood.parametrization.probabilistic_backend.ProbabilisticBackend` (samples a probabilistic
model) or {py:class}`~krrood.entity_query_language.backends.EntityQueryLanguageGenerativeBackend`
(deterministically enumerates discrete domains and constructs an instance per combination).

This page explains:

1. How to build an underspecified query.
2. What each type of field specification means.
3. The crucial difference between specifying something in the **factory kwargs** versus in a
   **`.where()` condition**.
4. How to run the query with the {py:class}`~krrood.parametrization.probabilistic_backend.ProbabilisticBackend`.
5. How to leave open which parts an instance has, and let a learned model draw them.

---

## Building an Underspecified Query

Call `an(MyClass)` with a *type* (and no `domain`) — then immediately invoke the result with
keyword arguments that constrain each field:

```python
from krrood.entity_query_language.factories import an, a

query = a(KRROODPosition)
```

The returned object is a {py:class}`~krrood.entity_query_language.query.match.Match` and supports
`.where()` and nesting patterns. It reads like an instance of the matched class, so
`query.x` is that attribute symbolically and can be referenced in `.where()` conditions
without a separate `.resolve()` call. Use `the(MyClass)` instead of `an(MyClass)` when exactly one solution is
expected.

---

## Field Specification: Three Kinds of Values

Every keyword argument passed to the factory call carries a distinct meaning for a *generative*
backend. The semantics below describe the
{py:class}`~krrood.parametrization.probabilistic_backend.ProbabilisticBackend` (conditioning, truncation,
sampling).

```{note}
The deterministic
{py:class}`~krrood.entity_query_language.backends.EntityQueryLanguageGenerativeBackend` instead
*enumerates*: concrete literals and `variable(..., domain=...)` are used directly, unstated
enum fields are enumerated over their members, and an unstated field of any other type keeps
its default, or raises `UnstatedFieldCannotBeGenerated` if it has none. Under the default
*selective* evaluation (no generative backend), the same kwargs act
as ordinary structural equality conditions over existing objects.
```

### An unstated field — free variable

```python
query = a(KRROODPosition)
```

A field the pattern does not state is *unconstrained*.  With the `ProbabilisticBackend`, the
backend samples a value for that dimension from the **marginal** of the probabilistic model —
no restriction is applied.  `...` stands for elements of a collection, or asks for the value
of a field (see [Match](match.md)).

A generative backend's `unstated_field_treatment` decides which unstated fields it fills:

- `UnstatedFieldTreatment.KEEP_DEFAULTS` fills only fields without a default; the default of
  the `EntityQueryLanguageGenerativeBackend`, since every enum field it fills multiplies the
  instances it enumerates.
- `UnstatedFieldTreatment.OVERWRITE_DEFAULTS` fills fields with a default too; the default of the
  `ProbabilisticBackend`.
- `UnstatedFieldTreatment.FILL_EVERY_FIELD_AND_PART` also fills an optional field holding a
  dataclass, one with a default or typed `Part | None`, as a nested pattern, except where a
  pattern enclosing it already builds that dataclass, so generation always ends.

The first two leave such an optional part at its default, or `None` without one.  A required
field that would close a cycle of nested patterns raises `RequiredFieldsFormACycle`: state it
in the pattern.

```python
from krrood.entity_query_language.query.unstated_fields import UnstatedFieldTreatment

backend = ProbabilisticBackend(unstated_field_treatment=UnstatedFieldTreatment.KEEP_DEFAULTS)
```

```{important}
The `ProbabilisticBackend` generates fields whose Python type appears in
{py:data}`krrood.random_events.variable.compatible_types` — currently `int`, `float`, `bool`,
and `enum.Enum` subclasses.  A
required field holding a dataclass is generated as a nested pattern of that dataclass.  A field
it cannot generate keeps its default, is `None` if its type admits it, and otherwise raises
`UnstatedFieldCannotBeGenerated`.  Evaluating
a pattern states the fields it generates in the pattern: its fields are generated once, by the first
backend that evaluates it.
```

### Concrete literal — conditioning assignment

```python
query = a(KRROODPosition)(x=0.5)
```

A concrete value becomes a **conditioning assignment**: the model is updated to
`P(y, z | x = 0.5)` before any samples are drawn.  This is the Bayesian "evidence"
operation — you know the exact value of the field and you want the rest of the sample
to be consistent with it.

```{note}
This is fundamentally different from a `.where(query.x == 0.5)` filter (see below).
A kwargs literal conditions the *model* first; a `.where` condition filters the *samples*
after the model has already been conditioned.
```

### `variable(...)` with a domain — truncation assignment

```python
from krrood.entity_query_language.factories import variable

query = a(KRROODPosition)(z=variable(int, domain=[1, 2, 3]))
```

A KRROOD {py:func}`~krrood.entity_query_language.factories.variable` passes the field's domain
as a **truncation constraint** to the model.  All other dimensions remain unaffected.

### A domain for a field that only some parts have

A condition can give the same domain to a field that only some parts of a pattern have. It is an
`implies` whose antecedent is a type check and whose consequent is that the field is in a literal
collection, such as a list, tuple or set:

```python
plan = a(WorkPlan)(steps=[a(DrillStep)(), a(WaitStep)()])
step = variable_from(plan.steps)
plan.where(
    for_all(
        step,
        implies(HasType(variable=step, types_=DrillStep), in_(step.tool, tools)),
    )
)
```

Every `DrillStep` that does not state its tool then chooses one of `tools`, as if its pattern said
`tool=variable(Tool, tools)`; the other steps are unaffected. `contains(tools, step.tool)`
works alike, and a single part can be named directly, as in `plan.steps[0]`, without `for_all`.

It remains a condition: an optional field is chosen too, so add `None` to the collection if the field may stay
unset, and an instance whose stated value is not in the collection is refused.

---

## Factory kwargs vs. `.where()` — the key difference

Both kwargs and `.where()` constrain what the backend produces, but they operate at
**different stages** of the probabilistic pipeline:

| | **Factory kwargs** | **`.where()` condition** |
|---|---|---|
| **When applied** | Before sampling — modifies the model | After conditioning — truncates the (already-conditioned) distribution |
| **What it expresses** | A constraint on a *single field* | A constraint that may relate *multiple fields* |
| **Probabilistic effect** | Conditioning (`P(rest \| field = value)`) or truncation of one marginal | Truncation of the joint distribution to a region |
| **Typical use** | "Fix `x` to 0.5", "restrict `z` to {1,2,3}" | "`x > 0.5`", "`type > charge`" |

### When to use kwargs

Use factory kwargs when you know the value of a field (or its allowed set) **independently** of
the other fields.  The generative model gets updated with this information first, so the remaining
free fields are sampled in a way that is statistically consistent with your constraint.

### When to use `.where()`

Use `.where()` when your constraint involves a **relationship between two or more fields**, or an
**inequality range** on a single field that cannot be expressed as a finite set.  The `.where()`
condition is translated into a truncation event that carves a region out of the already-conditioned
joint distribution.

```python
query = a(KRROODPose)(
    position=a(KRROODPosition),
    orientation=KRROODOrientation(x=0.0, y=0.0, z=0.0, w=1.0),  # ← kwargs: condition the model
)
query.where(query.position.x > 0.5)   # ← .where(): truncate the conditioned distribution
```

Here `orientation` is fixed via kwargs (Bayesian conditioning), while `x > 0.5` is a
post-conditioning truncation because it describes a half-open interval rather than a single value.

```{note}
**Performance of `.where()` conditions depends on the algebra of the constraint.**
If your condition belongs to the *product algebra* (axis-aligned box constraints such as
`x > 0.5` or `z in {1, 2, 3}`), the truncation is computed exactly and sampling remains fast.
Conditions that fall *outside* the product algebra (e.g. `field_a > field_b`) cannot be
expressed as a closed-form event and require **rejection sampling**, which is slower and may
need many more samples to produce the requested number of results. The same holds for conditions on
values the model does not cover, such as a field that `__post_init__` computes.

`ProbabilisticBackend` treats every sample as a proposal: it checks the instance against the whole
query and draws rejected ones anew, up to `maximum_number_of_proposals`. Once that is reached, it
gives fewer instances than asked for, or none.
```

---

## Running the Query with ProbabilisticBackend

Once the query is built, pass it to a backend to obtain instances:

```{code-cell} ipython3
:tags: [raises-exception]

from dataclasses import dataclass
from krrood.entity_query_language.factories import an, variable
from krrood.parametrization.probabilistic_backend import ProbabilisticBackend

@dataclass
class Position:
    x: float
    y: float
    z: float

# All fields free — samples from the prior
query = a(Position)

backend = ProbabilisticBackend(number_of_samples=5)
positions = list(query.evaluate(backend=backend))
for p in positions:
    print(p)
```

### Example: conditioning on a literal

```python
# Fix x=0.5; sample y and z from P(y, z | x=0.5)
query = a(Position)(x=0.5)
positions = list(query.evaluate(backend=ProbabilisticBackend(number_of_samples=5)))
assert all(p.x == 0.5 for p in positions)
```

### Example: restricting a field to a discrete set

```python
# z is sampled only from {1, 2, 3}
query = a(Position)(z=variable(int, domain=[1, 2, 3]))
positions = list(query.evaluate(backend=ProbabilisticBackend(number_of_samples=5)))
assert all(p.z in (1, 2, 3) for p in positions)
```

### Example: cross-field constraint via `.where()`

```python
# Sample only poses where position.x > 0.5.
# The orientation is fixed by conditioning (kwargs); the x constraint is a range filter (.where).
query = a(Pose)(
    position=a(Position),
    orientation=Orientation(x=0.0, y=0.0, z=0.0, w=1.0),
)
query.where(query.position.x > 0.5)

poses = list(query.evaluate(backend=ProbabilisticBackend(number_of_samples=10)))
assert all(p.position.x > 0.5 for p in poses)
```

### Example: nested underspecified objects

Complex action types can be described by nesting multiple `an(...)` calls.
Each level of nesting introduces its own field constraints independently:

```python
query = a(NestedAction)(
    obj=apple,                                         # condition: exactly this apple instance
    pose=a(Pose)(
        position=a(Position)(
            x=0.02,                                    # condition: x is exactly 0.02
        ),                                             # y and z are free
        orientation=an(Orientation)(
            w=variable(float, domain=[0.0, 1.0]),      # truncate: w in {0.0, 1.0}
        ),
    ),
)
```

- `obj=apple` is a **literal** — it conditions the model on that exact `Apple` instance.
  Using `variable(Apple, domain=[apple])` would instead create a truncation constraint, which
  has different probabilistic semantics.
- `position.x = 0.02` conditions the model: `P(y, z, orientation | x=0.02)`.
- `orientation.w` is truncated to `{0.0, 1.0}`.
- All remaining fields are sampled freely.

---

## Using a Custom Model Registry (e.g. a Learned JPT)

By default, `ProbabilisticBackend` uses a
{py:class}`~krrood.parametrization.model_registries.FullyFactorizedRegistry` that returns an
independent (fully-factorized) model over the free variables.  For realistic robot tasks you
usually want a **learned** model that captures correlations between fields — for example a
*Joint Probability Tree* (JPT) trained on recorded execution data.

You can inject a pre-trained
{py:class}`~krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit.ProbabilisticCircuit`
via a {py:class}`~krrood.parametrization.model_registries.DictRegistry`, which maps each target
class to its own model:

```python
import json
from krrood.adapters.json_serializer import from_json
from krrood.parametrization.probabilistic_backend import ProbabilisticBackend
from krrood.entity_query_language.factories import an
from krrood.parametrization.model_registries import DictRegistry
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import ProbabilisticCircuit

# Load a pre-trained circuit (e.g. a JPT saved to disk)
with open("nested_action_model.json", "r") as f:
    learned_model: ProbabilisticCircuit = from_json(json.load(f))

# Register the model for the target class
registry = DictRegistry({NestedAction: learned_model})

# Build the underspecified query as usual
query = a(NestedAction)(
    obj=Body(name="mug"),
    pose=a(KRROODPose)(
        position=a(KRROODPosition),
        orientation=a(KRROODOrientation),
    ),
)

# Pass the registry to the backend
backend = ProbabilisticBackend(registry, number_of_samples=10)
samples = list(query.evaluate(backend=backend))
```

The backend calls `registry.get_model(parameters)` to retrieve the model before conditioning and
sampling, so swapping in a JPT or any other
{py:class}`~krrood.probabilistic_models.probabilistic_model.ProbabilisticModel` requires no changes to the
query itself.

---

## Leaving the Structure of an Instance Open

The number, classes and order of the parts in a collection are its *structure*. A
{py:class}`~krrood.probabilistic_models.probabilistic_circuit.relational.relational_probabilistic_circuit.RelationalProbabilisticCircuit`
learns the structure of every relation of a class, so a query may leave it open. The backend then
draws the structure of every instance first, and the values of its fields given that structure:

```python
from krrood.parametrization.model_registries import RelationalCircuitRegistry
from krrood.probabilistic_models.probabilistic_circuit.relational.relational_probabilistic_circuit import (
    RelationalProbabilisticCircuit,
)

@dataclass
class Dish:
    calories: float

@dataclass
class Starter(Dish): ...

@dataclass
class MainCourse(Dish): ...

@dataclass
class Dessert(Dish): ...

@dataclass
class Menu:
    price: float
    courses: list[Dish]

circuit = RelationalProbabilisticCircuit().fit(instances=menus)  # menus seen before
backend = ProbabilisticBackend(
    model_registry=RelationalCircuitRegistry(relational_probabilistic_circuit=circuit)
)
drawn_menus = list(a(Menu)().limit(n=10).evaluate(backend=backend))
```

A query states as much of the structure as it needs to:

| Query | Structures it allows |
|---|---|
| `a(Menu)()` | every structure the circuit gives a probability |
| `a(Menu)(courses=[a(Starter)(), ...])` | the menus that begin with a starter |
| `a(Menu)(courses=[..., a(Dessert)()])` | the menus that end with a dessert |
| `or_(a(Menu)(courses=[a(MainCourse)()]), a(Menu)(courses=[a(Starter)(), a(MainCourse)()]))` | one of the two menus |

In a set, `...` allows further parts besides the stated ones.

### Conditions on the structure

Conditions on the class of the part at a position restrict the structures, and combine with
`and_`, `or_` and `not_`. A negative index counts from the end. A part that an instance lacks is of
no class:

```python
menu = a(Menu)()
menu.where(
    type_(menu.courses[0]) == Starter,
    HasType(variable=menu.courses[-1], types_=(MainCourse, Dessert)),
)
```

### Values and conditions weigh the structures

Everything a query states makes the structures more probable that fit it. `a(Menu)(price=20.5)` draws
the structures that menus of that price have, and `menu.price > 25.0` those of expensive menus. A
value that no structure can have raises `NoPossibleStructureError`.

The same holds for the parts of an instance, and for the parts of parts:

```python
@dataclass
class Restaurant:
    seats: float
    menus: list[Menu]

restaurant = a(Restaurant)()
restaurant.where(restaurant.menus[0].courses[-1].calories > 300.0)

expensive_menu = a(Menu)()
expensive_menu.where(expensive_menu.price > 25.0)
restaurant = a(Restaurant)(menus=[expensive_menu, ...])
```

A condition on the class of a part of a part, such as the first course of a menu of a restaurant, is
stated on the pattern of the part: `menu.where(type_(menu.courses[0]) == Starter)`, with
`a(Restaurant)(menus=[menu, ...])`.

A condition on a field of a part holds only for structures that have the part. The circuit of the
class does not model the fields of parts, so only the most probable structures are weighed by what a
query states about parts. `RelationalCircuitRegistry.open_structure_limits` sets how many, and how
many parts a relation may have.

A continuous value has a density instead of a probability. It weighs the alternatives of an `or_`
against each other only if every alternative states it.

Objects chosen from a domain weigh the structures too: the better the objects fit a part, the more
probable the structures with that part become, and every object counts, even if no field tells it from
another one. Only structures that choose equally often among the same objects are weighed against each
other. A structure with a part that none of the objects fits is not drawn.

A query that leaves its structure open is refused if it asks for a cause.

A condition on a part that an instance lacks does not hold, negated or not, so
`type_(menu.courses[1]) != Dessert` draws no menu of one course. To allow such menus, state the
condition with `implies`, guarded by the number of courses.

An optional part, such as `menu: Menu | None = None`, that a query does not state keeps its default.
State it as `...` to leave it open.

A domain that a condition gives to a field that only some parts have, as described above, also holds
for the parts of a drawn structure.

### Reading the probabilities of structures

{py:class}`~krrood.probabilistic_models.probabilistic_circuit.relational.structures.grounding.StructureGrounding`
gives the distribution over the structures a query allows, without drawing instances:

```python
structures = StructureGrounding(relational_circuit=circuit).ground(query=a(Menu)())
for structure in structures.most_probable_structures():
    print(structure.part_classes["courses"], np.exp(structure.log_weight))
```

A query that allows only structures of probability zero raises `NoPossibleStructureError`.

---

## API Reference

- {py:func}`~krrood.entity_query_language.factories.an`
- {py:func}`~krrood.entity_query_language.factories.the`
- {py:class}`~krrood.entity_query_language.query.match.Match`
- {py:class}`~krrood.parametrization.probabilistic_backend.ProbabilisticBackend`
- {py:class}`~krrood.parametrization.parameterizer.UnderspecifiedParameters`
- {py:class}`~krrood.parametrization.model_registries.ModelRegistry`
- {py:class}`~krrood.parametrization.model_registries.DictRegistry`
- {py:data}`~krrood.random_events.variable.compatible_types`
- {py:class}`~krrood.parametrization.model_registries.RelationalCircuitRegistry`
- {py:class}`~krrood.probabilistic_models.probabilistic_circuit.relational.structures.grounding.StructureGrounding`
- {py:class}`~krrood.probabilistic_models.probabilistic_circuit.relational.structures.distributions.CircuitStructureDistribution`
- {py:class}`~krrood.probabilistic_models.probabilistic_circuit.relational.structures.open_structure_limits.OpenStructureLimits`
