# Statecharts

A cramph statechart composes behaviour out of small, reactive nodes. It provides a structured
way to start, pause, end and reset nodes depending on what other nodes observe, which makes
sequencing, error handling and reactivity part of the structure instead of the control flow of
a script.

## The Problem

Behaviour written as a flat script faces several challenges:

- **Complex Sequencing**: Coordinating many steps that have to run one after another, or at the
  same time, becomes hard to manage as the number of steps increases.
- **Error Handling**: Every step can fail, and handling each contingency in a flat script
  often leads to "spaghetti code."
- **Reactivity**: Steps often have to react to observations, such as "keep going until a
  condition holds" or "stop as soon as something happens."

## How Statecharts Solve It

A statechart is a graph of **nodes**. Every node runs its own small state machine, and
the edges of the graph are the **conditions** under which one node's state machine reacts to
the state of other nodes. All nodes are updated together once per **tick**.

### Node types

- **Node** (`StatechartNode`): observes something and may act while it runs. A monitor, for
  example a counter waiting for a number of ticks, is a plain `StatechartNode`; there is no
  monitor class (see [Who ends a node](#who-ends-a-node)). Packages built on cramph add their
  own kinds of nodes, for example giskardpy's motion tasks.
- **FailureHandlingNode**: A node that starts once the node it observes failed and runs a
  strategy that changes the plan to recover (see [Handling failures](#handling-failures)).
- **CompositeNode**: A node that contains other nodes and wires their conditions. Composite
  nodes encapsulate reusable, parameterized patterns, such as [the templates](#templates) that
  run steps in order or retry a failed step.
- **Terminal node**: A node that ends the whole statechart. **EndStatechart** ends it
  successfully once it runs and observes True, **CancelStatechart** ends it by raising its
  exception at the end of the tick it starts in.

Every node carries two pieces of state:

- a **life cycle state**, which says where the node is in its own execution, and
- an **observation**, which says whether what the node observes is currently True, False or Unknown.

## Life cycle state

A node's life cycle has six states:

| Life cycle state | Meaning                                                  |
|------------------|----------------------------------------------------------|
| NOT_STARTED      | the node has not started yet, or was reset               |
| RUNNING          | the node is active                                       |
| PAUSED           | the node was running and is suspended until it resumes   |
| SUCCEEDED        | the node ended successfully                              |
| FAILED           | the node ended because it could not continue             |
| INTERRUPTED      | the node was ended from outside, or the statechart was cancelled while it ran |

Only RUNNING is active: its observation is recomputed and its `on_tick` callback is
called. SUCCEEDED, FAILED and INTERRUPTED are **final states**,
and together they are the node's **outcome**. A node only leaves a final state when it is
reset.

## Observation state

The observation is a trinary value: **True**, **False** or **Unknown**. It states, for
example, whether a node has reached its goal or whether a monitor's condition holds.
Unknown is needed because a node often cannot give an answer, for example before it has
ever run.

Only a running node observes. The observation is recomputed every tick and may
change in both directions:

| Life cycle state                  | Observation                                              |
|-----------------------------------|----------------------------------------------------------|
| NOT_STARTED                       | Unknown                                                  |
| RUNNING                           | recomputed every tick                           |
| PAUSED                            | frozen at its last value, because the node resumes later |
| SUCCEEDED, FAILED, INTERRUPTED    | Unknown, because the node never observes again           |

The table describes a node that was already in that state when the tick started. A
node that changes state during a tick follows the state it started the control
cycle in until the next one:

- A node that pauses during a tick is still recomputed for the rest of it.
- A node that ends or is reset during a tick keeps the observation it stopped on.

A node's observation expression may read `observation_variable`, `last_observation`,
`life_cycle_variable` and every [predicate](#reading-other-nodes-in-conditions) of other
nodes, and combines them with `trinary_logic_and`, `trinary_logic_or` and `trinary_logic_not`.
An observation that chooses between cases uses `trinary_if_cases`, which selects a case only
while its guard is True.

## Life cycle transitions

```{mermaid}
flowchart LR
    entry(( )) --> NS([NOT_STARTED])
    NS -- start --> R
    NS -- "start while pause is True" --> P
    subgraph active ["active"]
        direction TB
        R([RUNNING]) -- "pause is True" --> P([PAUSED])
        P -- "pause is False" --> R
    end
    subgraph ended ["final, left only by reset"]
        direction TB
        S([SUCCEEDED])
        F([FAILED])
        I([INTERRUPTED])
    end
    active -- success --> S
    active -- fail --> F
    active -- interrupt --> I
    ended -- reset --> NS
    active -- reset --> NS

    classDef notStarted fill:#9CA3AF,stroke:#6B7280,color:#111111
    classDef running fill:#3B82F6,stroke:#1D4ED8,color:#FFFFFF
    classDef paused fill:#EAB308,stroke:#A16207,color:#111111
    classDef succeeded fill:#28A745,stroke:#15803D,color:#FFFFFF
    classDef failed fill:#EF4444,stroke:#B91C1C,color:#FFFFFF
    classDef interrupted fill:#F97316,stroke:#C2410C,color:#111111
    class NS notStarted
    class R running
    class P paused
    class S succeeded
    class F failed
    class I interrupted
```

Each transition is driven by one condition of the node. Conditions are binary: a transition
happens when its condition is **True**, and a paused node resumes as soon as its pause
condition is False again.

| Transition | Condition attribute   | Default | From                          | To          |
|------------|-----------------------|---------|-------------------------------|-------------|
| start      | `start_condition`     | True    | NOT_STARTED                   | RUNNING, or PAUSED while the pause condition is True |
| pause      | `pause_condition`     | False   | RUNNING (True), PAUSED (False) | PAUSED, RUNNING |
| success    | `success_condition`   | False   | RUNNING, PAUSED               | SUCCEEDED   |
| fail       | `fail_condition`      | False   | RUNNING, PAUSED               | FAILED      |
| interrupt  | `interrupt_condition` | False   | RUNNING, PAUSED               | INTERRUPTED |
| reset      | `reset_condition`     | False   | any state                     | NOT_STARTED |

With the defaults a node starts right away and runs until the statechart ends. A node whose
pause condition is already True when it starts goes straight to PAUSED, so it never runs
before its pause condition lets it.

The table lists the conditions written on a node. For succeeding and failing, a node class can
bring a condition of its own on top, its *inherent* condition, for example to succeed once the
node observes True (see [Who ends a node](#who-ends-a-node)). A node succeeds or fails once
either the written or the inherent condition holds; "success condition" and "fail condition"
below mean that combination.

**The condition that ends a node decides its outcome.** What the node observes at that moment
has a say in it only where one of these conditions reads the observation:

- **SUCCEEDED**: the node's success condition held.
- **FAILED**: the node's fail condition held: it cannot continue.
- **INTERRUPTED**: the node's interrupt condition held, one of its ancestors ended, however
  that ancestor ended, or a `CancelStatechart` ended the statechart while the node ran. None
  of these is a judgement of the node itself.

### When several conditions hold at once

A node takes at most one transition triggered by its own conditions per tick.
Transitions its parent forces on it always happen: a node is reset while its parent has not
started, interrupted once its parent has ended and paused while its parent is paused, and it
only starts or unpauses while its parent is running. If several transitions are possible at the
same time, the first matching one in this order wins:

1. the node's own reset condition, or its parent has not started
2. the node's own success condition
3. the node's own fail condition
4. the node's own interrupt condition, or its parent has ended
5. the node's own pause condition, or its parent is paused
6. the node's own start condition, while its parent is running; the node starts paused
   if its own pause condition holds as well

The ladder a RUNNING node goes through in every pass of a tick (see
[One tick](#one-tick)):

```{mermaid}
flowchart TD
    A{"own reset is True, or<br/>the parent has not started?"}
    A -- yes --> NS([NOT_STARTED])
    A -- no --> B{"own success<br/>is True?"}
    B -- yes --> S([SUCCEEDED])
    B -- no --> C{"own fail<br/>is True?"}
    C -- yes --> F([FAILED])
    C -- no --> D{"own interrupt is True, or<br/>the parent has ended?"}
    D -- yes --> I([INTERRUPTED])
    D -- no --> E{"own pause is True, or<br/>the parent is paused?"}
    E -- yes --> P([PAUSED])
    E -- no --> R([RUNNING])

    classDef notStarted fill:#9CA3AF,stroke:#6B7280,color:#111111
    classDef running fill:#3B82F6,stroke:#1D4ED8,color:#FFFFFF
    classDef paused fill:#EAB308,stroke:#A16207,color:#111111
    classDef succeeded fill:#28A745,stroke:#15803D,color:#FFFFFF
    classDef failed fill:#EF4444,stroke:#B91C1C,color:#FFFFFF
    classDef interrupted fill:#F97316,stroke:#C2410C,color:#111111
    class NS notStarted
    class R running
    class P paused
    class S succeeded
    class F failed
    class I interrupted
```

## Reading other nodes in conditions

Conditions are symbolic expressions over the state of other nodes, combined with
`logic_and`, `logic_or` and `logic_not`. Since an observation may be Unknown, a condition
cannot read `observation_variable` or `last_observation` directly
(`UnsupportedConditionVariableError`). Instead, it reads **predicates**, which map a node's
observation or life cycle state to True or False.

- **Observation predicates** ask what a node observes:

  | Predicate            | True while                                                  |
  |----------------------|-------------------------------------------------------------|
  | `observes_true`      | the node observes True                                      |
  | `observes_false`     | the node observes False                                     |
  | `last_observed_true` | the observation the node took most recently is True         |

  A node observing Unknown makes all three False, including a node that has not observed
  anything yet. `observes_true` and `observes_false` turn False on the tick after
  the node ended. `last_observed_true` keeps the value the node observed when it ended,
  however it ended, until the tick after a reset. Read it to ask what a node saw, for example whether a monitor that
  ended itself had fired. It says nothing about how the node ended: a node interrupted while
  observing True still answers True, so read a life cycle predicate to learn its outcome.

  `logic_not(monitor.observes_true)` is True while the monitor observes False *or* Unknown,
  whereas `monitor.observes_false` is True only while it observes False.
- **Life cycle predicates** such as `node.is_succeeded` answer questions about the life cycle
  state of the node:

  | Predicate            | NOT_STARTED | RUNNING | PAUSED | SUCCEEDED | FAILED | INTERRUPTED |
  |----------------------|:-----------:|:-------:|:------:|:---------:|:------:|:-----------:|
  | `is_not_started`     | True        | False   | False  | False     | False  | False       |
  | `is_running`         | False       | True    | False  | False     | False  | False       |
  | `is_paused`          | False       | False   | True   | False     | False  | False       |
  | `is_terminated`      | False       | False   | False  | True      | True   | True        |
  | `is_succeeded`       | False       | False   | False  | True      | False  | False       |
  | `is_failed`          | False       | False   | False  | False     | True   | False       |
  | `is_interrupted`     | False       | False   | False  | False     | False  | True        |

  `logic_not(node.is_succeeded)` is also True before the node has ended. To wait for a node
  to end any way but by succeeding, read `node.is_failed_or_interrupted`, a shorthand for
  `logic_or(node.is_failed, node.is_interrupted)`.

An observation may change in both directions, while an outcome stays fixed until a reset. A
condition that has to keep its answer after the node it reads has ended must therefore read
`last_observed_true`, or the outcome through a life cycle predicate, rather than
`observes_true`:

```{mermaid}
flowchart LR
    c1["RUNNING<br/>observes False<br/><b>last_observed_true: False</b>"]
    c2["RUNNING<br/>observes True<br/><b>last_observed_true: True</b>"]
    c3["RUNNING<br/>observes False<br/><b>last_observed_true: False</b>"]
    c4["RUNNING<br/>observes True<br/><b>last_observed_true: True</b>"]
    c5["SUCCEEDED<br/>observes Unknown<br/><b>last_observed_true: True</b>"]
    c6["SUCCEEDED<br/>observes Unknown<br/><b>last_observed_true: True</b>"]
    c1 --> c2 --> c3 --> c4 -- "success condition is True" --> c5 --> c6

    classDef running fill:#3B82F6,stroke:#1D4ED8,color:#FFFFFF
    classDef succeeded fill:#28A745,stroke:#15803D,color:#FFFFFF
    class c1,c2,c3,c4 running
    class c5,c6 succeeded
```

Conditions are checked when they are set and when the statechart is compiled:

- A condition must be a symbolic expression (`InputNotExpressionError`).
- A condition may read its own node, a sibling (a node with the same parent) or a direct
  child; anything further away raises `ConditionScopeError` when the statechart is compiled.
- A start condition may not read its own node (`SelfInStartConditionError`).
- No condition may read an EndStatechart or CancelStatechart node, because nothing happens
  after one of them (`TerminalNodeInConditionError`).
- Only predicates of nodes may appear in a condition, combined with `logic_and`, `logic_or`
  and `logic_not`; anything else, such as the trinary operators or the constant Unknown,
  raises `CannotConvertToStringError`.

## One tick

A tick settles the whole statechart. It calls `on_tick`
once for every node that was running when the tick started, then repeats one
**pass** over all nodes until no life cycle state, observation or last observation changes
any more:

```{mermaid}
sequenceDiagram
    participant C as Executor
    participant T as on_tick
    participant P as Pass
    participant L as Life cycle callbacks
    C->>T: once per node running at the start of the tick
    T->>P: repeat until nothing changes
    Note over P: every node observes, reading the states of the previous pass,<br/>then takes over its last observation,<br/>then takes its next transition, reading the observations of this pass<br/>and the life cycle state its parent reaches in this pass.
    P->>L: once, in the order the changes happened
    Note over L: on_start, on_pause, on_unpause, on_end and on_reset.
    L->>C: done
    Note over C: the tick is recorded in the history,<br/>then a CancelStatechart that started raises its exception,<br/>and an EndStatechart observing True ends the statechart.
```

Every pass reads the states the previous pass left, so how deeply nodes are nested does not
change when they react to each other: a node waiting for another node's outcome, for example
with `start_condition = previous.is_succeeded`, starts on the tick in which that
outcome is reached, even if `previous` is a template several levels deep.

A few rules keep a tick predictable:

- A node started during a tick first observes on the next one. A node that was
  paused when the tick started keeps its observation.
- A node takes at most one transition triggered by its own conditions per tick, so it
  never ends, resets and starts again within one. Two nodes that each pause while the other
  runs therefore take turns once per tick instead of looping.
- Life cycle callbacks run once after the passes, so what they change, for example a value
  an observation reads, is seen by observations from the next tick on. A node its parents
  force through several states within one tick gets each matching callback once, in
  order, for example `on_pause`, `on_end` and `on_reset`. A node that starts paused gets
  `on_start` and then `on_pause`.
- A reset requested from a callback with `Statechart.request_reset` lands at the start of the
  next tick that settles, before anything else happens in it. The node stays NOT_STARTED for
  that tick and starts on the next one at the earliest, so the history keeps how it ended.
- A `CancelStatechart` that starts during a tick raises its exception only after all
  life cycle callbacks of that tick ran and the tick was recorded, even
  if it was interrupted again within the same tick.
- Observations that read each other can contradict each other, for example two nodes each
  observing True while the other does not. Such a tick never settles: a pass
  brings the statechart back to a state it already had in this tick, and the tick
  raises `TickDoesNotSettleError` naming the nodes still changing.
- A tick may take a bounded number of passes, so it always fits into the control
  loop: `Statechart.pass_limit`, plus
  `Statechart.passes_per_nesting_level` for every nesting level of the
  statechart, because an outcome moves up one level per pass. A tick that needs more passes
  raises `TickDoesNotSettleError` as well.

## Who ends a node

> A node decides when it cannot continue. Its owner decides when it is done.

Failing has no side effect, so a node may declare it itself through its fail condition.
Succeeding can have one: a node that is ended stops acting, and what it had just achieved can
then be undone, for example by another node that is still running. That is why such a node
never ends itself on reaching its goal; whoever runs it, its **owner**, writes its success and
interrupt conditions.

Every node class therefore says how it succeeds, by inheriting one of two classes. They
implement the abstract `inherent_success_condition`; constructing a node of a class that
leaves it abstract raises a `TypeError`.

- **`EndedByOwner`**: the node's observation says whether it has reached its goal, but
  only its owner ends it. Monitors (`CountSeconds`, `CountTicks`, `Print`, …), `Parallel`
  and the monitored composite nodes are examples.
- **`SucceedsOnObservingTrue`**: ending the node undoes nothing it did, so it ends itself: it
  succeeds once it observes True. Examples are the ordering templates, `FunctionCall`, `MoveBranch`, `CompositeNodeChoosingItsChild`, `FailureHandlingNode` and `HandledOnFailure`.

Independently, a node class can inherit **`FailsOnObservingFalse`**: observing False
means it can no longer reach its goal, so it fails once it observes False. The ordering
templates, `HandledOnFailure` and `FunctionCall` do.

What a class brings is its *inherent* success and fail condition
(`inherent_success_condition`, `inherent_fail_condition`). The conditions written on a node
(`success_condition`, `fail_condition`) stay as they were written; a node succeeds or fails
once either the written or the inherent condition holds.

A node class with another reason to fail on its own overrides `inherent_fail_condition`
instead of writing its fail condition: `Parallel` fails once too few of its nodes are left to
reach `minimum_success`, and every monitored composite statechart node fails once its
monitored node ended without succeeding.

A node its owner ends becomes a step by being handed to an ordering template, which is then
its owner and ends it once it observes True.

```{mermaid}
flowchart LR
    subgraph owner ["EndedByOwner"]
        direction TB
        monitor(["monitors,<br/>counters"])
        parallel(["Parallel"])
        monitored(["PausedWhileTrue, PausedUntilTrue,<br/>StoppedWhenTrue, CancelledWhenTrue"])
    end
    subgraph itself ["SucceedsOnObservingTrue"]
        direction TB
        ordering(["Sequence, TryInOrder,<br/>TryAll, RepeatUntil"])
        steps(["FunctionCall, MoveBranch,<br/>CompositeNodeChoosingItsChild,<br/>HandledOnFailure"])
    end
    owner -- "ended at its goal by" --> ordering
    itself -- "usable as a step of" --> ordering
```

The ordering templates (`Sequence`, `TryInOrder`, `TryAll`, `RepeatUntil`) decide when their
children start and end, so they check every child they are given:

- A child whose owner decides its success gets its success condition from the template: it
  succeeds once it observes True, unless it fails on the same tick. Such a child fails only if
  it fails on its own, as `Parallel` and the monitored composite statechart nodes can.
- `TryInOrder` (for every alternative but the last) and `RepeatUntil` only move on once a
  child failed. They reject a child that cannot fail with a `ChildCannotFailError` at compile
  time. A child cannot fail if it has neither a written nor an inherent fail condition.
- A child whose start, pause, success, interrupt or reset condition was already set is
  rejected with a `ChildTransitionAlreadyWiredError`, because those are the template's to
  decide. The fail condition is exempt, since a node declares its own failure.

## Templates

The templates in `cramph.composites` are composite nodes that wire
their children for common patterns. In the diagrams below, an arrow from node A to node B
labelled `transition: expression` means that B's condition for that transition reads A.

`Sequence`, `Parallel`, `TryInOrder` and `TryAll` are constructs of the plan language: each
runs the list of `nodes` it is handed. Until the statechart is compiled, that list can still
be changed with `add_node`, `insert_before`, `insert_after` and `replace`, which rewire the
children's conditions accordingly; `replace` removes the replaced node and everything below
it from the statechart. Wherever such a construct is handed a node, it also takes an
underspecified `a(...)` statement, which it runs through a
[`StatementNode`](#choosing-a-child-while-running).

### Sequence

Runs its `nodes` one after another. Each step starts once the previous one has succeeded.

- It observes **True** once the last step succeeded.
- It observes **False** as soon as any step ended without succeeding.

A `CancelStatechart` may be a step as well, which ends the statechart once the steps before
it succeeded.

```{mermaid}
flowchart LR
    subgraph sequence ["Sequence"]
        direction LR
        s1(["step 1"]) -- "start: is_succeeded" --> s2(["step 2"])
        s2 -- "start: is_succeeded" --> s3(["step 3"])
    end
    s3 -. "succeeded" .-> S([Sequence SUCCEEDED])
    sequence -. "any step ended without succeeding" .-> F([Sequence FAILED])

    classDef succeeded fill:#28A745,stroke:#15803D,color:#FFFFFF
    classDef failed fill:#EF4444,stroke:#B91C1C,color:#FFFFFF
    class S succeeded
    class F failed
```

### Parallel

Runs all of its `nodes` at the same time and observes **True** while at least
`minimum_success` of them (all of them by default) have `last_observed_true` True on the same
tick. A node that ended without succeeding stops counting, because the reading it
kept says where it was cut off rather than where it is, and `Parallel` fails once too few
nodes are left to reach `minimum_success` at all.

`Parallel` never ends any of its nodes: ending a node that reached its goal would let a node
that is still running undo what it achieved. For the same reason it is a
node whose owner decides its success and never succeeds on its own; it only fails on its own,
once too few nodes are left. Hand it to an ordering template to get a step that finishes
once all nodes are at their goals together.

```{mermaid}
flowchart LR
    subgraph parallel ["Parallel"]
        direction TB
        n1(["node 1"])
        n2(["node 2"])
        n3(["node 3"])
    end
    count{"number of nodes with<br/>last_observed_true ≥<br/>minimum_success?"}
    n1 --> count
    n2 --> count
    n3 --> count
    count -- yes --> T["Parallel observes True"]
    count -- no --> Fa["Parallel observes False"]
```

### TryInOrder

Tries its `nodes` one after another and stops at the first one that succeeds. Each
alternative starts once the previous one ended without succeeding.

- It observes **True** as soon as an alternative succeeded.
- It observes **False** once every alternative ended without succeeding.

Each alternative decides for itself when to give up, through its fail condition. An
alternative that cannot fail would keep the later alternatives from ever
starting, so it is rejected anywhere but last.

```{mermaid}
flowchart LR
    subgraph try_in_order ["TryInOrder"]
        direction LR
        a1(["alternative 1"]) -- "start: is_failed_or_interrupted" --> a2(["alternative 2"])
        a2 -- "start: is_failed_or_interrupted" --> a3(["alternative 3"])
    end
    try_in_order -. "any alternative succeeded" .-> S([TryInOrder SUCCEEDED])
    try_in_order -. "every alternative ended<br/>without succeeding" .-> F([TryInOrder FAILED])

    classDef succeeded fill:#28A745,stroke:#15803D,color:#FFFFFF
    classDef failed fill:#EF4444,stroke:#B91C1C,color:#FFFFFF
    class S succeeded
    class F failed
```

### TryAll

Runs all of its `nodes` at the same time and takes the first one that works.

- It observes **True** as soon as any alternative succeeded. `TryAll` then succeeds and
  interrupts the alternatives that are still running.
- It observes **False** once every alternative ended without succeeding.

### RepeatUntil

`RepeatUntil` runs a `task` and resets it whenever it fails, until either the task succeeds or
`stop_retry_monitor` calls the retrying off.

- What counts as a failed try is stated on the task, through its fail condition. A task that cannot fail would never be retried, so it is rejected.
- A failed try is reset on the next tick, as long as the stop monitor has not
  observed True. Resetting a goal resets everything below it, so a composite task starts over as a
  whole.
- Once the stop monitor's `last_observed_true` is True, the task is interrupted and not
  started again. A stop monitor that has not observed anything yet does not hold the task
  back.
- It observes **True** once the task succeeded, and **False** once the stop monitor
  observed True.
- If an `exception` is given, a `CancelStatechart` raises it as soon as the stop monitor's
  `last_observed_true` is True.

```{mermaid}
flowchart LR
    subgraph repeat ["RepeatUntil"]
        direction LR
        stop(["stop_retry_monitor"])
        task(["task"])
        cancel(["CancelStatechart<br/>(only with an exception)"])
    end
    stop -- "start: not last_observed_true<br/>interrupt: last_observed_true" --> task
    task -- "reset: is_failed and not<br/>last_observed_true of the stop monitor" --> task
    stop -- "start: last_observed_true" --> cancel
```

### Monitored composite statechart nodes

These run a `monitored_node` next to a `monitor`, and let the monitor control the
monitored node's life cycle. Their owner decides their success, and their observation is the
monitored node's `last_observation`. Once the monitored node ended without succeeding, it can no
longer arrive, so the template fails.

| Template            | Effect on the monitored node                                            |
|---------------------|-------------------------------------------------------------------------|
| `PausedWhileTrue`   | paused while the monitor observes True                                  |
| `PausedUntilTrue`   | paused while the monitor does not observe True, Unknown included        |
| `StoppedWhenTrue`   | interrupted once the monitor's `last_observed_true` is True             |
| `CancelledWhenTrue` | like `StoppedWhenTrue`, and a `CancelStatechart` ends the whole statechart      |

```{mermaid}
flowchart LR
    monitor(["monitor"])
    node(["monitored node"])
    monitor -- "PausedWhileTrue → pause: observes_true<br/>PausedUntilTrue → pause: not observes_true<br/>StoppedWhenTrue → interrupt: last_observed_true" --> node
```

`StoppedWhenTrue` observes True while the monitored node observes True or once it succeeded,
False once the monitor stopped it, and Unknown otherwise. Stopping the monitored node
interrupts it, so the template fails like any monitored composite statechart node whose
monitored node ended without succeeding.

`CancelledWhenTrue` takes an `exception`, which its `CancelStatechart` raises once the
monitor's `last_observed_true` is True.

## Ending the statechart

The statechart ends once an `EndStatechart` node is running and observes True, which it does
as soon as it runs. A `CancelStatechart` node ends the statechart by raising its exception at
the end of the tick it starts in. Before it raises, every other node still running or paused
is INTERRUPTED and its `on_end` callback runs, and this is recorded as the last item of the
state history, whose `cancelled_by` names the `CancelStatechart` node and whose
`cancellation_error` keeps the exception it raised, so a stored statechart still says why it
was cancelled.

An `EndStatechart` must be added at the top level of the statechart; adding it to a composite
node raises `EndInCompositeNodeError`. A `CancelStatechart` may be placed anywhere.

Both are usually created with factory methods that set their start condition:

| Factory                           | Starts once                                                          |
|-----------------------------------|----------------------------------------------------------------------|
| `when_true(node)`                 | `node` observes True, or `node.is_succeeded` is True                 |
| `when_failed(node)`               | `node.is_failed` is True                                             |
| `when_all_true(nodes)`            | every node observes True or has succeeded                            |
| `when_any_true(nodes)`            | any node observes True or has succeeded                              |
| `EndStatechart.when_false(node)`  | `node` currently observes False; this does not look at its outcome   |

The `CancelStatechart` factories also take the `exception` to raise. `when_true` and
`when_failed` default to one naming `node`; `when_all_true` and `when_any_true` require it.

`Statechart.is_ended()` tells whether an `EndStatechart` observes True.
`StatechartExecutor.tick_until_end()` ticks until it does; to drive a statechart by hand,
compile it with `executor.compile(statechart=statechart)` and call `executor.tick()` until
`statechart.is_ended()` is True.

Once `execute()` or `tick_until_end()` returns or raises, because the statechart ended, was
cancelled or ran out of ticks, the executor calls every node's `cleanup`. Calling `tick()`
by hand cleans up nothing.

## Writing a node

A node class inherits `EndedByOwner` or `SucceedsOnObservingTrue` (see
[Who ends a node](#who-ends-a-node)) and states what it observes in one of two ways:

- `build_artifacts()` returns `NodeArtifacts` whose `observation` is a symbolic
  expression. It is compiled into the tick, so it costs no Python call per tick.
- `on_tick()` is called every tick the node was running at the start of, and may
  return an `ObservationStateValue`, which takes precedence over the expression. Returning
  None keeps the expression's value, or, for a node without one, the observation of its
  last tick.

Further hooks a node class may override:

- `set_up()` is called once per context, before the node is first built. Register the
  variables the node reads here.
- `build()` is called when the statechart compiles the node, and again whenever the
  kinematic structure of the world changed. An override must return `super().build()`.
- `on_start`, `on_pause`, `on_unpause`, `on_end` and `on_reset` are called after the passes of
  the tick in which the transition happened.
- `cleanup()` is called once the executor finished running the statechart (see
  [Ending the statechart](#ending-the-statechart)).

When a composite node joins a statechart, it first puts the children it was handed below
itself in `adopt_handed_children()`, which the plan language constructs override, and then
creates children of its own in `expand()`. It may reject them in `check_children()`, which
runs when the statechart is compiled and the children's conditions are complete. The plan language constructs, for
example, raise `CompositeNodeWithoutChildrenError` there if they were handed no node.

Data or services that are not part of every statechart reach a node through its
`StatechartContext` as a `ContextExtension`. A node class names the extensions it reads in
`required_context_extensions`, and a composite node class those it reads only while expanding
in `context_extensions_required_to_expand`; a statechart whose context lacks one raises
`NodesMissingContextExtensionsError`. Every hook reads the context of the node's statechart
through the node's `context` property, and `self.context.require_extension(extension_type=type)` returns an
extension.

cramph ships these nodes besides the templates:

| Node                         | Observes                                                         |
|------------------------------|------------------------------------------------------------------|
| `CountTicks`                 | True once it ran `ticks` ticks                                   |
| `CountSeconds`               | True once `seconds` of wall clock time passed since it started   |
| `CountSimulationTimeSeconds` | True once it ran ticks worth `seconds` of the context's `tick_duration` |
| `CheckTickCount`             | True once the statechart's tick count exceeds `threshold`        |
| `CountNodeResets`            | True once `node` was reset `target` times                        |
| `Pulse`                      | True for its first `length` ticks, then False                    |
| `Print`                      | True every tick, printing `message`                              |
| `FunctionCall`               | True once `function` returned in a thread of its own, False if it raised one of `failure_types`, and ends on its own |
| `MoveBranch`                 | True once it moved `body` under `new_parent`, after which every node is built again |

## Changing a statechart while it runs

A compiled statechart can take new nodes. Adding a node compiles the statechart again; the
nodes it already held keep their state and history. Changes made inside a
`with statechart.modify():` block compile only once, when the outermost block ends. A block
that raises after it changed the statechart shows that the statechart was built wrongly:
nothing it changed is undone, and every later use of the statechart raises
`StatechartBrokenByFailedModificationError`, even if the error of the block was caught. A
block that raises before it changed anything, such as one adding a node that is rejected
before it joins, leaves the statechart usable. A node the latest compile covered
cannot be removed, and a composite node it covered takes no new children, unless its class
accepts children after compiling, as a [node choosing its child](#choosing-a-child-while-running)
does, or the change happens in a `with statechart.modify(rewrites_compiled_nodes=True):` block,
as the strategies of a [failure handling node](#handling-failures) do.

When the kinematic structure of the world changes, every node is built again before the next
tick settles, so expressions reading the structure follow it.

Before compiling again or letting a node choose its child, both of which block the tick, the
statechart asks its recompile callbacks whether what they drive is at rest. Until all are,
the statechart keeps ticking and asks again on the next tick.

### Following a statechart in another process

Every `modify()` block that changes the structure closes into a change block. A block the
statechart made itself and a block it applied from another copy (`was_received`) are told
apart, so that only the copy that made a block passes it on. Every statechart has a
`statechart_id`, which its document and its structure copies keep.

A synchronizer (`cramph.statechart_stream`) keeps one copy of a statechart in step with the
others, in one of two roles. A `TickedStatechartSynchronizer` is an extension of the executor
that ticks the copy: it takes the statechart its executor is about to compile and, after the
statechart compiled, after every tick and when a run stops, publishes one `StatechartUpdate`
per block its copy made, and the states of the nodes its framework ticks if they changed. It
holds the updates of the other copies and applies them before the next tick, so a tick never
sees the structure change under it, and writes only the states of nodes another framework
ticks. A `StatechartSynchronizer` keeps a copy no executor ticks, handed to it with
`start_synchronizing`, such as a client following what Giskard runs: it applies the updates
as they arrive and publishes nothing, since only a copy that ticks changes the statechart.
Both apply each update of the other copies once and in order, and ignore their own.

A process joining a statechart that already runs, such as an inspector, starts from a
`StatechartSnapshot`: its document, the states of its nodes and the position of every copy's
stream they contain. The ticked copy takes it when asked (`request_snapshot`) right after it
published, between two ticks, the only moment its document holds exactly what it published.
A `StatechartObserver` keeps the joined copy in step: it reads a stand-in for every node a
framework ticks (`ReadingFramework` naming no reader), and waits for no position of a model
it keeps no copy of, such as the world.

An update names the positions of the other streams its process contains, such as the changes
of its world, and what its copy applied of the other copies. The receiving process has to
hold those first, since a block may refer to a body that world added. What carries the
updates between processes is left to a subclass of either synchronizer: one that receives
for a `StatechartSynchronizer`, one that also publishes for a `TickedStatechartSynchronizer`.

Every copy publishes its blocks whole. The receiver reads them as the framework of its
context (`ReadingFramework`): it builds the nodes that framework ticks, and a stand-in for every
node another framework ticks, without importing that node's class. A context naming no
framework builds every node.

A statechart is handed to another process in its document, which holds the blocks but no node
states. The handing copy marks the hand-over (`mark_handed_over`), which names the position
of its stream the document covers and publishes the states of its nodes anew with its next
update; the copy read from the document records that position as applied. How the document
reaches the other processes, and when they start ticking, is the run protocol below.

#### Ticking a statechart in several processes

A copy ticks only the nodes its framework ticks, see `StatechartNode.is_ticked_by`. The other
nodes keep, through every pass of its tick, the life cycle state, observation and last
observation last applied from their framework's updates: they are inputs of the tick, never
its outputs. A condition on such a node therefore reads its state one update late. Terminal
nodes are ticked by every framework, from the states each copy holds, so every copy ends the
statechart once its states say so, unless their class leaves them to one framework, as
giskardpy's do, whose observations read Giskard's controller. A copy whose context names no
framework ticks every node.

A node may set float variables that nodes of other frameworks read, such as a goal it measures
when it starts; it names them as its `written_variables`. The copy ticking it publishes their
values with its node states, and every other copy registers them when it compiles the node
(`StatechartNode.set_up_ticked_elsewhere`) and takes the values over before its next tick, so
a reader sees them one update late, like the states.

Every snapshot of the history records the time its states were taken at
(`StateHistoryItem.time`), on the `clock` of the context of the peer that took them, the wall
clock unless a test gives another, and every report of node states carries it. A copy records
the states it applies from another peer at the time that peer took them, so the history of a
copy holds the states of every peer on one time axis, while their tick counts differ; a Gantt
chart shows it with `uses_clock_time`.

#### Who may change what

Several frameworks can hold copies of one statechart. Every node names the framework that
ticks it (`ticking_framework`): a node class of a framework names it, such as giskardpy's
motion nodes, and a node whose class names none takes the framework of its parent when it
joins. A node on the top layer takes the framework of the executor that ticks the statechart
(`Executor.ticking_framework`, the `framework` of its context), which `Executor.compile` names on the statechart. Terminal nodes are
the exception: every framework ticks them. A node whose class does not
`inherits_ticking_framework`, such as a `MoveBranch`, which any framework can carry out, takes
no framework from its parent: whoever adds it names the one that ticks it, and a framework
compiling it without one fails rather than tick it twice. Once the statechart is shared, only
the framework that ticks a composite node changes its children (`may_change_children`); every
other framework holds the node as a stand-in and changes its children only by applying that
framework's blocks. The framework of a copy is the `framework` of its context; a context
naming none may change every node.

A node choosing its child therefore chooses only in the copy of the framework that ticks it,
and gives up only there, in that copy's tick. In any other copy it is a stand-in that takes
the chosen children from that framework's blocks, and the framework that ticks a chosen child
runs it once it applied them.

`cramph.ros`, which needs a ROS 2 installation and which nothing else in cramph imports,
carries the updates over ROS. Every process holds one `StatechartTopic`, a
`SharedTopicConnection` of `krrood_synchronization` to the topic all statechart updates
travel on, which hands each update to the synchronizer of the process that keeps that
statechart in step: a `StatechartSynchronizerOnTopic`, or a `TickedStatechartSynchronizerOnTopic`
for the copy an executor ticks. A synchronizer follows the statechart it was last given, so one
connection serves every goal of a long-running process. Every ticking peer serves the snapshot
of the statechart it runs (`StatechartFetchServer`, on a service named after the peer), and a
`StatechartObserverOnTopic` joins one (`join`): its connection keeps the updates of that
statechart from before it asks for the snapshot, so none published while the snapshot
travels is lost. The statechart inspector lists the statecharts other peers announce, see
below, and follows the one selected this way. An update that cannot be applied is logged, and its publisher no
longer counts as caught up with. A ticked copy publishes the states of its nodes again
after `node_states_repeat_period` even when they did not change, so that a copy that lost
an update on the way catches up with them.

A peer that ticks nodes of a statechart announces that it runs it while it does, through a
`StatechartPresence` of `cramph.ros` on the topic `StatechartTopicName.PRESENCE`, which
sends and receives on a thread of its own so that a busy process keeps announcing itself.
`current_announcements` names what the other peers run now, and `departed_peers` names the
other peers that announced the statechart while this peer ran it,
or shortly before, but not within `timeout`; a peer that never announced it is never named,
and one that left an earlier run of it is forgotten when this peer starts announcing it. A
peer still running the statechart stops it when another departs, since the nodes that peer
ticks never change again: Giskard aborts the goal of a client that left, and every peer of
a run raises a `PeerLeftStatechartError` once another left.

A `CancelStatechart` ticked by every framework ends every copy, each in its own tick; one
that only Giskard ticks ends Giskard's copy, whose end the initiator then waits for.

#### Running one statechart in several processes

One process, the initiator, runs a statechart together with one peer of every other
framework that ticks nodes of it, such as Giskard for the motion nodes and RoboKudo for
perception (`cramph.statechart_run`). The messages of a run travel on one channel, on ROS
the topic `StatechartTopicName.RUNS` relative to the namespace of the node
(`StatechartRunTopic`), so only the peers of one robot run a statechart together:

1. The `StatechartRunInitiator` offers the document of the statechart its executor compiled
   (`StatechartRunOffer`), naming the frameworks it needs, the position its document covers
   (`mark_handed_over`) and the positions of the other streams its process holds, such as
   its world. It offers it again every `offer_repeat_period` until every framework answered.
2. Every `StatechartRunParticipant` of a needed framework waits for those positions, reads
   the document as its framework and compiles it (`prepare`), then accepts
   (`StatechartRunAcceptance`); one that is busy or fails to prepare refuses
   (`StatechartRunRefusal`), with the error.
3. Once one peer of every framework accepted, the initiator starts the run
   (`StatechartRunStart`), naming the peers that take part; a peer it does not name runs
   nothing. A refusal, a framework nobody answers for within `answer_timeout`
   (`MissingPeersError`) and a second peer of one framework (`SeveralPeersOfOneFrameworkError`)
   cancel the run (`StatechartRunCancellation`) and raise.
4. Every copy ticks its own nodes until it ended. Every peer of a run announces it, see
   above, and checks before each tick whether the run was cancelled or a peer left
   (`RunInterruption`).
5. Every participant reports its end (`StatechartRunEnd`), with the last change it published
   of each stream and the error its run failed with. The initiator waits for every end and
   for its copy to catch up with those changes, then ticks once more. If a peer failed, it
   cancels the run right away and raises the error of that peer, rebuilt against its world. A
   failure of the initiator cancels the run too. A cancelled run also waits for the ends of the
   peers and their last changes, at most `end_timeout`, before the error is raised.

A process that fails to handle a message, such as one from a peer of another version, receives
no further ones and could miss a cancellation. It therefore fails its run and takes no more
offers, both with a `StatechartRunChannelFailedError`, which ends Giskard.

A `TickingParticipant` takes part by ticking its copy with an executor, as a framework without
a control loop of its own does; Giskard's motion server takes part with its control loop, beside
the goals of its action, see `giskardpy/doc/motion_statecharts.md`.

## Handling failures

A `FailureHandlingNode` is attached to the node it observes: it starts once that node failed and
hands the failed node to the `handle_failure` of its `failure_handling_strategy` in `on_start`.
A strategy is a `FailureHandlingStrategy` dataclass, and it recovers by changing the plan. A
strategy that leaves the node failed has given up. The handler succeeds on the next tick, which says the strategy ran and
not that it recovered, and is ready again once the observed node was reset.

The handler has to be a sibling of the node it observes, and every control structure reacts to a
failed child on the tick it fails, so a handler next to a step would never start. Inside a plan,
`HandledOnFailure` therefore holds the step and its handler, and is the step of the control
structure in its place:

- It observes **True** once the handled node succeeded.
- It observes **False** once the handled node is failed and its handler ended, so a strategy that
  gave up fails it and the control structure holding it.
- It rejects a handled node that cannot fail, with a `ChildCannotFailError`.

```{mermaid}
flowchart LR
    subgraph handled ["HandledOnFailure"]
        direction LR
        node(["handled node"])
        handler(["FailureHandlingNode"])
    end
    node -- "start: is_failed<br/>reset: is_not_started" --> handler
    handler -. "on_start: handle_failure(handled node)" .-> plan(["the plan"])
```

`RetryFailedNode` is the strategy running the failed node again, up to `maximum_attempts` times.
It resets the node with `Statechart.request_reset`, which any strategy may call, also on a node
holding the failed one. A strategy may also insert nodes into the compiled plan; coraplex's
`RecoveryByInsertion` does that with a plan transformation and then runs the failed step again.

A strategy is sent through JSON with the node holding it, and runs where the plan is ticked. A
copy following the plan in another process receives the nodes it inserted, see
[Following a statechart in another process](#following-a-statechart-in-another-process).

## Choosing a child while running

A `CompositeNodeChoosingItsChild` runs a child that is chosen only once it runs, against the
world as the nodes before it left it. It asks the `ChildChooser` its context holds, through
the `ChildChooserAccess` [context extension](#writing-a-node), for a child when it starts, and
again whenever its latest child ended without succeeding.

- It observes what its latest child observed last, and Unknown before it has a child.
- It succeeds once a child succeeds, and fails once the chooser has no child left. Since that
  can happen at any choice, it always counts as a node that can fail.
- A chooser may answer that it has no choice yet; the node then asks again on the next tick.
- A chooser may hand failure monitors along with a child. They run beside it and fail it once
  one of them observes True, unless it reaches its goal on the same tick; they end with it.
  Before asking for them, the node lets the chooser prepare the child, which has joined the
  statechart by then.
  `failure_reasons` names the monitors that gave up on a child, and `chosen_children` keeps
  the children apart from them.
- A reset puts it back to choosing: the children it chose before never run again.

Every chosen child joins the statechart after it was compiled, which compiles it again (see
[Changing a statechart while it runs](#changing-a-statechart-while-it-runs)). Choosing waits
until every recompile callback of the statechart is at rest, so a child is chosen against a
world that holds still.

A `StatementNode` is the node choosing its child that runs an underspecified `a(...)`
statement: the statement is grounded only when the node starts, and the chooser decides
which of its candidates run. The statement itself is not serialized; a process that ticks
the statechart elsewhere receives the chosen children instead.

## Example

A plan that first tries a slow approach and falls back to a fast one once the slow one fails.
A function that raises and counters stand in for real work:

```python
from cramph.composites import Sequence, TryInOrder
from cramph.context import StatechartContext
from cramph.executor import StatechartExecutor
from cramph.monitors import CountTicks
from cramph.node import EndStatechart
from cramph.statechart import Statechart
from cramph.threaded_nodes import FunctionCall
from semantic_digital_twin.world import World

executor = StatechartExecutor(context=StatechartContext(world=World()))
statechart = Statechart(context=executor.context)


def slip():
    raise RuntimeError("the gripper slipped")


slow_approach = FunctionCall(
    name="slow approach", function=slip, failure_types=(RuntimeError,)
)
fast_approach = CountTicks(name="fast approach", ticks=5)

plan = Sequence(
    nodes=[
        TryInOrder(nodes=[slow_approach, fast_approach]),
        CountTicks(name="retreat", ticks=5),
    ]
)
statechart.add_node(node=plan)
statechart.add_node(node=EndStatechart.when_true(node=plan))
```

After running it:

- `slow_approach` is FAILED, since its function raised one of its `failure_types`.
- `fast_approach` and `retreat` are SUCCEEDED, ended by the templates holding them.
- `plan` is SUCCEEDED.

[Running a Statechart](examples/running_a_statechart.md) executes this plan and plots it.

## Benefits

- **Modularity**: Individual steps and checks are self-contained nodes that can be reused.
- **Clarity**: The statechart structure provides a clear visual and logical representation of
  the behaviour.
- **Robustness**: Error handling and reactivity are built directly into the structure through
  monitors and transitions, and every node that ended carries an outcome saying how.
