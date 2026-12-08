# cramera-bridge

Publishes a running CRAM world to the cramera viewer, records runs into scene bundles
with the class of each entity and the world's semantic annotations
(`cramera-record-classes` names them in bundles recorded before) and the events segmind
detected (`cramera_bridge.detections`), onboards demos, replays runs a project stored in a
database of its own (`cramera-replay-run`), turns bundles back into CRAM worlds, answers questions in the entity
query language about live worlds and recorded scenes (`cramera_bridge.questions`, with
`cramera-record-answers`) and performs the plans composed in the plan builder
(`cramera_bridge.plans`). It is the CRAM side of
[cramera](https://github.com/AICOR-Solutions/cramera): the viewer, its protocol and its
plugins live in that repository and import nothing of the CRAM workspace, while this
package imports both. cramera's
[`docs/architecture.md`](https://github.com/AICOR-Solutions/cramera/blob/main/docs/architecture.md)
describes how the packages fit together. The object libraries the plan builder offers
are named by `CRAMERA_OBJECT_LIBRARIES` (`cramera_bridge.plans.objects`); this workspace
holds none of its own.

## Showing a plan in the viewer

coraplex runs a plan as one cramph statechart, executed by a plan executor. A
`CrameraVisualization` (`cramera_bridge.coraplex_backend`) among the executor's
extensions serves its world and publishes the plan tick by tick, so a coraplex
`RobotDemonstration` handed it as its `visualization` is shown in the viewer;
`LiveVisualization.progress()` is the extension publishing a plan through a
visualization already running. `cramera-live` and `cramera-onboard` run a demo file
unchanged inside a `CoraplexBackendRegistration`, which adds the visualization to every
plan executor the demo creates for its world. `cramera_bridge.performing` holds the
`TaskContext` a robot task's plans are built with and `PlanPerformance`, which performs
each in a statechart of its own.

## Replaying runs a project stored

`cramera-replay-run` (`cramera_bridge.stored_runs`) replays a run that a project stored
in a database of its own into a scene bundle. The project keeps the world's description
and the run's states apart: a run names degrees of freedom and their positions over
time, and the project's own code builds the world again, for example by composing the
same RoboCasa kitchen from its layout, style and seed.

cramera reads the runs through a source the project registers under the entry-point
group `cramera.stored_runs`. The entry point names a callable that takes no argument and
returns the source, such as its class. The source imports nothing of cramera; it only
has the shape the protocols of `cramera_bridge.stored_runs.sources` describe:

- `stored_runs(uri)` returns every run the database holds, each with an `identifier`
  and optionally a `task`, `robot` and `environment` for the scene picker.
- `replayable_run(uri, identifier)` returns the run with the `world` it is replayed in,
  the `robot` that performed it (or `None`) and its `states`: the
  `degree_of_freedom_names` and the `moments`, each with a `simulation_time` in seconds
  and the `positions` in the order the run names the degrees of freedom.

CRAM's `StoredTaskRun` already has the shape of `states`, so a source for the RoboCasa
experiments, replacing `replay_run.py`, could read:

```python
@dataclass(frozen=True)
class TaskRunEntry:
    identifier: str
    task: str
    robot: str
    environment: str


@dataclass(frozen=True)
class ReplayableTaskRun:
    world: World
    robot: AbstractRobot
    states: StoredTaskRun


class StoredTaskRuns:
    def stored_runs(self, uri):
        with TaskRunDatabase.connect(uri).session as session:
            return [
                TaskRunEntry(
                    str(run.database_id), run.task, str(run.robot), str(run.layout)
                )
                for run in session.scalars(select(StoredTaskRunDAO))
            ]

    def replayable_run(self, uri, identifier):
        with TaskRunDatabase.connect(uri).session as session:
            run = session.get(StoredTaskRunDAO, int(identifier)).from_dao()
        episode = TaskModule.tasks_by_name[run.task](
            layout=run.layout, style=run.style, seed=run.seed, robot=run.robot
        ).compose()
        return ReplayableTaskRun(episode.world, episode.robot, run)
```

```toml
[project.entry-points."cramera.stored_runs"]
robocasa = "experiments.robocasa_atomic_tasks.cramera_runs:StoredTaskRuns"
```

The replay (`StoredRunReplay`) matches the degrees of freedom by name and refuses a run
naming one the world lacks or holds several of. It samples the moments at an even frame
rate, each frame showing the latest moment at or before its time (so a `TimeSpan` that
starts between two moments starts with the earlier one), takes the snapshot a live
recording takes and stamps it with the simulated time that passed. The frames are
written as a recording into a temporary scenes directory, so a live publisher's unsaved
recording stays as it is, and saved under the run's name with the run kept in the
bundle's plan database.

`StoredRunLibrary` (`cramera_bridge.stored_runs.library`) is what the
`cramera-stored-runs` plugin reads the databases through, in the protocol's documents
(`cramera_protocol.stored_runs`): the runs of each configured database as the scene
picker offers them (`StoredRunChoice`, with the bundle each is replayed into), or why
they could not be listed, and the replay of one, which tells how far it is
(`StoredRunReplayStatus`: building the world, recording frame after frame, writing the
bundle) and answers a failure instead of raising it. Every URI it shows, and every
problem it reports, holds no password (`DatabaseUri.hidden_in`).

## Collision checks

The live publisher watches the collision checks of the world it serves: its
`CollisionCheckBoard` (`cramera_bridge.live.collision_checks`) is a consumer of the
world's collision manager, so every `compute_collisions`, such as a motion avoiding
collisions calls each tick, reports to it. Each pair is classified against its collision
rule (`get_violated_distance`, `get_buffer_zone_distance`) as violated, inside the
buffer zone or clear, as CRAM's `CollisionVisualizationMarkerPublisher` does for RViz,
but without ROS. The newest result is published with the next state snapshot
(`/collision_checks`) and recorded with every frame (`collision_checks.json`);
`publisher.collision_checks.throttle = n` keeps only every nth result of a world
checked very often.

## Publishing how plans are resolved and the queries a process asks

A process that resolves the open parts of its plans, or steps through the queries it
asks, publishes protocol documents to the live publisher of its `LiveVisualization`:

```python
publisher = visualization.publisher
highlight = publisher.scene_highlight([piece], framed=[piece])
publisher.resolutions.publish(resolutions, execution)  # PlanResolutions
publisher.query_steps.publish(steps, control)  # QuerySteps
```

`execution` (a `ResolutionExecution`) carries out a resolved plan when the viewer asks,
and `control` (a `QueryStepControl`) holds the process at each query until the viewer
moves on; either may be left out. The viewer shows the Plan resolution and Queries
panels once a process publishes them.

## Stepping through a robot task's queries

Every `RobotTaskDemo` can step through the queries it asks: its command
(`TaskCommand`) takes `--step-queries`, and then the run is published from before its
setup, so it is held at the first query it asks. `--no-hold` starts it without
holding (the viewer can turn holding on), `--port` (8765 by default) is where it is
published, and `--name` the name its recording is saved under.

```bash
python -m cramera_bridge.demos.query_stepping --bundle ~/.cramera/scenes/aicor_medical_lab
python -m cramera_bridge.demos.garmi_apartment --step-queries --name garmi_run_1
curl -X POST -H 'Content-Type: application/json' -d '{}' http://127.0.0.1:8765/query_steps/next
```

Only the task's own queries are stepped: those asked on the run's thread by code outside
the CRAM workspace, such as `VesselTransferDemo` finding its robot, the bench's handles
and its vessel, and the parts a plan leaves open, which coraplex grounds through the
`query_backend` of the context's `StatementGrounding`. What CRAM's packages ask for their own purposes, such as a
robot part finding its robot or the world reasoner's rules, is answered without a step.
Each query is held where it is asked and again where its answering ends; a part a plan
leaves open ends once its candidate was carried out, and its answers are published as
they are given. A step names the action under way, or the task while none is. The
recording keeps the steps (`query_steps.json`) and is stamped with a clock that stands
still while the run is held, so its replay keeps the run's pace.

`cramera_bridge.query_stepping.QueryStepper` does this for any thread:
`QueryStepper.watching()` steps the queries asked until the block ends,
`QueryStepper.resolving(backend)` wraps a context's backend, and
`QueryStepper.progress()` is the executor extension naming the action under way.
`HeldQueries` (`cramera_bridge.live.query_steps`) is the `QueryStepControl` that holds
the thread.

`cramera_bridge.demos.garmi_apartment` is CRAM's GARMI demonstration as a task demo:
GARMI carries a bowl off the kitchen counter and a spoon out of a drawer to the table,
each transport grounded by a query. It needs ROS 2 with `iai_garmi_apartment` and
`garmi_description` built, the apartment from iai_maps' `ros-jazzy` at c56afb3 or later,
which poses it in the occupancy map frame.
