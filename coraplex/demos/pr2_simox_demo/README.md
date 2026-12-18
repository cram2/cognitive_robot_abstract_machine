# Simox carton demonstration

Simox runs as an external ROS 2 `/plan_grasp` service. This demo exports the carton's
actual geometry, requests ranked grasps, converts them to upstream `GraspCandidate`
objects, and uses the standard `PickUpAction` and `PlaceAction` in simulation.
The upstream `PickAndPlaceAction` trials the complete pickup and placement before
selecting a grasp, rejecting grasps that cannot complete either step.

## Run

Use three terminals in the same ROS domain. On a standalone laptop, the
standard ROS domain is sufficient. The simulation uses `iai_pr2_description`
and the Jazzy maps overlay with `iai_apartment` and `iai_objects`.

```bash
# Terminal 1
source ~/grasp_planner/install/setup.bash
ros2 run grasp_planner_service grasp_planner_service_node
```

```bash
# Terminal 2
rviz2
```

In Terminal 3, activate your CoraPlex Python environment and source the Simox
workspace for `grasp_planner_msgs`. Run from the monorepo root after the
service has started.

```bash
source ~/grasp_planner/install/setup.bash
python coraplex/demos/pr2_simox_demo/demo.py
```

The default PR2 demo uses the cereal carton, displays the calculated grasps,
and loads the portable model from
`~/grasp_planner/grasp_test_files/resources/robots/pr2/pr2.xml`. Use
`--robot-xml` to select an installed model at another location. Use the matching
model bundle for each profile. The client and service must share a filesystem
because the service reads the exported XML and STL by absolute path. ROS positions
and exported mesh coordinates use metres.

## Simox robot configuration

`SimoxConfiguration` selects the robot XML, the named end effector and its starting
hand pose (`preshape_name`, default `open`). It also sets the candidate count, quality
threshold, call timeout and an optional service-side IK chain. Leave the chain empty
for this demo so CoraPlex checks reachability in the simulated scene.

The planner uses `simox_T_tool` locally to map the tool pose returned by Simox to
CoraPlex's tool frame. The PR2 preset assumes the supplied bundle has a Simox tool
joint at `xyz="0.13 0 0"`, `rpy="0 1.5707963 0"` relative to the right palm.
CoraPlex already reads the grasp point and axes from the selected semantic gripper.
The calibration can also be computed from forward kinematics when both tool frames
are present in a robot description, as the Stretch profile does using its bundled
URDF. The Simox end-effector and preshape names, finger closure actors, and collision
settings come from the Simox bundle. See the [integration notes](../../../docs/simox_integration.md#robot-configuration)
for what can be generated from the robot description.

## Choose an approach

The default `--approach auto` tries the robot-facing side of an upright carton first.
The demo measures that side from wherever the robot is standing. Rotating the carton
doesn't rotate the preferred direction with the printed front of the box.

```bash
python coraplex/demos/pr2_simox_demo/demo.py --object milk --approach front
python coraplex/demos/pr2_simox_demo/demo.py --object cereal --approach top
```

`top` prefers a downward approach. `left`, `right`, and `back` name the side
of the carton as viewed from the robot. Within the preferred direction, the demo
prioritizes square approaches near the center of the face. Grasp quality breaks
ties between Simox candidates. The robot still trials the complete pickup and
placement and can use a fallback if the preferred candidates fail. The terminal
reports whether the selected grasp matched the preference.

Use `--approach any` to try Simox candidates in their original quality order. If
`--surface-fallback` is enabled in that mode, the existing ordering of
surface candidates between the first three Simox candidates and the rest applies.

## Run another robot or carton

Use `--robot` to select the collision-checked profile and `--object` to select
`cereal` or `milk`. Supply the corresponding audited Simox XML with `--robot-xml`.
The XML can reference meshes and metadata next to it, so keep its bundle intact.

| `--robot` | Scene and bundle |
| --- | --- |
| `pr2` | PR2 description, apartment scene, and matching PR2 Simox XML |
| `tracy` | Tracy description and right-gripper bundle. Use the pad-centred Tracy XML and `assets.json` for cereal. Use the original Tracy bundle for milk. |
| `tiago` | TIAGo++ description and matching dual-arm Simox bundle |
| `stretch` | Stretch XML with the matching `.urdf` and meshes beside it |

Start the service with `-p centered_box_sampling:=true` for TIAGo++ and Tracy
cereal. Use the service's default sampler for the other profiles. Start the
service and RViz before running the PR2 milk command.

```bash
python coraplex/demos/pr2_simox_demo/demo.py \
  --robot pr2 --object milk --robot-xml /absolute/path/to/pr2/pr2.xml \
  --surface-fallback
```

`--surface-fallback` adds local surface candidates. On a valid empty search,
it tries the surface candidates alone.
The PR2 cereal profile includes these candidates by default when an approach is
preferred. Use `--no-surface-fallback` to run with Simox candidates only. Enable
the supplement explicitly for PR2 milk, Tracy milk, or Stretch to use the tested
profile policy. Service timeouts, missing models, and invalid responses stop the run.
The live command requests fresh grasps on every run. Model packages and exported
bundles come from the corresponding robot and Simox deployments.

The demos report the final translation and rotation error and whether
placement released the object. Success requires release within 10 mm and 2°.

## Motion and ROS ownership

The demo composes upstream `ParkArmsAction`, `MoveTorsoAction` and
`PickAndPlaceAction`. Arm joint targets come from the robot's semantic configurations.
The standard actions handle grasping and release. Simox supplies grasp orientation
through the configured tool calibration.

`RobotDemonstration` starts the ROS session and builds the statechart. The planner
borrows the session's node and the demo stops RViz publishing before the session
closes. The transport can also borrow a node owned by another application,
provided its executor is already spinning.

This command uses kinematic simulation. Physical operation requires a separate
controller setup and measured scene.

## Tests

```bash
CRAM_ORM_BUILD=never python -m pytest test/coraplex_test/test_simox_candidates.py \
  test/coraplex_test/test_simox_grasp_approach.py \
  test/coraplex_test/test_simox_grasp_planner.py \
  test/coraplex_test/test_simox_grasp_visualization.py \
  test/coraplex_test/test_simox_demo.py \
  test/coraplex_test/test_simox_service_reliability.py \
  test/coraplex_test/test_simox_multi_robot_demo.py -q
```

These tests mock the external service and include a complete simulated pick-and-place.
They do not require a running Simox server. Cap memory and use the project's configured
interpreter as described in `AGENTS.md`.

## Limits

Simox quality and measured force-closure values are retained alongside each candidate.
They do not certify a collision-free trajectory. The default configuration leaves
Simox's kinematic chain empty because the service does not receive the current robot
joint state; CoraPlex tests reachability against its current simulated world.
The external service's existing collision checks do not contain the apartment scene,
and its legacy “collision-free” log message should not be treated as a guarantee.
Physical robot execution and contact behavior remain unverified.

## RViz

Start `rviz2` in the same ROS domain before running the demo. The robot, carton,
and scene are published before Simox starts planning. The standard
pick-and-place starts after the candidates are available.

Add a MarkerArray display on `/semworld/viz_marker` and use the fixed frame
printed by the visualization publisher. The PR2 apartment uses
`apartment/apartment_root`.
The demo stops its visualization publisher and executor when it finishes or fails.

### Display the calculated grasps

Add a second MarkerArray display on `/coraplex/grasp_markers` and set its
Durability Policy to **Transient Local**. Use `--no-show-grasps` to hide the
grasp overlay.

Each label shows the source, rank, and Simox quality when available. The red
axis shows the approach, the green axis shows the closing direction, and the
blue axis completes the grasp frame. The axes follow the carton as it moves.
After a successful pick-and-place, the demo keeps the completed grasp in gold
for four seconds and clears the markers before closing ROS.

The external Simox `/grasp_markers` display is also available for inspecting the
service's own scene using its `world` frame.
