# External Simox grasp planning

The integration depends on the existing `grasp_planner_msgs/srv/PlanGrasp` ROS 2
interface. Simox libraries stay in the external service process; importing the
CoraPlex adapter does not require Simox or generated service messages.

## Data contract

`SimoxGraspPlanner` takes a `SimoxConfiguration` and a `SimoxService` implementation.
`RosSimoxService` borrows a node whose executor is already spinning; it does not
initialize or shut down ROS. Requests have bounded discovery and response waits.

The service fields are unstamped `geometry_msgs/Pose`. Transport uses the existing
`PoseToRos2Converter` and `PoseToSemDTConverter`, rather than duplicating their field
mapping or adding headers the service does not accept. Incoming translations must be
finite; quaternion values are validated and normalized on a copy before conversion.
Frame interpretation and tool calibration remain explicit in the planner.

`plan_grasps_for_body(graspable=..., arm=..., robot_frame=...)` snapshots the object's pose relative
to the explicit robot frame and exports `graspable.grasp_surface()` in the annotation
root frame. Temporary files remain available until the service call completes.
The server must share this filesystem.

ROS translations and exported STL coordinates are metres. The external Simox loader
converts STL coordinates to millimetres internally; multiplying the STL by 1000 first
would double-convert it. The external converter now preserves metre inputs and scales
millimetre inputs by 0.001. Its automatic unit guess is still a heuristic.

For every returned external tool pose, conversion follows:

```text
object_T_tool = inverse(base_T_object) * base_T_simox * simox_T_tool
```

The end effector's `tool_P_grasp_when_closed` and `tool_R_grasp` then provide the
standard grasp origin and axes. `GraspCandidate` stores that pose relative to the
object root, so it follows later object movement. `RankedGrasp` retains quality and
force-closure metadata; results are sorted by descending quality.

Malformed array lengths, non-finite poses/qualities and invalid quaternions are
rejected. No candidates, unavailable service and timeout raise explicit planning
errors. Quality is not a probability, and force closure is not a collision guarantee.

`timeout_ms` now covers ROS client setup, discovery, dispatch, response waiting
and response conversion. The client sends the remaining search time to Simox,
cancels a pending local future on expiry and releases its ROS client on every
exit. Increase `timeout_ms` if the installation needs more time. The previous
`response_grace_period` argument is accepted for compatibility and has no effect.
Synchronous work can finish after the deadline; the client discards a late
reply. Cancelling the local future does not interrupt work on the server.

`NoSimoxCandidates` is a `SimoxPlanningFailed` subclass. It covers a valid
empty list or either exact empty-search message from the paired service. A
failure response that claims an empty search while carrying candidates is
invalid. A caller can handle only `NoSimoxCandidates` to opt into another grasp
source while allowing transport, model and response errors to propagate.

## Robot configuration

The adapter sends the robot XML path, end-effector name, preshape name and optional
IK chain to Simox, along with the requested candidate count, quality threshold and
remaining time budget. It uses `simox_T_tool` locally. `SimoxConfiguration` refers to
an installed robot bundle whose XML can load a URDF and meshes and declare Simox's
end-effector definitions, tool frames, preshapes, finger actors and collision settings.

CoraPlex already has the robot base and arm, kinematic tree, gripper open and closed
joint states, and the grasp point and axes of the selected semantic gripper. Those
are inputs for generating a Simox bundle. Given a common frame and both tool frames,
the calibration is `inverse(shared_T_simox) * shared_T_tool`. The Stretch profile
computes it using forward kinematics in the bundled URDF. The PR2 preset uses the
known transform for the supplied XML and URDF.

General bundle generation also needs the Simox grasp frame, names and mapping for
the preshapes, closing joints and directions, and the desired collision pairs.
The external workspace's `scripts/convert_to_simox_ready.py` can prepare a URDF and
generate a wrapper template with placeholders for these settings. Planner budgets
remain caller settings. The demo leaves the optional chain empty and checks
reachability and collisions with the current CoraPlex world.

## PR2 demonstration

See [the demo instructions](../coraplex/demos/pr2_simox_demo/README.md).
The demo uses `RobotDemonstration`, standard pickup/place actions and deferred action
trials. There is no separate Simox manipulation action or Simox-specific grasp enum.

`SimoxConfiguration.from_pr2_model(robot_model_path=...)` supplies the demo preset.
Python callers using the earlier `for_pr2` helper should switch to this constructor.
Other robot/model combinations require their own calibration.

The demo uses the shared ROS-session lifecycle and standard motion actions; it has no
custom joint-action wrapper, direct gripper control or Docker-based hardware commands.
Its supported scenario is cereal pickup and placement in simulation. No bowl-specific
grasp correction or modified bowl resource is required. Real controller execution is
not demonstrated by this entry point.

The integration uses upstream `GraspCandidate`; it does not depend on the old
`feat/robot-centric-grasping` branch or its deleted `grasp.py` API.

## External service changes

The published [force-closure fix](https://github.com/zakaria-ouaddi/grasp_planner_service/commit/7d36807b8c369074c467ad529990e7b886ee3e89)
captures the measurement after each accepted grasp and preserves it through filtering
and sorting. The message schema is unchanged. The older `simox-zakaria` branch returns
hardcoded force-closure flags.

The demo is validated with the candidate-only service build and the portable robot
bundles described in the demo instructions. That build expects an empty kinematic
chain. The published force-closure fix carries the earlier PR2 XML at
`grasp_test_files/resources/robots/pr2.xml`. The demo default uses the portable bundle
at `grasp_test_files/resources/robots/pr2/pr2.xml`.

The service does not receive a full environment or the robot's live joint state.
By default, CoraPlex handles reachability using its own world. Neither the metadata nor
successful simulated execution establishes physical robot safety or contact success.
