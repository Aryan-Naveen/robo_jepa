# Joey right-arm workflow for RoboJEPA

Use Bash on Joey and Zsh on the workstation. The camera and arm have separate drivers. The arm driver publishes measured state; MoveIt and the trajectory bridge are needed for planned motion. Coordinate ownership of the arm with the collaborator before starting a driver or switching modes.

## 1. Inspect Joey before starting anything

From the workstation:

```zsh
ssh agilex@10.29.138.97
```

On Joey:

```bash
tmux list-sessions
ip -br link show | grep can_right
ps -eo pid,ppid,user,comm,args | grep -E '[a]gx_arm_ctrl_single|[e]e_delta_planner|[t]rajectory_bridge|[m]ove_group|[t]each_toggle.py|[c]onfirm_on_enter|[r]obot_state_publisher'
```

Reuse an existing driver on `can_right_f` after checking with its operator. The full launcher checks both `can_right_f` and `can_right_l` are UP and refuses to start a second driver. A `robot_state_publisher` consumes joint states to publish transforms; seeing it alone does **not** establish that hardware feedback is running.

## 2. Configure a Joey shell and get feedback

Run this in each Joey shell that will launch a ROS process for the workstation link:

```bash
source /home/agilex/joey_ws/install/setup.bash
cd /home/agilex/multy/robojepa_connectivity
source ./setup.bash robot
printenv ROS_DISTRO ROS_DOMAIN_ID RMW_IMPLEMENTATION CYCLONEDDS_URI
ros2 pkg prefix agx_arm_ctrl
```

Expect Humble, domain 0, CycloneDDS and the personal `robot.xml` profile. Joey’s interactive shell startup contains other ROS defaults. A pre-existing driver keeps the environment it started with. To inspect it, substitute its PID in `tr '\0' '\n' < /proc/PID/environ | grep -E '^(ROS_DOMAIN_ID|RMW_IMPLEMENTATION|CYCLONEDDS_URI)='`.

If you only need state and the collaborator confirms the arm is available, use the feedback-only invocation from `/home/agilex/aryannav/demo_launch.sh`:

```bash
ros2 run agx_arm_ctrl agx_arm_ctrl_single --ros-args \
  -r __node:=nero_right_ctrl_node -p can_port:=can_right_f -p arm_type:=nero \
  -p auto_enable:=false -p mode:=1 -p effector_type:=agx_gripper \
  -r feedback/joint_states:=/nero_right/puppet/joint_states \
  -r feedback/leader_joint_states:=/nero_right/master/joint_states \
  -r feedback/tcp_pose:=/nero_right/puppet/tcp_pose
```

Leave the driver running. If the front camera is already streaming, reuse it. Otherwise, start it from another Joey shell with `bash /home/agilex/multy/robojepa_connectivity/start_camera.bash`.

## 3. Verify the model inputs on the workstation

```zsh
cd /home/multyxu/course/tinyml_jepa_ws/robot_jepa_team/robot_joey
source ./setup.zsh
timeout 10s ros2 topic echo --once --qos-reliability best_effort /nero_right/puppet/tcp_pose geometry_msgs/msg/PoseStamped
timeout 10s ros2 topic echo --once --qos-reliability best_effort /nero_right/puppet/joint_states sensor_msgs/msg/JointState
timeout 10s ros2 topic echo --once --qos-reliability reliable --field format /camera_f/color/compressedd sensor_msgs/msg/CompressedImage
```

These commands establish delivery. Three separate echo calls do not yield a synchronized observation. For a model run, pair TCP pose and gripper feedback with the image timestamp, convert the quaternion to XYZ Euler angles and use the checkpoint’s gripper closedness convention. [Workstation inference instructions](README.md#8-verify-the-fine-tuned-nero-weights-offline-on-a-workstation-camera-frame) accept that state explicitly. The earlier live-image test used a demo pose as a proxy.

## 4. Preview the proposal on Joey

In a configured Joey shell, start the receiver first:

```bash
ros2 topic echo --once --qos-reliability reliable /robojepa/preview/ee_delta geometry_msgs/msg/PoseStamped
```

From the workstation repo root, after sourcing `robot_joey/setup.zsh`, run `/usr/bin/python3 -m robot_joey.publish_preview /path/to/proposal.json` with the newly computed result. Compare the source timestamp, frame and XYZ with the proposal. This topic is separate from the arm controller.

## 5. Later, run a confirmed motion test with the arm operator

End your own feedback-only driver before switching to the full arm stack. For a first motion test use Joey’s confirmation workflow:

```bash
bash /home/agilex/aryannav/joey_arm_launch.sh --dry-run --confirm
bash /home/agilex/aryannav/joey_arm_launch.sh --confirm
```

The first command shows the tmux layout. The second starts the driver in command mode with auto-enable, the teach/follower switch, MoveIt, trajectory bridge, RViz, and a confirmation pane. Omitting `--confirm` allows a successful plan to execute automatically when armed. The wrapper creates new tmux shells. Check the **running** driver and planner environments and repeat step 3 before sending a delta; sourcing the parent shell alone does not guarantee those panes use domain 0.

With the operator in follower mode and the bridge armed, the controller accepts one relative `PoseStamped` on `/nero_right/ee_delta`: `base_link` axes, XYZ displacement in metres, identity quaternion for translation only. Generate a fresh proposal from measured state, review the resulting trajectory in RViz, and confirm in Joey’s Enter-to-execute pane. Check TCP feedback after execution before replanning. `/nero_right/manipulation_waypoints` is visualization output.

At the end, stop the nodes you started with Ctrl-C in their panes. Re-run the process check in step 1. Identify a remaining process by PID, namespace and owner before deciding with the operator whether to stop it.

### Capture matched live feedback for a preview

With the camera and feedback driver running, use a fresh output directory on the workstation. This capture selects a frame bracketed by both feedback streams and rejects nearest samples farther than 20 ms from its timestamp. It records the measured gripper width separately and uses the constant closedness convention for the model input.

```zsh
cd /home/multyxu/course/tinyml_jepa_ws/robot_jepa_team
source robot_joey/setup.zsh
d=../runs/joey_live/paired_$(date +%Y%m%d_%H%M%S)
mkdir -p "$d"
/usr/bin/python3 -m robot_joey.capture_arm_frame "$d/current.png"
state=(${(s: :)$(/usr/bin/python3 -c 'import json,sys; print(*json.load(open(sys.argv[1]))["state"])' "$d/current.json")})
/home/multyxu/miniconda3/envs/robo_jepa/bin/python -m robot_joey.offline_joey_plan \
  --checkpoint ../checkpoints/joey-finetune --image "$d/current.png" \
  --goal ../runs/joey_live/demo_001_goal.png --state "${state[@]}" \
  --state-source "live matched TCP; constant training gripper closedness" --output "$d/proposal.json"
```

Start the preview receiver in step 4, then run `/usr/bin/python3 -m robot_joey.publish_preview "$d/proposal.json"` in the same workstation shell.

### Repeat confirmed steps from the workstation

Once a reviewed step has finished, find its ID in the planner pane on Joey (for example, `plan 1 done`). From the workstation repo root:

```zsh
zsh robot_joey/run_confirmed_loop.zsh --after-plan 1 --max-steps 10
```

Use the actual last completed ID. The loop loads the checkpoint and demo 001 goal once, captures fresh timestamp-matched camera/arm feedback for each iteration, then requests at most one translation of up to 2 cm. It checks the planner confirmation parameter, checks for arm drift since capture and competing command endpoints, and sends once. Review each numbered preview in Joey’s RViz and press Enter in **Joey’s confirmation pane** to move. The workstation reads the active planner’s per-process log over SSH and only proceeds after the same plan has executed and reported success. Keep the controller and SSH connection available. Per-step observations and scores are saved under `../runs/joey_live/confirmed_loop_*/step_*/`.

A selected hold, step limit, failed check or ambiguous delivery ends the loop. Run only one command source. Ctrl-C in the workstation loop window stops future proposals; a plan already waiting on Joey remains pending, and an executing plan continues. To start another loop, verify the controller’s actual state and last completed ID first.

For an episode without the default ten-step limit, run manually in workstation Zsh:

```zsh
cd /home/multyxu/course/tinyml_jepa_ws/robot_jepa_team
zsh robot_joey/run_confirmed_loop.zsh --after-plan 3 --episode
```

Replace 3 with the last completed ID in Joey’s `plan_status` window. The model selecting hold ends the run; the operator can also stop when the goal is reached. During confirmation, a transient SSH timeout pauses status checks and reconnects to verify the same controller and plan. It does not resend the delta. Other failures may end the run. Inspect the robot-side status before resuming. Each new proposed move still needs Enter in Joey’s confirmation pane.

### Run with automatic execution

Launch Joey’s arm session without `--confirm`. In follower mode with the bridge armed, each successfully planned delta executes immediately. From the workstation repository root, start an episode against a freshly restarted planner with:

```zsh
zsh robot_joey/run_confirmed_loop.zsh --automatic --after-plan 0 --episode
```

Use the latest completed plan ID when resuming the same planner process. The loop waits for that process to report the submitted plan executing and done before it captures another observation. Ctrl-C on the workstation stops future proposals. A submitted move can still finish.
