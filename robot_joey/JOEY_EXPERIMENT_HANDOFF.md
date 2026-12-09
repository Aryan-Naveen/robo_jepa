# Running RoboJEPA trials on Joey

Field setup verified December 8, 2026. The workstation runs inference. Joey runs the front camera, right-arm driver, MoveIt planner, trajectory bridge, and direct-CAN teleoperation UI. The workstation publishes one translation per move on `/nero_right/ee_delta` and checks the active Joey planner’s per-process log over SSH before replanning.

**Picking up an existing session:** first read the workstation pane with `tmux capture-pane -p -J -t jepa:confirmed_loop | tail -20`. If an episode is running, its operator owns the arm. For another trial, finish the episode, reset via TEACH, then start a new workstation loop. Keep robot-side files you create under `/home/agilex/multy`.

## 1. Workstation network and environment (Zsh)

**Use Wi-Fi for SSH and ROS.** In this setup Ethernet SSH to Joey repeatedly timed out. A Mac could reach Joey during those outages. A workstation route specifically for Joey over Wi-Fi restored SSH; selecting Wi-Fi in CycloneDDS restored camera and arm feedback. The workstation’s other traffic can keep using Ethernet.

```zsh
cd /home/multyxu/course/tinyml_jepa_ws/robot_jepa_team
ip -br -4 addr
ip -4 route show default
ip -4 route get 10.29.138.97
```

The verified route was `10.29.138.97 via 10.29.160.1 dev wlp68s0 src 10.29.163.25`. If the lookup selects `eno2` and these Wi-Fi addresses are still current, install the temporary route on the **workstation**. Recheck after a reboot or network change. Substitute current addresses if DHCP changed them.

```zsh
sudo ip route replace 10.29.138.97/32 via 10.29.160.1 dev wlp68s0 src 10.29.163.25
ip -4 route get 10.29.138.97
ssh -o BatchMode=yes -o ConnectTimeout=5 agilex@10.29.138.97 hostname
```

In each workstation ROS shell, including `jepa:confirmed_loop`, apply the Wi-Fi override **after** sourcing the standard setup. The checked-in XML selects Ethernet. The generated profile stays under the local log directory.

```zsh
cd /home/multyxu/course/tinyml_jepa_ws/robot_jepa_team
source robot_joey/setup.zsh
mkdir -p robot_joey/log
sed 's/10\.47\.6\.177/10.29.163.25/' robot_joey/workstation.xml > robot_joey/log/workstation-wifi.xml
export CYCLONEDDS_URI="file://$PWD/robot_joey/log/workstation-wifi.xml"
```

This workstation setup uses Jazzy, domain 0, CycloneDDS; Joey uses Humble on domain 0. A successful SSH handshake checks only SSH. Verify the actual ROS data path once Joey’s drivers are up:

```zsh
d=$(mktemp -d /tmp/joey-feedback-XXXXXXXX)
/usr/bin/python3 -m robot_joey.capture_arm_frame "$d/current.png"
```

Success prints a live TCP state and image-to-feedback timestamp offsets within 20 ms. Images with zero TCP and joint samples point to an arm-feedback problem; check the driver and local CAN traffic on Joey.

## 2. Joey hardware and services (Bash)

Inspect the current setup with `tmux list-panes -a -F '#{session_name}:#{window_name} #{pane_current_command}'` and `ip -br link show type can`. Window names are stable across this workflow; pane IDs can change. The relay was bypassed. Both arms plug into separate USB-CAN adapters at 1 Mbit/s.

| Physical arm | Required interface | Verified USB serial | USB path | Joint frame IDs |
|---|---|---|---|---|
| Right follower | `can_right_f` | `0030003A4148570B20343133` | `1-6:1.0` | 2A5, 2A6, 2A7, 2A9 |
| Right leader | `can_right_l` | `004B00324148571420343133` | `1-13:1.0` | 155, 156, 157, 170 |

After a replug, Linux may assign a different `canN`. For each interface, use `udevadm info -q property -p /sys/class/net/INTERFACE` to verify its serial before configuring it. For example, **only if** a down interface named `can4` has the follower serial and `can_right_f` is absent:

```bash
sudo ip link set dev can4 type can bitrate 1000000 listen-only off
sudo ip link set dev can4 name can_right_f
sudo ip link set dev can_right_f up
```

Apply the same procedure with the verified leader interface and `can_right_l`. Check both with a bounded capture (`timeout 3 candump -n 12 can_right_f`, then `can_right_l`). Normal CAN acknowledgement allowed the leader to cycle through all seven joints; listen-only mode produced repeated copies of the first frame in our test.

**Cold start:** reuse active services. With the arm operator present, run each missing service in its own Joey terminal or tmux pane. Initialize each shell explicitly; Joey’s login defaults can select a different domain.

```bash
cd /home/agilex/multy/robojepa_connectivity
source /home/agilex/lorenzo/grasp_ws/install/setup.bash
source /home/agilex/joey_ws/install/setup.bash
source ./setup.bash robot
export ROS_HOME="$PWD/.ros" TMPDIR="$PWD/tmp"
mkdir -p "$ROS_HOME" "$TMPDIR"
```

- **Camera** (`multy:camera`): `bash ./start_camera.bash`.
- **Planner and bridge** (one `joey_arm:arm` pane): `ros2 launch joey_arm ee_delta_planner.launch.py rviz:=false require_armed:=true require_confirmation:=false`.
- **RViz** (another arm pane in Joey’s desktop environment): `ros2 launch joey_arm rviz.launch.py`.
- **Relay-free switch** (`joey_arm:teach`): `python3 ./direct_teach.py`. This script lives on Joey. It starts disarmed and uses the planner bridge service. The historical `teach_toggle.py` and unmodified `joey_arm_launch.sh` assume a USB relay.
- **Right follower driver** (separate arm pane): check that no other `agx_arm_ctrl_single` owns the follower, then run the command below. This enables the arm. The two gripper parameters enable proportional opening during teleoperation.

```bash
ros2 run agx_arm_ctrl agx_arm_ctrl_single --ros-args \
  -r __node:=nero_right_ctrl_node -p can_port:=can_right_f -p arm_type:=nero \
  -p auto_enable:=true -p mode:=0 -p effector_type:=agx_gripper \
  -p gripper_close_intent_width:=-1.0 -p gripper_reopen_width:=0.0 \
  -r feedback/joint_states:=/nero_right/puppet/joint_states \
  -r feedback/leader_joint_states:=/nero_right/master/joint_states \
  -r feedback/tcp_pose:=/nero_right/puppet/tcp_pose \
  -r control/joint_states:=/nero_right/control/joint_states
```

The driver should report firmware and feedback ready. The automatic planner should report `executing as soon as planned`. Keep its `ROS_LOG_DIR` pointing to the personal `log` directory via `setup.bash robot`; the workstation uses that path to confirm execution.

## 3. Reset the scene and hand off control

1. Stop the workstation loop with Ctrl-C in `jepa:confirmed_loop`, or let it exit on hold. Check Joey’s planner log and wait for the last submitted move to finish and the arm to be stationary before resetting. Ctrl-C stops future proposals; an accepted move can still finish.
2. On Joey in `joey_arm:teach`, press **t** to disarm the planner. Align the leader by hand until every joint gap is within **10°** and gripper gap within **10 mm**. Hold the leader still and press **Enter**. **TEACH tracks continuously**; moving the leader moves the follower. Stale feedback or excessive tracking error returns the UI to ALIGN.
3. After the reset, **x** stops tracking and keeps the planner disarmed. When the operator is clear and ready for RoboJEPA, press **f**. Verify **FOLLOW** and `Planner owns follower`. This hands over control; starting the workstation loop is a separate action.

## 4. Launch and monitor one recorded trial

From the configured workstation Zsh shell in step 1, use the latest completed plan ID on the current Joey planner. Use **0** for a freshly launched planner that has received no request. Each workstation loop gets a new run directory. Plan IDs continue across those runs. To read Joey’s current log without publishing:

```zsh
ssh agilex@10.29.138.97 'bash /home/agilex/multy/robojepa_connectivity/watch_plans.bash'
```

Ctrl-C exits that watcher. A failed plan consumes an ID and lacks a completion event. After resolving the failure, restart the **planner launch only**, verify its new ready state, and explicitly restore FOLLOW before using 0. See the [plan-counter restart procedure](AUTOMATIC_TRIALS.md#optional-restart-joeys-planner-to-use---after-plan-0).

Use `progress` for trial 1 and `offset` for trial 2, with the same scene reset and demo 001 goal. The original progress head uses the first image of each workstation run as a fixed start. The goal-offset head estimates remaining XYZ from the predicted image and goal; it has no starting-image input. The local checkout must support `--head`, `--record-latents`, and the fixed start in `confirmed_loop.py`. Weights are under `../checkpoints/joey-finetune`.

```zsh
read 'last_plan?Latest completed plan ID (0 only for a fresh planner): '
read 'trial_head?Head (progress or offset): '
(
  export JOEY_ROS_PYTHONPATH="$PYTHONPATH"
  unset PYTHONPATH
  exec /home/multyxu/miniconda3/envs/robo_jepa/bin/python -u -m robot_joey.confirmed_loop \
    --automatic --head "${trial_head:?}" --after-plan "${last_plan:?}" --episode --record-latents
)
```

This invocation preserves the Wi-Fi DDS profile. The existing `run_confirmed_loop.zsh` wrapper sources `setup.zsh` again, which selects Ethernet. Verify the printed head and run directory. The default goal is `../runs/joey_live/demo_001_goal.png`. The planner evaluates 64 candidates per iteration over four steps, sends the first XYZ delta on `/nero_right/ee_delta`, and waits for the matching plan to finish. Motion is automatic in FOLLOW. In earlier trials, the old head commanded a descent at the bin rim; watch the approach from Joey.

**Evidence per move:** `proposal.json` records the selected delta and expected ID. Joey’s `executing plan N` and `plan N done` establish controller acceptance and completion. `comparison.json` contains measured TCP displacement. `prediction.pt` and `outcome.pt` contain predicted and observed features; the paired camera frames are `current.png` and `after.png`. A lone proposal does not establish movement. Record the run directory and the operator’s observed outcome before resetting for the next trial.

Verified example on the workstation: `../runs/joey_live/confirmed_loop_jgea7do5`, old progress head with fixed start. The first two completed moves had measured upward displacements of 11.1 mm and 10.8 mm. Treat this as a historical run ID; inspect the live session for the current plan number.

## 5. Release the bottle

After the workstation loop stops and Joey finishes its last move, run this in workstation Zsh. Define the alias once per shell, or add the alias line to `~/.zshrc`.

```zsh
alias joey-drop='/home/multyxu/course/tinyml_jepa_ws/robot_jepa_team/robot_joey/drop_bottle.zsh'
joey-drop
```

The command requests a 100 mm opening from the right follower, using only the gripper joint. It uses the step 1 Wi-Fi profile when present. The command waits for a ROS subscriber and times out after 15 seconds. Check the release visually.

For a rotated release, stop the workstation loop, wait for the last move to finish, and leave Joey in FOLLOW. The operator can then run `joey-rotate-drop` in workstation Zsh. This requests a MoveIt plan with joint 6 at its measured angle minus 20° (clamped to its configured lower limit) and all other joints at their measured angles. Successful execution and feedback within 1° of every target are required before the right gripper opens. The workspace trial lock gives exit code 75 if a loop owns it.

```zsh
alias joey-rotate-drop='/home/multyxu/course/tinyml_jepa_ws/robot_jepa_team/robot_joey/rotate_drop.zsh'
```

The workstation wrapper calls `/home/agilex/multy/robojepa_connectivity/rotate_drop.py` on Joey. Deploy the matching copy from this directory when updating the command.
