# Joey ↔ multyxu workstation over ROS 2

Joey runs Humble and the RTX 5090 workstation runs Jazzy. Applications on both hosts use CycloneDDS, ROS domain 0, and explicit discovery peers. SSH is used to copy files and open a robot terminal. Topic data flows directly over DDS. Both hosts need their distro's `rmw_cyclonedds_cpp` package. The probe uses system Python with `rclpy` and `geometry_msgs`.

## 1. Check addresses and copy the robot files

On the workstation, open Zsh and run:

```zsh
cd /home/multyxu/course/tinyml_jepa_ws/robot_jepa_team/robot_joey
ip -4 route get 10.29.138.97
ssh agilex@10.29.138.97 'ip -4 -brief addr'
```

The tested workstation route shows `src 10.47.6.177`. Joey's Wi-Fi address is `10.29.138.97`. If either changes, update both XML files before copying: each file's `NetworkInterface` is the local address and its `Peer` is the other host. Use Joey's current IP for SSH and SCP.

```zsh
ssh agilex@10.29.138.97 'mkdir -p /home/agilex/multy/robojepa_connectivity'
scp setup.bash robot.xml roundtrip.py pose_subscriber.py start_camera.bash camera.launch.xml agilex@10.29.138.97:/home/agilex/multy/robojepa_connectivity/
```

## 2. Start the probe on Joey

From terminal A, connect to Joey:

```zsh
ssh agilex@10.29.138.97
```

In Joey's Bash shell:

```bash
cd /home/agilex/multy/robojepa_connectivity
source ./setup.bash robot
/usr/bin/python3 roundtrip.py robot --token joey_check_a --timeout 90
```

Wait for `READY robot`. This subscriber only listens on the test namespace.

## 3. Verify the return trip on the workstation

In terminal B on the workstation, run in Zsh:

```zsh
cd /home/multyxu/course/tinyml_jepa_ws/robot_jepa_team/robot_joey
source ./setup.zsh
/usr/bin/python3 roundtrip.py workstation --token joey_check_a
```

Joey should report `PASS: 10/10 payloads received and echoed`. The workstation should report `PASS: 10/10 payloads round-tripped` with latency statistics. The test sends eight synthetic poses per message over reliable `geometry_msgs/msg/PoseArray` topics ending in `/plan` and `/ack`. Both programs exit automatically. Use a distinct matching token for concurrent tests.

## 4. Run applications in these shells

Launch each publisher or subscriber from the configured shell on its host. In each new terminal, source the corresponding setup again. Source any application workspace overlay before launching its node. Existing nodes keep their original domain and middleware. Joey's arm planner was observed on domain 87, so this domain-0 probe verifies transport to a separate receiver.

To stream Joey's front RealSense, open a dedicated terminal on Joey and run:

```bash
cd /home/agilex/multy/robojepa_connectivity
bash start_camera.bash
```

The launcher loads the robot peer profile and Joey's camera workspace, starts the front RealSense and republishes compressed color images. Leave it running during the session and press Ctrl-C to stop both nodes. With the sensors active, check the compressed front camera topic from the workstation:

```zsh
ros2 topic info --verbose /camera_f/color/compressedd
ros2 topic echo --once --qos-reliability best_effort --field format /camera_f/color/compressedd sensor_msgs/msg/CompressedImage
```

The double `d` in `compressedd` is the deployed topic spelling. For a planner, subscribe to this camera stream on the workstation and publish the proposed plan on a topic agreed with the robot-side receiver. Match the fully qualified topic name, message type, compatible QoS, and waypoint frame and units. The connectivity probe uses synthetic data on its own topics.

If the probe times out, check both IP addresses, the token, and the active settings on each host:

```bash
printenv ROS_DOMAIN_ID RMW_IMPLEMENTATION CYCLONEDDS_URI
```

If the probe passes but CLI discovery looks wrong, inspect endpoints directly, bypassing the local CLI daemon:

```zsh
ros2 topic list --no-daemon --spin-time 3 -t
```

## 5. Send a single example pose from the workstation to Joey

With the shell environments from steps 2 and 3 active, start the subscriber on Joey:

```bash
cd /home/agilex/multy/robojepa_connectivity
/usr/bin/python3 pose_subscriber.py
```

Run the publisher on the workstation (Zsh):

```zsh
cd /home/multyxu/course/tinyml_jepa_ws/robot_jepa_team/robot_joey
/usr/bin/python3 pose_publisher.py
```

The publisher waits for discovery, sends one reliable `geometry_msgs/msg/PoseStamped` message on `/robojepa/example/pose`, then exits. Joey prints:

```text
example_frame: xyz=(0.25, 0.0, 0.5) quaternion=(0.0, 0.0, 0.0, 1.0)
```

Run the publisher again to send another sample. Ctrl-C stops the subscriber. The pose is synthetic and the subscriber only prints it.

## 6. View Joey's live color stream in RViz

Start the camera on Joey as in step 4. In a workstation Zsh terminal, start the persistent decoder:

```zsh
cd /home/multyxu/course/tinyml_jepa_ws/robot_jepa_team/robot_joey
source ./setup.zsh
/usr/bin/python3 image_subscriber.py
```

Leave it running. It waits for the camera, subscribes with reliable QoS and a queue depth of one, and publishes decoded BGR images with the camera's original timestamp and frame ID. In a second workstation Zsh terminal:

```zsh
cd /home/multyxu/course/tinyml_jepa_ws/robot_jepa_team/robot_joey
source ./setup.zsh
rviz2
```

In RViz, choose **Add → By display type → Image**, set **Topic** to `/robojepa/joey/image_raw`, and select **raw** transport. The image appears in the Image panel when frames arrive. Ctrl-C in the decoder terminal stops the relay.

### Incident, 2026-12-07 — blank RViz Image panel

Joey’s RealSense was running in tmux session `multy`. In the workstation’s `jepa` session, RViz had subscribed to `/robojepa/joey/image_raw`, but the decoder only logged `Waiting for compressed color frames from Joey`. A separate workstation probe received frames on `/camera_f/color/compressedd` during diagnosis. The running RViz and restarted decoder used Jazzy, domain 0, CycloneDDS, and the expected workstation peer profile. We found no evidence of a DCIST environment conflict.

We changed the decoder’s compressed-image subscription from best effort to reliable with depth one and restarted the decoder after sourcing `setup.zsh`. It logged `Publishing 1280x720 color images`. An independent subscriber received a raw image with width `1280`. The restart also refreshed DDS discovery, so the test did not isolate which change restored delivery. Verification covered raw frame delivery to the RViz topic.

**If the panel is blank again**, run these checks in a separate workstation Zsh pane while the camera and decoder are running:

```zsh
cd /home/multyxu/course/tinyml_jepa_ws/robot_jepa_team/robot_joey
source ./setup.zsh
timeout 10s ros2 topic echo --once --qos-reliability reliable --field format /camera_f/color/compressedd sensor_msgs/msg/CompressedImage
timeout 10s ros2 topic echo --once --field width /robojepa/joey/image_raw sensor_msgs/msg/Image
```

- If the compressed check times out, check Joey’s camera launcher in `multy` and the peer addresses in step 1.
- If a JPEG format arrives but the raw check times out, restart the decoder in its `jepa` pane using step 6 and repeat the raw check.
- If a width arrives, raw frames are reaching the workstation. Check the RViz Image display’s status, topic, and transport in step 6.

## 7. Propose an action on the workstation

Run the decoder from step 6. The planner subscribes to its raw image topic (RGB8 or BGR8) and publishes one `geometry_msgs/msg/Vector3Stamped` per completed inference on `/robojepa/proposed_ee_delta`. Its vector is a **relative end-effector translation in metres**. The timestamp identifies the input camera frame. `--action-frame` labels the axes in which the model was trained; the node performs no transform. It processes one frame at a time and keeps only the latest waiting frame. The topic is for proposals; a controller needs the Joey-specific convention and should check the observation timestamp before applying any proposal.

The available backend is the repository's single-rank goal-image CEM planner. It encodes the goal once, scores translation-only candidates against its latent features, then returns the first displacement of the fitted plan. Rotation and gripper control are disabled. This baseline uses the released RoboCasa `franka_omron` mapping, including its training-time zero proprioception. Its output is for inspecting the integration. A Joey checkpoint that requires measured arm state needs a matching observation adapter.

From workstation Zsh, set `GOAL_IMAGE` to an absolute path to a goal photograph from the same camera. This example uses the local released 50M predictor, training view ID 0, and a deliberately distinct baseline frame label:

```zsh
cd /home/multyxu/course/tinyml_jepa_ws/robot_jepa_team
source robot_joey/setup.zsh
/usr/bin/python3 -m robot_joey.planner_node \
  --model-python /home/multyxu/miniconda3/envs/robo_jepa/bin/python \
  --action-frame robocasa_baseline -- \
  --checkpoint ../checkpoints/wm-50m --weights cooldown_50m_120k.pth.tar \
  --goal "${GOAL_IMAGE:?set GOAL_IMAGE to the goal photograph}" \
  --embodiment franka_omron --camera-id 0
```

Inspect proposals from another configured Zsh terminal:

```zsh
ros2 topic echo /robojepa/proposed_ee_delta geometry_msgs/msg/Vector3Stamped
```

The node keeps ROS in Jazzy’s Python and runs the GPU backend once in the model interpreter. For a fine-tuned policy with the same translation output, select its adapter using `--worker-module package.module` before `--`. The worker runs from the repo root, writes `READY\n` after loading weights, reads successive NumPy .npy RGB uint8 arrays (H × W × 3) from stdin, and writes one .npy float array of shape (3,) to stdout per frame. Logs go to stderr. If the branch uses a different action space, update the ROS message contract together with that adapter.

### Joey fine-tuned checkpoint and controller interface

The [shared Joey checkpoint folder](https://drive.google.com/drive/folders/1uggh2MxKdvTx3PC7AAmXqoIFQ8I_wjFC) lists `world_model.pth.tar`, `config.json`, and `progress_head.pt`. The image encoder is separate. On branch `feat/aryannav_finetune_robojepa`, see `scripts/finetuning/simulate_cem_offline.py` for goal-image planning with measured arm state and the optional progress objective.

On Joey, `/home/agilex/joey_ws/src/joey_arm/launch/ee_delta_planner.launch.py` launches the right-arm planner by default. Its command input is **/nero_right/ee_delta** (`geometry_msgs/msg/PoseStamped`). For the translation-only planner, use `header.frame_id = "base_link"`, put dx/dy/dz in metres in `pose.position`, and use the identity quaternion (w = 1). The controller interprets the translation relative to the current tool position along arm-base axes. `/nero_right/manipulation_waypoints` is its visualization output. Execution confirmation is enabled by default, and the arm driver runs separately. The baseline proposal topic above uses a different message type and requires conversion before controller integration. Verify that the command publisher and controller share a ROS domain.

## 8. Verify the fine-tuned Nero weights offline on a workstation camera frame

The workstation checkpoint directory is `../checkpoints/joey-finetune` relative to the repo root. It contains the merged predictor, progress head, config, and a symlink to the local V-JEPA encoder. Use this offline entry point for the Joey weights. Step 7 uses the separate RoboCasa baseline adapter.

With the camera already streaming, save a frame and its ROS header to the workstation:

```zsh
cd /home/multyxu/course/tinyml_jepa_ws/robot_jepa_team
source robot_joey/setup.zsh
mkdir -p ../runs/joey_live
/usr/bin/python3 -m robot_joey.capture_frame ../runs/joey_live/current.png
```

Run the predictor and progress head on the GPU:

```zsh
/home/multyxu/miniconda3/envs/robo_jepa/bin/python -m robot_joey.offline_joey_plan \
  --checkpoint ../checkpoints/joey-finetune --image ../runs/joey_live/current.png \
  --smoke-test --output ../runs/joey_live/proposal.json
```

The diagnostic uses the current view as its goal and a labeled synthetic 7-D state. For a task check, replace `--smoke-test` with `--goal /path/to/goal.png --state X Y Z RX RY RZ CLOSED` using the right-arm state at the captured image timestamp. Supply base-frame TCP position in metres, XYZ Euler angles in radians and training-format closedness in [0,1]. The input and goal should show the same front-camera viewpoint.

This offline check uses the fine-tuning branch’s franka slot, view ID 3, BF16 encoder, four-step CEM with 64 candidates per iteration and progress-weighted latent score. It limits each translation to 2 cm and also scores a stationary trajectory. The JSON contains both scores (higher wins), the raw CEM candidate and the selected first delta in base_link metres. The capture process subscribes only; the planner reads files and writes JSON.

For the 2026-12-07 goal-conditioned check, `../runs/joey_live/demo_001_goal.png` is the last front-camera frame from Joey's `/home/agilex/aryannav/demos/demo_001/demo_001_0.mcap`. The same directory contains the live frame, the demonstration start frame, and adjacent JSON files with capture metadata. To reproduce the live-frame run using the recorded start pose as a proxy:

```zsh
cd /home/multyxu/course/tinyml_jepa_ws/robot_jepa_team
obs=../runs/joey_live
state=(${(s: :)$(/usr/bin/python3 -c 'import json,sys;print(*json.load(open(sys.argv[1]))["state"])' "$obs/demo_001_start.json")})
/home/multyxu/miniconda3/envs/robo_jepa/bin/python -m robot_joey.offline_joey_plan \
  --checkpoint ../checkpoints/joey-finetune --image "$obs/current.png" \
  --goal "$obs/demo_001_goal.png" --state "${state[@]}" \
  --state-source "demo 001 start TCP proxy; not live telemetry" \
  --output "$obs/live_to_demo_goal.json"
```

For Joey-side arm feedback, process checks and confirmed motion, see the [right-arm workflow](JOEY_ARM_WORKFLOW.md).
