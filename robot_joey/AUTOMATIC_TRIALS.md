# Repeated automatic RoboJEPA trials on Joey

**If a trial is already running, start at step 2.** Keep the camera, arm driver, and RViz running between trials. You can reuse the planner or restart it to reset its plan counter. Each trial gets a new workstation loop and its own output directory.

## 1. Set up once per session

**Joey (Bash).** Reuse the existing `joey_arm` session. For a cold start, check that both right-arm CAN interfaces are up and the arm is available. In a Joey desktop terminal, start the camera in a separate pane if needed, then launch the arm stack from another shell:

```bash
# Camera pane, only if the front camera is stopped
bash /home/agilex/multy/robojepa_connectivity/start_camera.bash
```

```bash
# Arm shell, only if the arm session is stopped
source /home/agilex/joey_ws/install/setup.bash
source /home/agilex/multy/robojepa_connectivity/setup.bash robot
bash /home/agilex/aryannav/joey_arm_launch.sh
```

Omitting `--confirm` selects automatic execution. Check that the planner reports `executing as soon as planned`. The workstation loop reads the planner log under `/home/agilex/multy/robojepa_connectivity/log`. Joey’s launcher opens new tmux shells, which can override the parent ROS environment. If the log is missing or feedback is unavailable, check the running nodes’ environment using the [Joey setup guide](JOEY_ARM_WORKFLOW.md#2-configure-a-joey-shell-and-get-feedback).

Use Joey’s `joey_arm:plan_status` window to track moves. If that window is missing after a cold start, run this on Joey once the planner is ready:

```bash
tmux new-window -d -t joey_arm -n plan_status 'bash /home/agilex/multy/robojepa_connectivity/watch_plans.bash'
```

**Workstation (Zsh).** In `jepa:confirmed_loop`, set the working directory and check that the loop can reach Joey over SSH:

```zsh
cd /home/multyxu/course/tinyml_jepa_ws/robot_jepa_team
ssh -o BatchMode=yes agilex@10.29.138.97 hostname
```

## 2. Finish the previous trial and reset

1. Let the loop exit on a model-selected hold, or press **Ctrl-C in the workstation loop pane** when you want to end the trial. Wait for the shell prompt. A hold is a planner decision; judge task success from the scene.
2. Before touching the scene, check Joey’s latest planner event and wait for the arm to be stationary. A submitted move can still execute after Ctrl-C. For a submitted plan, look for the matching `plan N done`. If delivery or execution is uncertain, inspect the planner pane before resetting.
3. Reset the scene and arm to the trial’s starting arrangement using your usual reset procedure. When the reset is complete and everyone is clear, verify **FOLLOWER** and **planner execution: ARMED** in Joey’s `joey_arm:teach` window.

### Optional: restart Joey’s planner to use `--after-plan 0`

After step 2, use this procedure if you want the next move numbered **plan 1**, or if the previous trial ended with a failed plan and the workstation loop cannot resume from a completed ID.

1. **On Joey**, find the pane in `joey_arm:arm` running `ros2 launch joey_arm ee_delta_planner.launch.py`. Press **Ctrl-C in that pane** and wait for its Bash prompt.
2. In the same pane, relaunch the planner with automatic execution and the follower interlock enabled:

   ```bash
   ros2 launch joey_arm ee_delta_planner.launch.py rviz:=false require_armed:=true require_confirmation:=false
   ```

3. Wait for the new planner to report `executing as soon as planned`. In `joey_arm:teach`, verify **FOLLOWER** and **planner execution: ARMED**. If the pane shows **ENTERING TEACH MODE** and you intend to return to follower operation, press **x** to cancel that transition and check both indicators again.
4. The status watcher follows a specific planner process and exits when that process stops. Recreate the `plan_status` window with the watcher command in step 1 once the new planner is ready.
5. **On the workstation**, continue to step 3 and enter **`0`** at the plan-ID prompt. This also applies when recording latents. After the first move completes, the latest completed ID will be `1`.

## 3. Start one trial from the workstation

In `jepa:confirmed_loop`, enter the latest completed plan ID from Joey. Use **0** only for a fresh planner that is ready and has never received a plan. IDs continue across scene resets while the same Joey planner runs.

```zsh
read 'last_plan?Last completed plan ID on Joey: '
zsh robot_joey/run_confirmed_loop.zsh --automatic --after-plan "${last_plan:?}" --episode
```

The default goal is `../runs/joey_live/demo_001_goal.png`. To use a different goal, append `--goal /absolute/path/to/goal.png` to the loop command. Use a goal image from the same front-camera viewpoint.

The workstation captures fresh camera and arm feedback, plans four steps ahead with 64 candidates per CEM iteration, and sends the first translation (up to 2 cm). Joey executes automatically. After the matching `plan N done`, the loop captures the next observation. Each launch prints its run directory under `../runs/joey_live/confirmed_loop_*/`; record that directory with the trial outcome.

**For the next trial, repeat steps 2 and 3.**

### Record a prediction and outcome for each move

For a diagnostic trial, add `--record-latents` to the workstation command in step 3:

```zsh
read 'last_plan?Last completed plan ID on Joey: '
zsh robot_joey/run_confirmed_loop.zsh --automatic --after-plan "${last_plan:?}" --episode --record-latents
```

Each step saves `prediction.pt` with the pre-move patch grid, the predicted grid one action ahead, and the selected action. Once Joey reports the corresponding plan done, the loop captures `after.png` and timestamp-matched arm feedback in `after.json` before the next proposal. It encodes that image with the same encoder and saves the observed grid and per-patch mean absolute error in `outcome.pt`. A completed pair has a `comparison.json`. A hold, interruption, or failure can leave a prediction without a paired outcome.

At the bin corner, compare commanded and measured XYZ first. Then compare `latent_mae` with `unchanged_frame_mae`, the error from using the pre-move latent as the prediction. Lower model error means the predictor beat that baseline for that frame. Inspect the patch errors around the gripper and rim as well; a frame-wide average includes stationary background.

### Compare the two heads

Run one trial at a time after resetting the scene. In the step 3 command append `--head progress` for the original scalar progress head or `--head offset` for the goal-offset head. Include `--record-latents` for both. Each proposal records the head and checkpoint. The default is `progress`.

The progress head uses the first camera image of this workstation run as the fixed start. Its objective is negative goal-latent L1 plus 0.2 times progress. The offset head takes the predicted and goal images and estimates remaining XYZ displacement in metres. Its upstream default objective is negative goal-latent L1 minus offset magnitude, with unit weights and zero extra height penalty. Its architecture has no start-image input. Both modes replan from the latest camera and arm state with the same goal and CEM settings.
