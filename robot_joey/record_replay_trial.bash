#!/usr/bin/env bash
# Run on Joey before launching the workstation trial. Ctrl-C finalizes the bag.
set -e
cd /home/agilex/multy/robojepa_connectivity
source /home/agilex/joey_ws/install/setup.bash
source ./setup.bash robot
export ROS_HOME="$PWD/.ros" TMPDIR="$PWD/tmp"
mkdir -p "$PWD/replay_trials" "$ROS_HOME" "$TMPDIR"
exec ros2 bag record -o "$PWD/replay_trials/trial_$(date +%Y%m%d_%H%M%S)" \
  /nero_right/display_planned_path \
  /nero_right/control/joint_states /nero_right/puppet/joint_states /nero_right/puppet/tcp_pose
