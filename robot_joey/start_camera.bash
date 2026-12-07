#!/usr/bin/env bash
set -e
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./setup.bash robot
source /home/agilex/camera_ros/install/local_setup.bash
export ROS_HOME="$PWD/.ros"
exec ros2 launch "$PWD/camera.launch.xml" "$@"
