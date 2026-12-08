#!/usr/bin/env zsh
# Open Joey's right gripper once using the workstation trial network.
script_dir=${0:A:h}
source "$script_dir/setup.zsh" || exit 1
if [[ -f "$script_dir/log/workstation-wifi.xml" ]]; then
  export CYCLONEDDS_URI="file://$script_dir/log/workstation-wifi.xml"
fi

# The follower driver doubles gripper_joint1 to obtain the total jaw opening.
exec timeout 15s /opt/ros/jazzy/bin/ros2 topic pub --once --wait-matching-subscriptions 1 \
  /nero_right/control/joint_states sensor_msgs/msg/JointState \
  '{name: [gripper_joint1], position: [0.05]}'
