# Source this file in each workstation Zsh terminal.
source /opt/ros/jazzy/setup.zsh || return 1
_joey_dir=${${(%):-%x}:A:h}
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_DOMAIN_ID=0
export ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET
export CYCLONEDDS_URI="file://${_joey_dir}/workstation.xml" ROS_LOG_DIR="${_joey_dir}/log"
unset ROS_LOCALHOST_ONLY FASTRTPS_DEFAULT_PROFILES_FILE ROS_DISCOVERY_SERVER _joey_dir
