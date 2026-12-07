# Source in Bash: source /path/to/setup.bash robot|workstation
case "${1:-}" in
  robot)
    source /opt/ros/humble/setup.bash || return 1
    export ROS_LOCALHOST_ONLY=0 ;;
  workstation)
    source /opt/ros/jazzy/setup.bash || return 1
    unset ROS_LOCALHOST_ONLY
    export ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET ;;
  *) echo 'Usage: source setup.bash robot|workstation' >&2; return 2 ;;
esac
_joey_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)" || return 1
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_DOMAIN_ID=0
export CYCLONEDDS_URI="file://${_joey_dir}/$1.xml" ROS_LOG_DIR="${_joey_dir}/log"
unset FASTRTPS_DEFAULT_PROFILES_FILE ROS_DISCOVERY_SERVER _joey_dir
