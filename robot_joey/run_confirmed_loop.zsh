#!/usr/bin/env zsh
set -e
cd "${0:A:h}/.."
source robot_joey/setup.zsh
export JOEY_ROS_PYTHONPATH="$PYTHONPATH"
unset PYTHONPATH
exec /home/multyxu/miniconda3/envs/robo_jepa/bin/python -u -m robot_joey.confirmed_loop "$@"
