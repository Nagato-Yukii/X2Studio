#!/usr/bin/env bash
# Launch X2Studio ROS 2 controller against real AgiBot X2 Ultra (10.0.1.2 <-> 10.0.1.40).
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEPLOY_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

source "${DEPLOY_DIR}/env.sh"

export ROS_LOCALHOST_ONLY=0
if [ "${USE_FASTRTPS_PROFILE:-1}" = "1" ] && [ -f "${DEPLOY_DIR}/ros_dds_configuration.xml" ]; then
    export FASTRTPS_DEFAULT_PROFILES_FILE="${DEPLOY_DIR}/ros_dds_configuration.xml"
else
    unset FASTRTPS_DEFAULT_PROFILES_FILE
fi

export PLUGIN_INSTALL_DIR="${DEPLOY_DIR}/install/legged_system/bin"
export AIMRT_CFG_PATH="${DEPLOY_DIR}/install/legged_system/bin/ros2_chn_cfg.yaml"

exec ros2 launch rl_controllers x2_control.launch.py "$@"
