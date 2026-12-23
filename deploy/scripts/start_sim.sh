#!/usr/bin/env bash
# Launch X2Studio ROS 2 controller against local AimRT MuJoCo simulation.
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEPLOY_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

source "${DEPLOY_DIR}/env.sh"

unset FASTRTPS_DEFAULT_PROFILES_FILE
export PLUGIN_INSTALL_DIR="${DEPLOY_DIR}/install/legged_system/bin"
export AIMRT_CFG_PATH="${DEPLOY_DIR}/install/legged_system/bin/ros2_chn_cfg.yaml"

exec ros2 launch rl_controllers x2_control.launch.py "$@"
