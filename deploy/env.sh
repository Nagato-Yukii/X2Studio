#!/usr/bin/env bash
# Activate ROS 2 Humble + external AimDK (aimdk_msgs) + X2Studio deploy workspace.
# Usage:
#   export AIMDK_INSTALL_DIR=/path/to/aimdk_v1.1.0/install   # optional if placed at ../aimdk_v1.1.0/install
#   source ./deploy/env.sh

_DEPLOY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export X2STUDIO_ROOT="$(cd "${_DEPLOY_DIR}/.." && pwd)"

if [ -n "${VIRTUAL_ENV:-}" ]; then
    echo "[X2Studio deploy] ERROR: Active Python venv detected (${VIRTUAL_ENV})." >&2
    echo "  ROS 2 Humble requires system Python 3.10; run 'deactivate' or open a fresh terminal first." >&2
    return 1 2>/dev/null || exit 1
fi

if [ ! -f /opt/ros/humble/setup.bash ]; then
    echo "[X2Studio deploy] ERROR: /opt/ros/humble/setup.bash not found (ROS 2 Humble required)." >&2
    return 1 2>/dev/null || exit 1
fi
source /opt/ros/humble/setup.bash

if [ -z "${AIMDK_INSTALL_DIR:-}" ]; then
    for _cand in "${X2STUDIO_ROOT}/../aimdk_v1.1.0/install" "${X2STUDIO_ROOT}/../aimdk/install"; do
        if [ -f "${_cand}/setup.bash" ]; then
            export AIMDK_INSTALL_DIR="$(cd "${_cand}" && pwd)"
            break
        fi
    done
fi

if [ -n "${AIMDK_INSTALL_DIR:-}" ] && [ -f "${AIMDK_INSTALL_DIR}/setup.bash" ]; then
    source "${AIMDK_INSTALL_DIR}/setup.bash"
else
    echo "[X2Studio deploy] WARN: AIMDK_INSTALL_DIR not found; set AIMDK_INSTALL_DIR=/path/to/aimdk_v1.1.0/install before colcon build / launch." >&2
fi

if [ -f "${_DEPLOY_DIR}/install/setup.bash" ]; then
    source "${_DEPLOY_DIR}/install/setup.bash"
fi

unset _DEPLOY_DIR _cand
