#!/usr/bin/env bash
set -eo pipefail
ONBOARD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEPLOY_DIR="$(cd "$ONBOARD_DIR/.." && pwd)"
source "$DEPLOY_DIR/env.sh"
overlay="$HOME/ros2_control_msgs_ws/install/setup.bash"
if [[ -f "$overlay" ]]; then source "$overlay"; fi
profile="$ONBOARD_DIR/ros_dds_quiet.xml"
if [[ ${USE_FASTRTPS_PROFILE:-0} == 1 ]]; then
    profile="$DEPLOY_DIR/ros_dds_configuration.xml"
else
    # Some Fast DDS builds accept the XML but keep the default log consumer.
    rtps='\[(HOSTID|PARTICIPANT|PUBLISHER|SUBSCRIBER|RTPS_[A-Z_]+)\]'
    quiet_rtps() { trap '' INT TERM; sed -uE "/\[Warning\].*$rtps/d"; }
    exec > >(quiet_rtps) 2> >(quiet_rtps >&2)
fi
export ROS_LOCALHOST_ONLY=0 PYTHONUNBUFFERED=1 FASTRTPS_DEFAULT_PROFILES_FILE="$profile" FASTDDS_DEFAULT_PROFILES_FILE="$profile"

# 1. Hard safety gate: refuse to start if another controller (e.g. stock mc) is publishing leg commands.
check_hal_publishers() {
    local topic=/aima/hal/joint/leg/command info count
    if ! info=$(timeout 5 ros2 topic info "$topic" --no-daemon --spin-time 2); then
        echo "[SAFETY GATE] Failed to query $topic. Check HAL and DDS discovery." >&2
        exit 1
    fi
    count=$(awk '/^Publisher count:/ {print $0}' <<< "$info")
    if [[ "$count" != "Publisher count: 0" ]]; then
        echo "[SAFETY GATE] Cannot confirm zero publishers on $topic (${count:-missing count})." >&2
        echo "[SAFETY GATE] Refusing to start. Run first: ssh agi@10.0.1.40 \"aima em stop-app mc\"" >&2
        exit 1
    fi
    echo "[SAFETY GATE] $topic Publisher count: 0 (OK)"
}
if [[ ${SKIP_HAL_GATE:-0} == 1 ]]; then
    echo "[SAFETY GATE] WARNING: HAL publisher check disabled by SKIP_HAL_GATE." >&2
else
    check_hal_publishers
fi

# 2. Stop unused PC2 perception/camera/SLAM apps so Orin NX has headroom for 500 Hz RT control.
if [[ ${STOP_PERCEPTION_APPS:-1} == 1 ]] && command -v aima >/dev/null 2>&1; then
    UNUSED_APPS=(slam perception pnc hal_camera)
    echo "[ONBOARD] Stopping unused perception apps on PC2: ${UNUSED_APPS[*]}"
    for app in "${UNUSED_APPS[@]}"; do
        timeout 6 aima em stop-app "$app" >/dev/null 2>&1 || echo "[ONBOARD] Could not stop $app." >&2
    done
    # The four stop calls can take up to 24 seconds. Recheck before starting control.
    if [[ ${SKIP_HAL_GATE:-0} != 1 ]]; then check_hal_publishers; fi
fi

export PLUGIN_INSTALL_DIR="$DEPLOY_DIR/install/legged_system/bin"
export AIMRT_CFG_PATH="$PLUGIN_INSTALL_DIR/ros2_chn_cfg.yaml"
exec ros2 launch "$DEPLOY_DIR/rl_controllers/launch/x2_control.launch.py" \
    use_joy_teleop:=true joy_mode:=ps5 joy_source:=udp ps5_profile:=evdev \
    enable_debug_telemetry:=false use_rt_priority:=true "$@"
