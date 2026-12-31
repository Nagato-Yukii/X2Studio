# Onboard X2 control with a PS5 DualSense

![X2Studio Onboard Deployment Architecture](../../docs/onboard_deploy_architecture.png)

| Computer | Role |
| --- | --- |
| **PC1** · `10.0.1.40` | Bluetooth DualSense, `/dev/input/js0`, [joystick forwarder](pc1_js_forwarder.py) and EtherCAT HAL. Stock `mc` runs here. |
| **PC2** · `10.0.1.41` | Orin NX (`aarch64`) running [PS5 teleop](ps5_teleop.py), `ros2_control` at 500 Hz and ONNX policies at 50 Hz. |

PC1 forwards joystick events and idle heartbeats to PC2 over UDP port **19855**. PC2 publishes `/joy`, velocity and mode commands locally. The controller exchanges state and joint commands with the PC1 HAL over ROS 2 DDS. Keep both computers on the robot network.

## One-time build on PC2

Use a clean Bash shell with system Python 3.10 and the [deployment prerequisites](../README.md#external-prerequisites). Start at the X2Studio root with AimDK v1.1.0 unpacked alongside the repository. Keep the robot's **Fast CDR v2** environment active for all three builds.

1. Build the AimDK message package.

   ```bash
   export PYTHONNOUSERSITE=1
   source /opt/ros/humble/setup.bash
   (cd ../aimdk_v1.1.0 && colcon build --packages-up-to aimdk_msgs)
   export AIMDK_INSTALL_DIR="$(cd ../aimdk_v1.1.0/install && pwd)"
   source "$AIMDK_INSTALL_DIR/setup.bash"
   ```

2. Rebuild the ROS control messages against Fast CDR v2. Create `$HOME/ros2_control_msgs_ws/src/` and place the Humble sources for `controller_manager_msgs` (from `ros2_control`) and `control_msgs` there. Match PC2's installed package versions.

   ```bash
   (cd "$HOME/ros2_control_msgs_ws" && \
     colcon build --packages-select controller_manager_msgs control_msgs)
   source "$HOME/ros2_control_msgs_ws/install/setup.bash"
   ros2 pkg prefix controller_manager_msgs
   ros2 pkg prefix control_msgs
   ```

   Both prefixes should point inside the overlay. The onboard launcher sources it automatically when present.

3. Build the deployment workspace. The first build needs network access for ONNX Runtime and AimRT unless their dependencies are available locally.

   ```bash
   source ./deploy/env.sh
   (cd deploy && colcon build)
   ```

## Preflight and launch

Secure the robot in a safety harness and keep it supported during control handoff. Run commands from the repository root on the indicated machine. Only the forwarder script is needed on PC1.

**PC1** — Pair the DualSense, stop stock `mc` and leave the HAL running. Keep the forwarder open.

```bash
aima em stop-app mc
python3 ./deploy/onboard/pc1_js_forwarder.py
```

**PC2** — Check the leg command topic and test the pad before starting the controller.

```bash
source ./deploy/env.sh
source "$HOME/ros2_control_msgs_ws/install/setup.bash"
export ROS_LOCALHOST_ONLY=0
ros2 topic info /aima/hal/joint/leg/command --no-daemon --spin-time 2
python3 ./deploy/onboard/ps5_teleop.py --source udp --profile evdev --print-joy
```

- **Require `Publisher count: 0`.** If the query fails or the topic has a publisher, stop and check HAL discovery, stock `mc` and other controllers. Leave `SKIP_HAL_GATE` unset so the launcher checks before and after stopping unused apps.
- Verify L1 appears as button **4** and Create as **8**. The diagnostic publishes neither `/joy` nor commands. Press Ctrl+C to free the UDP port and release all buttons.

**PC2** — Launch with the sticks centered.

```bash
./deploy/onboard/start_onboard.sh
```

### What the launcher does

- Uses [the onboard DDS profile](ros_dds_quiet.xml) without a fixed IP. Leave `USE_FASTRTPS_PROFILE` unset because the desktop profile binds to `10.0.1.2`.
- Disables debug telemetry and attempts to stop `slam`, `perception`, `pnc` and `hal_camera` via `aima`. Set `STOP_PERCEPTION_APPS=0` to leave them running.
- Requests `SCHED_FIFO` priority 50 for `ros2_control_node` via `chrt -f 50`. If unavailable or denied, it warns and launches without the prefix.

Before enabling control, check `chrt -p <PID>` using the node's PID and inspect the first `[RT] Control loop` log after five seconds. The recorded PC2 run measured **500.3 Hz, max dt 2.08 ms**. Recheck timing under the current workload.

### Optional local gamepad

For a pad paired directly to PC2, run `ros2 run joy game_controller_node` and repeat the diagnostic with `--source local --profile sdl2 --print-joy`. Verify L1 is **9**. Stop both diagnostics, then launch with `./deploy/onboard/start_onboard.sh joy_source:=local ps5_profile:=sdl2`. Add `launch_joy_node:=false` if an external driver already publishes `/joy`.

## DualSense controls

Release L1 at startup, after an input gap over 0.5 s or after an emergency stop. Confirm each transition in the controller log and wait **more than 0.5 s** before the next mode request. Create bypasses this delay and blocks other actions while held.

| Input | Action |
| --- | --- |
| Create alone or L1 + R1 + Create | **Software emergency stop → `DAMPING`** |
| Options | Start in `LIE` from `DEFAULT` or `DAMPING`. From any active mode, stop control and enter `DEFAULT`. |
| L1 + Options | Switch between `LIE` and `STAND` |
| L1 + × / △ / □ | Select Walk / DreamWaQ / DUET from `STAND` or a running policy |
| Hold L1 + left stick / right stick X | Forward and lateral velocity / yaw. Release L1 or press R1 to command zero velocity. |
| ○ without R1 | Return from policy to `STAND`. From `DEFAULT`, start in `LIE`. |
| R1 + ○ | Toggle DUET arm extension |
| D-pad ↑ / ↓ | Adjust DUET height by ±0.02 m within 0.42–0.65 m |

The velocity watchdog zeros stale commands after 0.5 s. Releasing L1 leaves the active policy running. The default controller configuration includes 60° tilt protection in `STAND` and policy modes.

## Shut down and restore stock control

1. Release L1. From a policy, press ○ without R1 and confirm `STAND`. Hoist the robot clear of the ground before pressing Options without L1 to enter `DEFAULT`.
2. Stop the PC2 launch and PC1 forwarder with Ctrl+C. On PC2, repeat the preflight topic query and confirm **zero publishers** before handing control back.
3. On PC1 run `aima em start-app mc`. Confirm stock control is running and is the sole leg command publisher. On PC2, use `aima em start-app <app>` for each previously running app you need to restore.
