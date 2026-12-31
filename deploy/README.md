# X2Studio ROS 2 Test Deployment (`deploy/`)

Minimal `ros2_control` test deployment stack for **AgiBot X2 Ultra (31-DoF)**. Both MuJoCo Sim2Sim and real-robot testing communicate over the exact same `aimdk_msgs` ROS 2 topics, so the controller (`legged/X2Controller`) is completely agnostic to whether it is connected to simulation or hardware.

![X2Studio Deployment Architecture](../docs/deploy_architecture.png)

```text
joy_interface.py (/cmd_vel, FSM)
        │
        ▼
rl_controllers (legged/X2Controller: 5-state FSM + registered 50 Hz ONNX policies: Walk, DreamWaQ, DUET)
        │
        ▼
legged_system (31-DoF ros2_control hardware interface @ 500 Hz, AimRT ROS 2)
        │
        ├──► AimRT MuJoCo Simulator (Sim2Sim)
        └──► AgiBot X2 Ultra Real Robot (10.0.1.2 <-> 10.0.1.40)
```

## External Prerequisites

> **Important:** Run all ROS 2 build and launch commands in a **clean terminal without the RL Python 3.12 virtualenv** (`deactivate` first if `./env.sh` was sourced). ROS 2 Humble `rclpy` requires system Python 3.10.

Keep large SDKs and simulators external to this repository:

1. **Ubuntu 22.04 + ROS 2 Humble** (`ros-humble-ros2-control`, `ros-humble-ros2-controllers`, `ros-humble-robot-state-publisher`) and **CMake `>= 3.24`**.
2. **AimDK (`aimdk_msgs` v1.1.0)**: Download from the official [AgiBot AimDK Portal](https://x2-aimdk.agibot.com/), build it with `colcon build`, and expose its install directory in each new terminal (or place it at `../aimdk_v1.1.0/install` next to `X2Studio` for automatic detection):
   ```bash
   export AIMDK_INSTALL_DIR=/path/to/aimdk_v1.1.0/install
   ```
3. **ONNX Runtime (`1.19.2`) & AimRT (`v1.4.0`)**: Automatically downloaded during CMake configure from official GitHub releases ([Microsoft ONNX Runtime](https://github.com/microsoft/onnxruntime/releases/tag/v1.19.2), [AimRT](https://github.com/AimRT/AimRT/releases/tag/v1.4.0)). Note that AimRT also fetches transitive C++ dependencies (e.g. `asio`, `fmt`, `gflags`, `jsoncpp`, `protobuf`, `oneTBB`, `yaml-cpp`) on first configure, so network access is required for a clean build. Optional overrides: `ONNXRUNTIME_ROOT`, `AIMRT_LOCAL_SOURCE`.
4. **MuJoCo Simulator (Sim2Sim only, optional for real robot)**: Obtain AgiBot's official AimRT MuJoCo simulator for X2 Ultra from the [AgiBot AimDK Portal](https://x2-aimdk.agibot.com/) (companion open-source assets: [`AgibotTech/agibot_x2_urdf`](https://github.com/AgibotTech/agibot_x2_urdf), [`AgibotTech/x2_rl_deploy`](https://github.com/AgibotTech/x2_rl_deploy)). Note: `deploy/urdf/x2_ultra.urdf` provides kinematics and `ros2_control` tags without bundling visual `.STL` meshes; RViz mesh rendering is optional and requires an external mesh package.

## Build

```bash
export AIMDK_INSTALL_DIR=/path/to/aimdk_v1.1.0/install   # optional if at ../aimdk_v1.1.0/install
source ./deploy/env.sh
cd deploy
PYTHONNOUSERSITE=1 colcon build
```

## Sim2Sim Testing (with External AimRT MuJoCo Simulator)

Always launch via `start_sim.sh` / `start_real.sh` (they set `AIMRT_CFG_PATH` and `PLUGIN_INSTALL_DIR` automatically before invoking `ros2 launch rl_controllers x2_control.launch.py`):

```bash
# Terminal 1: launch your external AimRT MuJoCo simulator for X2 Ultra

# Terminal 2: launch X2Studio controller (loads models/walk/policy.onnx & models/dreamwaq/policy.onnx by default)
export AIMDK_INSTALL_DIR=/path/to/aimdk_v1.1.0/install   # optional if at ../aimdk_v1.1.0/install
./deploy/scripts/start_sim.sh

# Optional: test alternate checkpoints without copying files
./deploy/scripts/start_sim.sh policy_path:=/path/to/custom_walk.onnx
./deploy/scripts/start_sim.sh dreamwaq_policy_path:=/path/to/custom_dreamwaq.onnx
./deploy/scripts/start_sim.sh duet_policy_path:=/path/to/custom_duet.onnx

# Terminal 3: launch GUI teleop (or publish /cmd_vel directly)
export AIMDK_INSTALL_DIR=/path/to/aimdk_v1.1.0/install   # optional if at ../aimdk_v1.1.0/install
source ./deploy/env.sh
python3 ./deploy/scripts/joy_interface.py
```

FSM sequence: **`Start / Stop Control`** (`DEFAULT -> LIE`) -> **`Mode Switch`** (`LIE -> STAND`) -> **`Enter Walk Mode`** (`/walk_mode`), **`Enter DreamWaQ`** (`/dreamwaq_mode`), or **`Enter DUET Mode`** (`/duet_mode`, supports hot-switching across policies) -> **`Position Control`** (`POLICY -> STAND`).

Registered policies & deploy command clamps (`x2_walk.yaml` / `joy_interface.py`, zero-command deadzone `0.05`):
- **`Walk`** (`models/walk/policy.onnx`, `390 = 78 × 5` `term_major`, `/walk_mode`, gamepad `X`): `vx ∈ [-0.8, 1.0] m/s`, `vy ∈ [-0.30, 0.30] m/s`, `wz ∈ [-1.0, 1.0] rad/s`.
- **`DreamWaQ`** (`models/dreamwaq/policy.onnx`, `410 = 82 × 5` `step_major` + `0.8 s` gait clock + `[-100, 100]` clip, `/dreamwaq_mode`, gamepad `RB + A`): conservative deploy limits `vx ∈ [-0.5, 0.8] m/s`, `vy ∈ [-0.35, 0.35] m/s`, `wz ∈ [-1.0, 1.0] rad/s` (training sampled up to `vx ∈ [-0.6, 1.0]`, `vy ∈ [-0.50, 0.50]`, `wz ∈ [-1.57, 1.57]`).
- **`DUET`** (`models/duet/policy.onnx`, `425 = 85 × 5` `term_major` -> `13`-DoF RL + `17`-DoF external upper body, `/duet_mode`, gamepad `B`): conservative deploy velocity limits `vx ∈ [-0.6, 0.8] m/s`, `vy ∈ [-0.30, 0.30] m/s`, `wz ∈ [-0.8, 0.8] rad/s`; standing body height `0.42–0.65 m` & walking height `0.50–0.60 m` via `/duet_body_height` (velocity gated until height enters walking range); smooth outstretched flat arms toggle ("把手伸平") via `/duet_arm_extend` (`1.0` extend / `0.0` default rest).
- Physical USB gamepad (`joy.yaml`, enabled with `use_joy_teleop:=true`) scales stick inputs to `vx ±0.8`, `vy ±0.30`, `wz ±1.0` (`LB` deadman); active controller policy clamps still enforce per-policy bounds (e.g., `vx >= -0.5` in `DreamWaQ`). Releasing `LB` immediately zeroes `/cmd_vel`, and a `0.5 s` `cmd_vel` watchdog (`SafetyCfg.cmd_vel_timeout_s`) zeroes velocity if teleop stops or disconnects.
- GUI teleop (`joy_interface.py`): keyboard `W/S` (`vx`), `A/D` (lateral strafe `vy`), `Q/E` (yaw turn `wz`), `Space` (stop), `1–6` (FSM/policy buttons), `R/F` (DUET height ±0.02 m), `T` (DUET extend arms flat), `Esc` (emergency stop); mouse drag controls `vx` (up/down) and lateral strafe `vy` (left/right).

Hardware notes:
- **Pelvis IMU**: `legged_system` subscribes to `/aima/hal/imu/torso/state`, which on X2 Ultra is physically mounted on the pelvis (`frame_id: base_link`, below the waist joints; distinct from `/aima/hal/imu/chest/state`), matching training root observations.
- **Effort limiting**: RL policies output joint position targets plus `Kp`/`Kd` setpoints (`Kp = 0.0, Kd = 1.5` pure damping on the 8 wrist/head passive joints); final actuator torque clamping is enforced by the lower-level robot firmware or MuJoCo simulator.

## Real Robot Testing (Off-board, Tethered Safety Harness Required)

1. Connect Ethernet (`10.0.1.2/24` on host, `10.0.1.40` on X2 Ultra) and stop onboard `mc` via `ssh agi@10.0.1.40 "aima em stop-app mc"`.
2. Launch controller & GUI (set `AIMDK_INSTALL_DIR` in each terminal if not at `../aimdk_v1.1.0/install`):
   ```bash
   export AIMDK_INSTALL_DIR=/path/to/aimdk_v1.1.0/install
   ./deploy/scripts/start_real.sh
   ```
   ```bash
   export AIMDK_INSTALL_DIR=/path/to/aimdk_v1.1.0/install
   source ./deploy/env.sh
   export ROS_LOCALHOST_ONLY=0
   export FASTRTPS_DEFAULT_PROFILES_FILE="$X2STUDIO_ROOT/deploy/ros_dds_configuration.xml"
   python3 ./deploy/scripts/joy_interface.py
   ```
3. Before exiting on the ground, always return to **`STAND`** (`Position Control`) -> hoist off ground -> **`DEFAULT`** (`Start / Stop Control`) -> restore onboard `mc`.

## Onboard deployment with a PS5 DualSense

Follow the [onboard build, safety checks, button map and stock control handoff](onboard/README.md) before launching. PC1 runs `deploy/onboard/pc1_js_forwarder.py` and the EtherCAT HAL. PC2 runs `deploy/onboard/ps5_teleop.py` and the controller via `./deploy/onboard/start_onboard.sh`.

Stop stock `mc` on PC1 and confirm **zero publishers** on `/aima/hal/joint/leg/command` before starting X2Studio. Keep the robot supported during handoff.
