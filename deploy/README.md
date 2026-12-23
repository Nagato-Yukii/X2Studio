# X2Studio ROS 2 Test Deployment (`deploy/`)

Minimal `ros2_control` test deployment stack for **AgiBot X2 Ultra (31-DoF)**. Both MuJoCo Sim2Sim and real-robot testing communicate over the exact same `aimdk_msgs` ROS 2 topics, so the controller (`legged/X2Controller`) is completely agnostic to whether it is connected to simulation or hardware.

```text
joy_interface.py (/cmd_vel, FSM)
        │
        ▼
rl_controllers (legged/X2Controller: 5-state FSM + WalkState @ 50 Hz ONNX)
        │
        ▼
legged_system (31-DoF ros2_control hardware interface @ 500 Hz, AimRT ROS 2)
        │
        ├──► AimRT MuJoCo Simulator (Sim2Sim)
        └──► AgiBot X2 Ultra Real Robot (10.0.1.2 <-> 10.0.1.40)
```

## External Prerequisites

Keep large SDKs and simulators external to this repository:

1. **Ubuntu 22.04 + ROS 2 Humble** (`ros-humble-ros2-control`, `ros-humble-ros2-controllers`, `ros-humble-robot-state-publisher`) and **CMake `>= 3.24`**.
2. **AimDK (`aimdk_msgs` v1.1.0)**: Download from the official [AgiBot AimDK Portal](https://x2-aimdk.agibot.com/), build it with `colcon build`, and expose its install directory:
   ```bash
   export AIMDK_INSTALL_DIR=/path/to/aimdk_v1.1.0/install
   ```
   *(If placed at `../aimdk_v1.1.0/install` next to `X2Studio`, `deploy/env.sh` detects it automatically.)*
3. **ONNX Runtime (`1.19.2`) & AimRT (`v1.4.0`)**: Automatically downloaded during CMake configure from official GitHub releases ([Microsoft ONNX Runtime](https://github.com/microsoft/onnxruntime/releases/tag/v1.19.2), [AimRT](https://github.com/AimRT/AimRT/releases/tag/v1.4.0)). For offline builds, set `ONNXRUNTIME_ROOT` and/or `AIMRT_LOCAL_SOURCE`.
4. **MuJoCo Simulator (Sim2Sim only, optional for real robot)**: Obtain AgiBot's official AimRT MuJoCo simulator for X2 Ultra from the [AgiBot AimDK Portal](https://x2-aimdk.agibot.com/) (companion open-source assets: [`AgibotTech/agibot_x2_urdf`](https://github.com/AgibotTech/agibot_x2_urdf), [`AgibotTech/x2_rl_deploy`](https://github.com/AgibotTech/x2_rl_deploy)).

## Build

```bash
export AIMDK_INSTALL_DIR=/path/to/aimdk_v1.1.0/install
source ./deploy/env.sh
cd deploy
PYTHONNOUSERSITE=1 colcon build
```

## Sim2Sim Testing (with External AimRT MuJoCo Simulator)

```bash
# Terminal 1: launch your external AimRT MuJoCo simulator for X2 Ultra
# Terminal 2: launch X2Studio controller (loads models/walk/policy.onnx by default)
./deploy/scripts/start_sim.sh

# Optional: test an alternate checkpoint without copying files
./deploy/scripts/start_sim.sh policy_path:=/path/to/custom_policy.onnx

# Terminal 3: launch GUI teleop (or publish /cmd_vel directly)
source ./deploy/env.sh
python3 ./deploy/scripts/joy_interface.py
```

FSM sequence: **`Start / Stop Control`** (`DEFAULT -> LIE`) -> **`Mode Switch`** (`LIE -> STAND`) -> **`Enter Walk Mode`** (`STAND -> WALK`) -> **`Position Control`** (`WALK -> STAND`).

## Real Robot Testing (Off-board, Tethered Safety Harness Required)

1. Connect Ethernet (`10.0.1.2/24` on host, `10.0.1.40` on X2 Ultra) and stop onboard `mc` via `ssh agi@10.0.1.40 "aima em stop-app mc"`.
2. Launch controller & GUI:
   ```bash
   ./deploy/scripts/start_real.sh
   ```
   ```bash
   source ./deploy/env.sh
   export ROS_LOCALHOST_ONLY=0
   export FASTRTPS_DEFAULT_PROFILES_FILE="$X2STUDIO_ROOT/deploy/ros_dds_configuration.xml"
   python3 ./deploy/scripts/joy_interface.py
   ```
3. Before exiting on the ground, always return to **`STAND`** (`Position Control`) -> hoist off ground -> **`DEFAULT`** (`Start / Stop Control`) -> restore onboard `mc`.
