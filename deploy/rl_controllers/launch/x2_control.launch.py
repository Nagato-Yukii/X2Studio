import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.logging import get_logger
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _default_repo_root() -> Path:
    if os.environ.get("X2STUDIO_ROOT"):
        return Path(os.environ["X2STUDIO_ROOT"]).resolve()
    # Walk up from install/rl_controllers/share/rl_controllers/launch/x2_control.launch.py
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "models").is_dir() and (parent / "deploy").is_dir():
            return parent
    return Path.cwd()


def launch_setup(context, *args, **kwargs):
    repo_root = _default_repo_root()
    urdf_path = Path(LaunchConfiguration("urdf_path").perform(context) or (repo_root / "deploy" / "urdf" / "x2_ultra.urdf"))
    if not urdf_path.is_file():
        raise FileNotFoundError(f"URDF file not found: {urdf_path}")
    robot_description = {"robot_description": urdf_path.read_text(encoding="utf-8")}

    rl_pkg_dir = Path(get_package_share_directory("rl_controllers"))
    config_name = LaunchConfiguration("controllers_config").perform(context)
    if not config_name.endswith(".yaml"):
        config_name += ".yaml"
    config_path = Path(config_name) if os.path.isabs(config_name) else (rl_pkg_dir / "config" / config_name)
    controllers_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    cm_params = controllers_cfg.setdefault("controller_manager", {}).setdefault("ros__parameters", {})
    ctrl_params = controllers_cfg.setdefault("rl_controllers", {}).setdefault("ros__parameters", {})
    stand_cfg = ctrl_params.setdefault("StandCfg", {})
    walk_cfg = ctrl_params.setdefault("WalkCfg", {})
    dreamwaq_cfg = ctrl_params.setdefault("DreamWaQCfg", {})
    duet_cfg = ctrl_params.setdefault("DuetCfg", {})

    safety_cfg = ctrl_params.setdefault("SafetyCfg", {})

    use_joy = LaunchConfiguration("use_joy_teleop").perform(context).lower() == "true"
    joy_mode = LaunchConfiguration("joy_mode").perform(context).strip().lower()
    ps5_profile = LaunchConfiguration("ps5_profile").perform(context).strip().lower()
    if use_joy and joy_mode == "ps5":
        if ps5_profile == "sdl2":
            safety_cfg["joy_deadman_button"] = 9  # PS5 L1 under SDL2 GameController (ros-humble-joy 3.3+)
        elif ps5_profile == "evdev":
            safety_cfg["joy_deadman_button"] = 4  # PS5 L1 under raw Linux hid-playstation evdev
        else:
            raise ValueError(f"Unsupported ps5_profile={ps5_profile!r}; expected 'sdl2' or 'evdev'.")

    update_rate = int(LaunchConfiguration("controller_update_rate").perform(context))
    decimation = int(LaunchConfiguration("policy_decimation").perform(context))
    if update_rate <= 0 or decimation <= 0:
        raise ValueError(f"controller_update_rate ({update_rate}) and policy_decimation ({decimation}) must be > 0.")
    cm_params["update_rate"] = update_rate
    stand_cfg["update_rate"] = update_rate
    walk_cfg["decimation"] = decimation
    dreamwaq_cfg["decimation"] = decimation
    dreamwaq_cfg["control_dt_s"] = float(decimation) / float(update_rate)
    duet_cfg["decimation"] = decimation
    duet_cfg["control_dt_s"] = float(decimation) / float(update_rate)

    policy_path = LaunchConfiguration("policy_path").perform(context)
    if not policy_path and not walk_cfg.get("policy_file"):
        policy_path = str((repo_root / "models" / "walk" / "policy.onnx").resolve())
    if policy_path:
        walk_cfg["policy_file"] = policy_path

    dreamwaq_policy_path = LaunchConfiguration("dreamwaq_policy_path").perform(context)
    if not dreamwaq_policy_path and not dreamwaq_cfg.get("policy_file"):
        dreamwaq_policy_path = str((repo_root / "models" / "dreamwaq" / "policy.onnx").resolve())
    if dreamwaq_policy_path:
        dreamwaq_cfg["policy_file"] = dreamwaq_policy_path

    duet_policy_path = LaunchConfiguration("duet_policy_path").perform(context)
    if not duet_policy_path and not duet_cfg.get("policy_file"):
        duet_policy_path = str((repo_root / "models" / "duet" / "policy.onnx").resolve())
    if duet_policy_path:
        duet_cfg["policy_file"] = duet_policy_path

    ctrl_params["enable_debug_telemetry"] = (
        LaunchConfiguration("enable_debug_telemetry").perform(context).strip().lower() == "true"
    )

    runtime_cfg = tempfile.NamedTemporaryFile(
        mode="w", delete=False, suffix=".yaml", prefix="x2studio_rl_ctrl_", dir="/tmp"
    )
    yaml.safe_dump(controllers_cfg, runtime_cfg, sort_keys=False)
    runtime_cfg.close()

    aimrt_cfg_path = LaunchConfiguration("aimrt_cfg_path").perform(context)
    if not aimrt_cfg_path:
        raise ValueError("aimrt_cfg_path is empty; use start_sim.sh, start_real.sh or start_onboard.sh.")

    use_rt = LaunchConfiguration("use_rt_priority").perform(context).strip().lower() == "true"
    rt_prefix = ""
    if use_rt:
        if shutil.which("chrt") and subprocess.run(
            ["chrt", "-f", "50", "true"], stderr=subprocess.DEVNULL
        ).returncode == 0:
            rt_prefix = "chrt -f 50"
        else:
            get_logger("x2_control").warning("SCHED_FIFO unavailable via chrt. Launching without the RT prefix.")

    control_node = Node(
        package="controller_manager",
        executable="ros2_control_node",
        prefix=rt_prefix,
        parameters=[
            robot_description,
            runtime_cfg.name,
            {"aimrt_cfg_path": aimrt_cfg_path},
        ],
        output="both",
    )

    robot_state_pub_node = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        output="both",
        parameters=[robot_description],
    )

    joint_state_broadcaster_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=["joint_state_broadcaster", "--controller-manager", "controller_manager"],
    )

    robot_controller_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=["rl_controllers", "--controller-manager", "controller_manager"],
    )

    delay_controller = RegisterEventHandler(
        event_handler=OnProcessExit(
            target_action=joint_state_broadcaster_spawner,
            on_exit=[robot_controller_spawner],
        )
    )

    nodes = [
        control_node,
        robot_state_pub_node,
        joint_state_broadcaster_spawner,
        delay_controller,
    ]

    if use_joy:
        launch_joy = LaunchConfiguration("launch_joy_node").perform(context).strip().lower() == "true"
        # An external /joy publisher replaces both the local driver and the UDP receiver.
        joy_source = LaunchConfiguration("joy_source").perform(context).strip().lower() if launch_joy else "local"
        if joy_source not in ("local", "udp") or (joy_source == "udp" and joy_mode != "ps5"):
            raise ValueError("joy_source must be 'local' or, for PS5 only, 'udp'.")
        if launch_joy and joy_source == "local":
            joy_exec = "game_controller_node" if joy_mode == "ps5" and ps5_profile == "sdl2" else "joy_node"
            nodes.append(Node(package="joy", executable=joy_exec, name=joy_exec, parameters=[{"autorepeat_rate": 20.0}]))
        if joy_mode == "ps5":
            script = repo_root / "deploy" / "onboard" / "ps5_teleop.py"
            if not script.is_file():
                raise FileNotFoundError(f"PS5 teleop script not found: {script}")
            cmd = ["python3", str(script), "--profile", ps5_profile, "--source", joy_source]
            if joy_source == "udp":
                cmd.extend(["--udp-port", LaunchConfiguration("udp_joy_port").perform(context)])
            nodes.append(ExecuteProcess(cmd=cmd, output="screen"))
        elif joy_mode == "xbox":
            joy_yaml = str(rl_pkg_dir / "config" / "joy.yaml")
            nodes.append(Node(package="joy_teleop", executable="joy_teleop", parameters=[joy_yaml]))
        else:
            raise ValueError(f"Unsupported joy_mode={joy_mode!r}; expected 'ps5' or 'xbox'.")

    return nodes


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "controllers_config",
                default_value="x2_walk",
                description="Controller YAML name under rl_controllers/config/ (or absolute path).",
            ),
            DeclareLaunchArgument(
                "policy_path",
                default_value="",
                description="Override Walk ONNX policy path (defaults to <X2Studio>/models/walk/policy.onnx).",
            ),
            DeclareLaunchArgument(
                "dreamwaq_policy_path",
                default_value="",
                description="Override DreamWaQ ONNX policy path (defaults to <X2Studio>/models/dreamwaq/policy.onnx).",
            ),
            DeclareLaunchArgument(
                "duet_policy_path",
                default_value="",
                description="Override DUET ONNX policy path (defaults to <X2Studio>/models/duet/policy.onnx).",
            ),
            DeclareLaunchArgument(
                "urdf_path",
                default_value="",
                description="Override URDF path (defaults to <X2Studio>/deploy/urdf/x2_ultra.urdf).",
            ),
            DeclareLaunchArgument(
                "aimrt_cfg_path",
                default_value=os.environ.get("AIMRT_CFG_PATH", ""),
                description="AimRT ROS 2 channel config YAML (set automatically by start_sim.sh / start_real.sh).",
            ),
            DeclareLaunchArgument(
                "controller_update_rate",
                default_value="500",
                description="ros2_control manager update frequency [Hz].",
            ),
            DeclareLaunchArgument(
                "policy_decimation",
                default_value="10",
                description="Policy inference decimation (500 Hz / 10 = 50 Hz).",
            ),
            DeclareLaunchArgument(
                "use_joy_teleop",
                default_value="false",
                description="Enable physical gamepad teleop (PS5 DualSense or Xbox).",
            ),
            DeclareLaunchArgument(
                "joy_mode",
                default_value="xbox",
                description="Gamepad mapping mode when use_joy_teleop:=true ('xbox' default for legacy compatibility, or 'ps5').",
            ),
            DeclareLaunchArgument(
                "ps5_profile",
                default_value="sdl2",
                description="PS5 /joy mapping profile when joy_mode:=ps5 ('sdl2' for ros-humble-joy 3.3+ or 'evdev').",
            ),
            DeclareLaunchArgument(
                "launch_joy_node",
                default_value="true",
                description="Start the local driver or PS5 UDP receiver. Set false to consume an existing /joy.",
            ),
            DeclareLaunchArgument(
                "joy_source",
                default_value="local",
                description="Use 'local' for /dev/input or 'udp' for PS5 via pc1_js_forwarder.py.",
            ),
            DeclareLaunchArgument(
                "udp_joy_port",
                default_value="19855",
                description="PS5 teleop listening port when joy_source:=udp.",
            ),
            DeclareLaunchArgument(
                "enable_debug_telemetry",
                default_value="true",
                description="Publish 500 Hz data_analysis/* debug topics (set false onboard to save CPU/DDS).",
            ),
            DeclareLaunchArgument(
                "use_rt_priority",
                default_value="false",
                description="Launch ros2_control_node under SCHED_FIFO chrt -f 50 when permitted.",
            ),
            OpaqueFunction(function=launch_setup),
        ]
    )
