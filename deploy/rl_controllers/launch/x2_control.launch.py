import os
import tempfile
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessExit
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

    runtime_cfg = tempfile.NamedTemporaryFile(
        mode="w", delete=False, suffix=".yaml", prefix="x2studio_rl_ctrl_", dir="/tmp"
    )
    yaml.safe_dump(controllers_cfg, runtime_cfg, sort_keys=False)
    runtime_cfg.close()

    aimrt_cfg_path = LaunchConfiguration("aimrt_cfg_path").perform(context)
    if not aimrt_cfg_path:
        raise ValueError("aimrt_cfg_path is empty; launch via deploy/scripts/start_sim.sh or start_real.sh.")

    control_node = Node(
        package="controller_manager",
        executable="ros2_control_node",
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

    if LaunchConfiguration("use_joy_teleop").perform(context).lower() == "true":
        joy_yaml = str(rl_pkg_dir / "config" / "joy.yaml")
        nodes.extend(
            [
                Node(package="joy", executable="joy_node", name="joy_node", parameters=[{"autorepeat_rate": 20.0}]),
                Node(package="joy_teleop", executable="joy_teleop", parameters=[joy_yaml]),
            ]
        )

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
                description="Launch joy + joy_teleop nodes for a physical USB gamepad.",
            ),
            OpaqueFunction(function=launch_setup),
        ]
    )
