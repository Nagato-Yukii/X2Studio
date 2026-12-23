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

    update_rate = int(LaunchConfiguration("controller_update_rate").perform(context))
    decimation = int(LaunchConfiguration("policy_decimation").perform(context))
    cm_params["update_rate"] = update_rate
    stand_cfg["update_rate"] = update_rate
    walk_cfg["decimation"] = decimation

    policy_path = LaunchConfiguration("policy_path").perform(context)
    if not policy_path:
        policy_path = str((repo_root / "models" / "walk" / "policy.onnx").resolve())
    walk_cfg["policy_file"] = policy_path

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
            {"state_align_delay_ms": float(LaunchConfiguration("state_align_delay_ms").perform(context))},
            {"state_buffer_capacity": int(LaunchConfiguration("state_buffer_capacity").perform(context))},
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
            DeclareLaunchArgument("controllers_config", default_value="x2_walk"),
            DeclareLaunchArgument("policy_path", default_value=""),
            DeclareLaunchArgument("urdf_path", default_value=""),
            DeclareLaunchArgument("aimrt_cfg_path", default_value=os.environ.get("AIMRT_CFG_PATH", "")),
            DeclareLaunchArgument("controller_update_rate", default_value="500"),
            DeclareLaunchArgument("policy_decimation", default_value="10"),
            DeclareLaunchArgument("state_align_delay_ms", default_value="2.0"),
            DeclareLaunchArgument("state_buffer_capacity", default_value="512"),
            DeclareLaunchArgument("use_joy_teleop", default_value="false"),
            OpaqueFunction(function=launch_setup),
        ]
    )
