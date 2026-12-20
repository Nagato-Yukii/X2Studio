"""X2 Ultra 31-DoF ArticulationCfg built directly from `robot_specs/x2_ultra_spec.yaml` (v1.3.0).

Motor-armature PD model (DreamWaQ / BeyondMimic 2nd-order):
  - 23 policy joints (12 legs + 3 waist + 6 shoulders + 2 elbows): formula Kp/Kd + 0.9x limits.
  - 6 wrist joints (non-policy): pure damping (Kp=0.0, Kd=1.5), from LeggedSystem.cpp#L733-L734 damping state.
  - 2 head joints (non-policy): pure damping (Kp=0.0, Kd=1.5), from LeggedSystem.cpp#L733-L734 damping state;
    HEAD armature=0.001 is an empirical estimate (NOT provided by AgiBot engineers).
"""

from __future__ import annotations

from isaaclab_isaacsim.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

from x2studio_rl.spec import get_usd_path, load_robot_spec

_SPEC = load_robot_spec()
_USD_PATH = str(get_usd_path(_SPEC))
_NAMES: list[str] = list(_SPEC["joints"]["names"])
_DEFAULT_POS: dict[str, float] = dict(zip(_NAMES, map(float, _SPEC["joints"]["default_dof_pos"])))
_ARMATURE: dict[str, float] = dict(zip(_NAMES, map(float, _SPEC["joints"]["armature"])))
_KP: dict[str, float] = dict(zip(_NAMES, map(float, _SPEC["joints"]["kp"])))
_KD: dict[str, float] = dict(zip(_NAMES, map(float, _SPEC["joints"]["kd"])))
_EFFORT: dict[str, float] = dict(zip(_NAMES, map(float, _SPEC["joints"]["effort_limit"])))
_VELOCITY: dict[str, float] = dict(zip(_NAMES, map(float, _SPEC["joints"]["velocity_limit"])))
_ACTION_SCALE: dict[str, float] = dict(zip(_NAMES, map(float, _SPEC["joints"]["action_scale"])))

FOOT_SOLE_OFFSET_Z: float = float(_SPEC["foot_sole_offset_z"])
DEFAULT_BASE_HEIGHT: float = float(_SPEC["default_base_height"])
SPAWN_BASE_HEIGHT: float = float(_SPEC["spawn_base_height"])
FOOT_COLLISION_SPHERES: tuple[tuple[float, float, float, float], ...] = tuple(
    (float(s[0]), float(s[1]), float(s[2]), float(s[3])) for s in _SPEC["foot_collision_spheres"]
)

# Joint groups (MuJoCo hardware order within each group)
LEG_JOINT_NAMES: tuple[str, ...] = tuple(_NAMES[:12])
WAIST_JOINT_NAMES: tuple[str, ...] = tuple(_NAMES[12:15])
ARM_POLICY_JOINT_NAMES: tuple[str, ...] = (
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
)
WRIST_JOINT_NAMES: tuple[str, ...] = (
    "left_wrist_yaw_joint",
    "left_wrist_pitch_joint",
    "left_wrist_roll_joint",
    "right_wrist_yaw_joint",
    "right_wrist_pitch_joint",
    "right_wrist_roll_joint",
)
HEAD_JOINT_NAMES: tuple[str, ...] = tuple(_NAMES[29:31])

POLICY_JOINT_NAMES: tuple[str, ...] = LEG_JOINT_NAMES + WAIST_JOINT_NAMES + ARM_POLICY_JOINT_NAMES
PASSIVE_JOINT_NAMES: tuple[str, ...] = WRIST_JOINT_NAMES + HEAD_JOINT_NAMES
POLICY_ACTION_SCALES: dict[str, float] = {n: _ACTION_SCALE[n] for n in POLICY_JOINT_NAMES}

# Motor-family splits for exact per-joint reflected rotor inertia (armature)
_PF96_JOINTS: tuple[str, ...] = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "waist_yaw_joint",
)
_PF74_JOINTS: tuple[str, ...] = (
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
)
_PF59_ACTIVE_JOINTS: tuple[str, ...] = (
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
    "waist_pitch_joint",
    "waist_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
)
_WRIST_YAW_DAMPED_JOINTS: tuple[str, ...] = (
    "left_wrist_yaw_joint",
    "right_wrist_yaw_joint",
)
_WRIST_HAND_DAMPED_JOINTS: tuple[str, ...] = (
    "left_wrist_pitch_joint",
    "left_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_roll_joint",
)


def _group_actuator(joint_names: tuple[str, ...]) -> ImplicitActuatorCfg:
    armatures = {_ARMATURE[n] for n in joint_names}
    if len(armatures) != 1:
        raise ValueError(f"Actuator group must share a single armature value, got {armatures} for {joint_names}")
    return ImplicitActuatorCfg(
        joint_names_expr=list(joint_names),
        joint_effort_limit={n: _EFFORT[n] for n in joint_names},
        joint_velocity_limit={n: _VELOCITY[n] for n in joint_names},
        stiffness={n: _KP[n] for n in joint_names},
        damping={n: _KD[n] for n in joint_names},
        armature=next(iter(armatures)),
    )


X2_ULTRA_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=_USD_PATH,
        activate_contact_sensors=True,
        rigid_props=PhysxRigidBodyCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=4,
            ),
            NewtonArticulationCfg(self_collision_enabled=True),
        ],
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, SPAWN_BASE_HEIGHT),
        joint_pos=dict(_DEFAULT_POS),
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "pf96": _group_actuator(_PF96_JOINTS),
        "pf74": _group_actuator(_PF74_JOINTS),
        "pf59_active": _group_actuator(_PF59_ACTIVE_JOINTS),
        # Non-policy wrists: pure damping (Kp=0.0, Kd=1.5) from LeggedSystem.cpp#L733-L734 damping state.
        "wrist_yaw_damped": _group_actuator(_WRIST_YAW_DAMPED_JOINTS),
        "wrist_hand_damped": _group_actuator(_WRIST_HAND_DAMPED_JOINTS),
        # Non-policy head: pure damping (Kp=0.0, Kd=1.5); armature=0.001 is empirical (NOT provided by AgiBot).
        "head_damped": _group_actuator(HEAD_JOINT_NAMES),
    },
)
