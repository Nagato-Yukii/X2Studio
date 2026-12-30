"""X2 Ultra 31-DoF ArticulationCfg built directly from `robot_specs/x2_ultra_spec.yaml` (v1.3.0).

Motor-armature PD model (DreamWaQ / BeyondMimic 2nd-order):
  - 23 policy joints (12 legs + 3 waist + 6 shoulders + 2 elbows): formula Kp/Kd + 0.9x limits.
  - 6 wrist joints (non-policy): pure damping (Kp=0.0, Kd=1.5), from LeggedSystem.cpp#L733-L734 damping state.
  - 2 head joints (non-policy): pure damping (Kp=0.0, Kd=1.5), from LeggedSystem.cpp#L733-L734 damping state;
    HEAD armature=0.001 is an empirical estimate (NOT provided by AgiBot engineers).
"""

from __future__ import annotations

import math
from typing import Any

from isaaclab_isaacsim.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.utils import replace

from x2studio_rl.spec import get_actuator_profile, get_sensor_spec, get_usd_path, load_robot_spec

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

# Explicit foothold reference origin & asymmetric 10-sphere flat-sole geometry.
FOOT_SOLE_REF_XY: tuple[float, float] = (
    float(_SPEC["foot_sole_ref_xy"][0]),
    float(_SPEC["foot_sole_ref_xy"][1]),
)
FOOT_SOLE_REF_LOCAL: tuple[float, float, float] = (
    FOOT_SOLE_REF_XY[0],
    FOOT_SOLE_REF_XY[1],
    -FOOT_SOLE_OFFSET_Z,
)
_FLAT_SOLE_COUNT: int = int(_SPEC["foot_flat_sole_sphere_count"])
FOOT_FLAT_SOLE_SPHERES: tuple[tuple[float, float, float, float], ...] = tuple(
    s for s in FOOT_COLLISION_SPHERES if abs((s[2] - s[3]) + FOOT_SOLE_OFFSET_Z) < 1.0e-4
)
if len(FOOT_FLAT_SOLE_SPHERES) != _FLAT_SOLE_COUNT:
    raise ValueError(
        f"Expected {_FLAT_SOLE_COUNT} coplanar flat-sole spheres at bottom z=-{FOOT_SOLE_OFFSET_Z}, "
        f"found {len(FOOT_FLAT_SOLE_SPHERES)}"
    )
# Exact asymmetric 10 coplanar flat-sole sphere offsets (sphere_xy - FOOT_SOLE_REF_XY).
FOOT_FLAT_SOLE_OFFSETS_XY: tuple[tuple[float, float], ...] = tuple(
    (round(s[0] - FOOT_SOLE_REF_XY[0], 6), round(s[1] - FOOT_SOLE_REF_XY[1], 6))
    for s in FOOT_FLAT_SOLE_SPHERES
)
# Forward toe-tip sphere offset relative to FOOT_SOLE_REF_XY for stair-riser / cliff edge risk.
_FORWARD_TOE_SPHERE = max(FOOT_COLLISION_SPHERES, key=lambda s: s[0])
FOOT_FORWARD_TOE_OFFSET_XY: tuple[float, float] = (
    round(_FORWARD_TOE_SPHERE[0] - FOOT_SOLE_REF_XY[0], 6),
    round(_FORWARD_TOE_SPHERE[1] - FOOT_SOLE_REF_XY[1], 6),
)


def _normalize_quat_xyzw(q: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    n = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    if n < 1.0e-8:
        raise ValueError(f"Degenerate quaternion: {q}")
    return (q[0] / n, q[1] / n, q[2] / n, q[3] / n)


def _quat_mul_xyzw(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> tuple[float, float, float, float]:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return _normalize_quat_xyzw(
        (
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        )
    )


# Nominal head RGB-D mount & optical conventions (single source of truth from YAML).
RGBD_HEAD_FRONT_SPEC: dict[str, Any] = get_sensor_spec("rgbd_head_front", _SPEC)
RGBD_HEAD_FRONT_POS_IN_HEAD: tuple[float, float, float] = tuple(float(v) for v in RGBD_HEAD_FRONT_SPEC["cam_pos"])
_SITE_QUAT_WXYZ = tuple(float(v) for v in RGBD_HEAD_FRONT_SPEC["site_quat_wxyz_usd"])
# Explicit USD scalar-first (w, x, y, z) -> Isaac Lab / Warp (x, y, z, w) conversion.
RGBD_HEAD_FRONT_SITE_QUAT_XYZW_IN_HEAD: tuple[float, float, float, float] = _normalize_quat_xyzw(
    (_SITE_QUAT_WXYZ[1], _SITE_QUAT_WXYZ[2], _SITE_QUAT_WXYZ[3], _SITE_QUAT_WXYZ[0])
)
_OPTICAL_ROT_XYZW = _normalize_quat_xyzw(tuple(float(v) for v in RGBD_HEAD_FRONT_SPEC["optical_rot_xyzw"]))
# Upright ROS optical frame (+X right, +Y down, +Z forward/down 40 deg) in head_pitch_link frame.
RGBD_HEAD_FRONT_ROS_QUAT_XYZW_IN_HEAD: tuple[float, float, float, float] = _quat_mul_xyzw(
    RGBD_HEAD_FRONT_SITE_QUAT_XYZW_IN_HEAD, _OPTICAL_ROT_XYZW
)

# Additive perceptive-head PD profile (limits and armature remain canonical from joints.*).
PERCEPTIVE_HEAD_PROFILE: dict[str, dict[str, float]] = get_actuator_profile("perceptive_head", _SPEC)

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


def _group_actuator(
    joint_names: tuple[str, ...],
    *,
    kp_overrides: dict[str, float] | None = None,
    kd_overrides: dict[str, float] | None = None,
) -> ImplicitActuatorCfg:
    armatures = {_ARMATURE[n] for n in joint_names}
    if len(armatures) != 1:
        raise ValueError(f"Actuator group must share a single armature value, got {armatures} for {joint_names}")
    stiffness = {n: (_KP[n] if kp_overrides is None or n not in kp_overrides else kp_overrides[n]) for n in joint_names}
    damping = {n: (_KD[n] if kd_overrides is None or n not in kd_overrides else kd_overrides[n]) for n in joint_names}
    return ImplicitActuatorCfg(
        joint_names_expr=list(joint_names),
        joint_effort_limit={n: _EFFORT[n] for n in joint_names},
        joint_velocity_limit={n: _VELOCITY[n] for n in joint_names},
        stiffness=stiffness,
        damping=damping,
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

# Perceptive locomotion variant: identical 23 policy joints + 6 damped wrists + PD-held head from
# actuator_profiles.perceptive_head (Kp_yaw=8.0/Kd_yaw=0.5, Kp_pitch=6.0/Kd_pitch=0.4, limits 2.34/0.54 Nm).
X2_ULTRA_PERCEPTIVE_CFG = replace(
    X2_ULTRA_CFG,
    actuators={
        "pf96": _group_actuator(_PF96_JOINTS),
        "pf74": _group_actuator(_PF74_JOINTS),
        "pf59_active": _group_actuator(_PF59_ACTIVE_JOINTS),
        "wrist_yaw_damped": _group_actuator(_WRIST_YAW_DAMPED_JOINTS),
        "wrist_hand_damped": _group_actuator(_WRIST_HAND_DAMPED_JOINTS),
        "head_perceptive": _group_actuator(
            HEAD_JOINT_NAMES,
            kp_overrides={n: PERCEPTIVE_HEAD_PROFILE[n]["kp"] for n in HEAD_JOINT_NAMES},
            kd_overrides={n: PERCEPTIVE_HEAD_PROFILE[n]["kd"] for n in HEAD_JOINT_NAMES},
        ),
    },
)

# DUET controls the lower body with residual actions. The remaining real joints
# follow external targets. MDP2 resolves both selections in articulation order.
DUET_RL_JOINT_NAMES = LEG_JOINT_NAMES + ("waist_roll_joint",)
DUET_OBS_JOINT_NAMES = tuple(name for name in _NAMES if name != "head_pitch_joint")
DUET_UPPER_JOINT_NAMES = tuple(name for name in DUET_OBS_JOINT_NAMES if name not in DUET_RL_JOINT_NAMES)
DUET_ACTION_SCALES = {name: _ACTION_SCALE[name] for name in DUET_RL_JOINT_NAMES}
_DUET_PROFILE = get_actuator_profile("duet_upper_body", _SPEC)


def _duet_actuator(names: tuple[str, ...]) -> ImplicitActuatorCfg:
    return _group_actuator(
        names,
        kp_overrides={name: _DUET_PROFILE[name]["kp"] for name in names if name in _DUET_PROFILE},
        kd_overrides={name: _DUET_PROFILE[name]["kd"] for name in names if name in _DUET_PROFILE},
    )


X2_ULTRA_DUET_CFG = replace(
    X2_ULTRA_CFG,
    actuators={
        "pf96": _duet_actuator(_PF96_JOINTS),
        "pf74": _duet_actuator(_PF74_JOINTS),
        "pf59_active": _duet_actuator(_PF59_ACTIVE_JOINTS),
        "wrist_yaw": _duet_actuator(_WRIST_YAW_DAMPED_JOINTS),
        "wrist_hand": _duet_actuator(_WRIST_HAND_DAMPED_JOINTS),
        "head": _duet_actuator(HEAD_JOINT_NAMES),
    },
)
