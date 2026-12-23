"""MDP2 omnidirectional + hand-guided compliance walking task for AgiBot X2 Ultra (`X2-Walk-v0`).

Hardware spec (from ``robot_specs/x2_ultra_spec.yaml`` v1.3.0):
  - 23 policy joints: legs (12) + waist (3) + shoulders (6) + elbows (2)
  - 8 non-policy passive joints (6 wrists + 2 head): pure damping (Kp=0.0, Kd=1.5)
  - Flat-foot default posture: hip_pitch=-0.25, knee=+0.45, ankle_pitch=-0.20 (R22=1.0)
  - Effort & velocity limits: 0.9x official URDF/manual values (soft vel reward + hard URDF termination)
  - PD & action_scale: 2nd-order armature formula (fn=10 Hz, zeta=2.0, 0.25*tau_0.9/Kp)

Multi-task formulation:
  - Deterministic world split: 70% velocity-command walking (``task_id=0``) / 30% zero-cmd
    hand-guided compliance (``task_id=1``).
  - Actor receives a unified 390-dim ``policy`` observation (no task ID, no force sensor;
    ``velocity_commands = [0, 0, 0]`` on hand-pull worlds).
  - Sustained world-frame forces on ``left_wrist_roll_link`` / ``right_wrist_roll_link`` via
    Newton ``permanent_wrench_composer`` with smooth 0.24 s ramps (100% CUDA-graph capturable).
  - Planar translation + sagittally symmetric eccentric-torque yaw admittance maps hand force
    into ``effective_target_velocity = [vx_eff, vy_eff, wz_eff]``.
"""

from __future__ import annotations

from dataclasses import replace as dc_replace

from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnvCfg
from isaaclab_experimental.mdp2 import mdp as core_mdp
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg, NewtonShapeCfg
from isaaclab_ov.physics import OvPhysxCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass, replace
from isaaclab_tasks.utils import PresetCfg

from x2studio_rl.assets import (
    DEFAULT_BASE_HEIGHT,
    PASSIVE_JOINT_NAMES,
    POLICY_ACTION_SCALES,
    POLICY_JOINT_NAMES,
    X2_ULTRA_CFG,
)
from x2studio_rl.mdp import hand_guide as hg_mdp
from x2studio_rl.mdp import terms as x2_mdp

SIM_DT = 0.002
DECIMATION = 10  # 500 Hz physics / 10 = 50 Hz policy
HISTORY_LEN = 5

# Ground friction = 0.1 intentionally: Newton MJWarp resolves equal-priority contacts with
# mu_contact = max(mu_robot, mu_ground), so setting ground friction to 0.1 ensures the robot's
# randomized friction in [0.3, 1.2] is always the effective contact friction.
GROUND_MATERIAL = sim_utils.PhysxRigidBodyMaterialCfg(
    friction_combine_mode="multiply",
    restitution_combine_mode="multiply",
    static_friction=0.1,
    dynamic_friction=0.1,
)

# ---------------------------------------------------------------------------
# MDP2 symbolic entity / subset handles
# ---------------------------------------------------------------------------
robot = mdp2.Entity("robot")
contact_forces = mdp2.Entity("contact_forces")
scene = mdp2.Entity("scene")

all_bodies = robot.bodies(".*")
policy_joints = robot.joints(*POLICY_JOINT_NAMES)
passive_joints = robot.joints(*PASSIVE_JOINT_NAMES)
hip_roll_yaw_joints = robot.joints(".*_hip_roll_joint", ".*_hip_yaw_joint")
waist_pr_joints = robot.joints("waist_pitch_joint", "waist_roll_joint")
waist_yaw_joint = robot.joints("waist_yaw_joint")
left_shoulder_pitch_joint = robot.joints("left_shoulder_pitch_joint")
right_shoulder_pitch_joint = robot.joints("right_shoulder_pitch_joint")
left_arm_other_joints = robot.joints("left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint")
right_arm_other_joints = robot.joints("right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint")
torso_body = robot.bodies("torso_link")
foot_bodies = robot.bodies(".*_ankle_roll_link")
foot_sensors = contact_forces.bodies(".*_ankle_roll_link")
illegal_contact_sensors = contact_forces.bodies("(?!.*ankle_roll.*).*")
base_contact_sensors = contact_forces.bodies("pelvis", "torso_link")


@configclass
class X2WalkSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        physics_material=GROUND_MATERIAL,
    )
    robot: ArticulationCfg = replace(X2_ULTRA_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/.*",
        filter_shape_prim_expr=["/World/ground/.*"],
        history_length=DECIMATION,
        force_threshold=1.0,
        track_air_time=True,
        update_period=SIM_DT,
    )
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(intensity=750.0),
    )


@configclass
class X2WalkPhysicsCfg(PresetCfg):
    ovphysx: OvPhysxCfg = OvPhysxCfg(gpu_max_rigid_patch_count=10 * 2**15)
    newton_mjwarp: NewtonCfg = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            njmax=192,
            nconmax=64,
            integrator="implicitfast",
            use_mujoco_contacts=False,
        ),
        collision_cfg=NewtonCollisionPipelineCfg(max_triangle_pairs=2_500_000),
        num_substeps=1,
        default_shape_cfg=NewtonShapeCfg(ke=160000.0, kd=1100.0),
    )
    default: NewtonCfg = newton_mjwarp


_VEL_LIMIT_RANGES = {
    "limit_lin_vel_x": (-0.8, 1.0),
    "limit_lin_vel_y": (-0.5, 0.5),
    "limit_ang_vel_z": (-1.0, 1.0),
}
_FULL_VEL_BOUNDS = {
    "initial_lin_vel_x": _VEL_LIMIT_RANGES["limit_lin_vel_x"],
    "initial_lin_vel_y": _VEL_LIMIT_RANGES["limit_lin_vel_y"],
    "initial_ang_vel_z": _VEL_LIMIT_RANGES["limit_ang_vel_z"],
    **_VEL_LIMIT_RANGES,
}

_VEL_DEADZONE = 0.1
_ZERO_CMD_MIN_SPEED = 0.3
_CMD_ACTIVE_THRESHOLD = 0.05

_EFFECTIVE_VEL_INPUTS = {
    "command": mdp2.quantities.effective_target_velocity,
    "root_link_pose_w": robot.root_link_pose_w,
    "root_com_vel_w": robot.root_com_vel_w,
}

_STEPPING_INPUTS = {
    "root_link_pose_w": robot.root_link_pose_w,
    "root_com_vel_w": robot.root_com_vel_w,
    "command": mdp2.quantities.effective_target_velocity,
    "lin_delta": mdp2.term_state("commands.base_velocity", "lin_delta"),
    "ang_delta": mdp2.term_state("commands.base_velocity", "ang_delta"),
}
_STEPPING_PARAMS = {
    **_FULL_VEL_BOUNDS,
    "min_lin_speed": _VEL_DEADZONE,
    "min_ang_speed": _VEL_DEADZONE,
    "zero_cmd_min_lin_speed": _ZERO_CMD_MIN_SPEED,
    "zero_cmd_min_ang_speed": _ZERO_CMD_MIN_SPEED,
    "cmd_lin_threshold": _CMD_ACTIVE_THRESHOLD,
    "cmd_ang_threshold": _CMD_ACTIVE_THRESHOLD,
}

# Policy observations: 78 * 5 = 390 dims (term-stacked; no head, no wrists, no task ID, no force sensor)
_POLICY_TERMS: dict[str, mdp2.Observation] = {
    "base_ang_vel": mdp2.Observation(
        core_mdp.base_ang_vel,
        inputs={"root_link_pose_w": robot.root_link_pose_w, "root_com_vel_w": robot.root_com_vel_w},
        scale=0.2,
        noise=mdp2.UniformNoise(-0.2, 0.2),
        history_length=HISTORY_LEN,
    ),
    "projected_gravity": mdp2.Observation(
        core_mdp.projected_gravity,
        inputs={"root_link_pose_w": robot.root_link_pose_w, "gravity_w": scene.gravity_w},
        noise=mdp2.UniformNoise(-0.05, 0.05),
        history_length=HISTORY_LEN,
    ),
    "velocity_commands": mdp2.Observation(
        hg_mdp.masked_actor_velocity_command,
        inputs={
            "base_velocity": mdp2.commands.base_velocity,
            "task_id": mdp2.commands.task_split,
        },
        history_length=HISTORY_LEN,
    ),
    "joint_pos_rel": mdp2.Observation(
        core_mdp.joint_pos_rel,
        inputs={
            "joint_pos": robot.joint_pos,
            "default_joint_pos": robot.default_joint_pos,
            "joint_ids": policy_joints,
        },
        noise=mdp2.UniformNoise(-0.01, 0.01),
        history_length=HISTORY_LEN,
    ),
    "joint_vel_rel": mdp2.Observation(
        core_mdp.joint_vel_rel,
        inputs={
            "joint_vel": robot.joint_vel,
            "default_joint_vel": robot.default_joint_vel,
            "joint_ids": policy_joints,
        },
        scale=0.05,
        noise=mdp2.UniformNoise(-1.5, 1.5),
        history_length=HISTORY_LEN,
    ),
    "last_action": mdp2.Observation(
        core_mdp.last_action,
        inputs={"actions": mdp2.last_action},
        history_length=HISTORY_LEN,
    ),
}

# Base critic observations: noise-free + privileged base_lin_vel + feet_height (83 * 5 = 415 dims)
_CRITIC_TERMS: dict[str, mdp2.Observation] = {
    "base_lin_vel": mdp2.Observation(
        core_mdp.base_lin_vel,
        inputs={"root_link_pose_w": robot.root_link_pose_w, "root_com_vel_w": robot.root_com_vel_w},
        scale=2.0,
        history_length=HISTORY_LEN,
    ),
    **{name: dc_replace(term, noise=None) for name, term in _POLICY_TERMS.items()},
    "feet_height": mdp2.Observation(
        x2_mdp.feet_height,
        inputs={"body_link_pose_w": robot.body_link_pose_w, "body_ids": foot_bodies},
        history_length=HISTORY_LEN,
    ),
}

# Privileged hand-pull features appended to critic_pull only (11 dims)
_HAND_PULL_PRIV_TERMS: dict[str, mdp2.Observation] = {
    "hand_pull_priv": mdp2.Observation(
        hg_mdp.hand_pull_priv_obs,
        inputs={"hand_pull": mdp2.commands.hand_pull, "task_id": mdp2.commands.task_split},
        params={"force_scale": 35.0},
    ),
}

# Routing + aux-loss metadata (4 dims: [task_id, vx_target, vy_target, wz_target]), read directly from commands
_TASK_META_TERMS: dict[str, mdp2.Observation] = {
    "task_meta": mdp2.Observation(
        hg_mdp.task_meta_obs,
        inputs={
            "task_id": mdp2.commands.task_split,
            "base_velocity": mdp2.commands.base_velocity,
            "hand_pull": mdp2.commands.hand_pull,
        },
    ),
}

TASK = mdp2.TaskCfg(
    actions={
        "joint_pos": mdp2.DirectAction(
            target=robot.joint_pos_target,
            subset=policy_joints,
            scale={f"^{name}$": val for name, val in POLICY_ACTION_SCALES.items()},
            offset=robot.default_joint_pos,
            rate=mdp2.ActionRate.CONTROL,
        ),
    },
    commands={
        "task_split": mdp2.Command(
            hg_mdp.task_split_command,
            resampling_time_range=(1.0e9, 1.0e9),
            params={"rel_pull_envs": 0.30},
        ),
        "standing_env": mdp2.Command(
            hg_mdp.cmd_walk_standing_env_command,
            inputs={"task_id": mdp2.commands.task_split},
            resampling_time_range=(1.0e9, 1.0e9),
            params={"rel_standing_envs": 0.10},
        ),
        "base_velocity": mdp2.Command(
            x2_mdp.curriculum_velocity_command,
            inputs={
                "standing_env": mdp2.commands.standing_env,
                "reset_flag": mdp2.term_state("events.mark_episode_reset", "flag"),
                "root_link_pose_w": robot.root_link_pose_w,
                "root_com_vel_w": robot.root_com_vel_w,
            },
            resampling_time_range=(6.0, 8.0),
            params={
                **_FULL_VEL_BOUNDS,
                "deadzone": _VEL_DEADZONE,
                "max_episode_steps": 1000.0,
                "lin_promote_threshold": 0.72,
                "ang_promote_threshold": 0.52,
                "baseline_margin": 0.05,
                "delta_step": 0.1,
                "max_lin_delta": 0.0,
                "max_ang_delta": 0.0,
                "lin_std": 0.35,
                "ang_std": 0.40,
            },
        ),
        "hand_pull": mdp2.Command(
            hg_mdp.hand_pull_force_command,
            inputs={
                "asset": robot,
                "task_id": mdp2.commands.task_split,
                "reset_flag": mdp2.term_state("events.mark_episode_reset", "flag"),
                "root_link_pose_w": robot.root_link_pose_w,
                "body_link_pose_w": robot.body_link_pose_w,
            },
            resampling_time_range=(3.0, 6.0),
        ),
    },
    quantities={
        "effective_target_velocity": mdp2.Quantity(
            hg_mdp.effective_target_velocity,
            inputs={
                "base_velocity": mdp2.commands.base_velocity,
                "hand_pull": mdp2.commands.hand_pull,
                "task_id": mdp2.commands.task_split,
            },
        ),
        "ground_force_history": mdp2.Quantity(
            x2_mdp.ground_force_history,
            inputs={"body_ids": foot_bodies, "sensor_ids": foot_sensors},
            params={"history_length": DECIMATION},
        ),
        "lin_vel_xy_error": mdp2.Quantity(x2_mdp.lin_vel_xy_yaw_error, inputs=_EFFECTIVE_VEL_INPUTS),
        "ang_vel_z_error": mdp2.Quantity(
            x2_mdp.ang_vel_z_world_error,
            inputs={
                "command": mdp2.quantities.effective_target_velocity,
                "root_com_vel_w": robot.root_com_vel_w,
            },
        ),
        "vel_xy_rmse": mdp2.Quantity(
            x2_mdp.episode_rms,
            inputs={"value": mdp2.quantities.lin_vel_xy_error},
            record="Metrics/effective_velocity/vel_xy_rmse",
        ),
        "vel_yaw_rmse": mdp2.Quantity(
            x2_mdp.episode_rms,
            inputs={"value": mdp2.quantities.ang_vel_z_error},
            record="Metrics/effective_velocity/vel_yaw_rmse",
        ),
        "hand_pull_force_norm": mdp2.Quantity(
            hg_mdp.hand_pull_force_norm,
            inputs={"hand_pull": mdp2.commands.hand_pull},
            record="Metrics/hand_pull/force_norm",
        ),
        "success_rate": mdp2.Quantity(
            x2_mdp.success_survived,
            inputs={
                "first": mdp2.quantities.vel_xy_rmse,
                "second": mdp2.quantities.vel_yaw_rmse,
                "time_out": mdp2.time_out,
            },
            params={"first_max": 0.35, "second_max": 0.35},
            record=True,
        ),
        "joint_vel_ratio": mdp2.Quantity(
            x2_mdp.max_joint_vel_ratio,
            inputs={
                "joint_vel": robot.joint_vel,
                "soft_joint_vel_limits": robot.soft_joint_vel_limits,
                "joint_ids": policy_joints,
            },
        ),
        "max_joint_vel_ratio": mdp2.Quantity(
            x2_mdp.episode_max,
            inputs={"value": mdp2.quantities.joint_vel_ratio},
            record="Metrics/max_joint_vel_ratio",
        ),
    },
    observations={
        "policy": mdp2.ObservationGroup(terms=_POLICY_TERMS, concatenate=True, history_by_step=False),
        "critic": mdp2.ObservationGroup(terms=_CRITIC_TERMS, concatenate=True, history_by_step=False),
        "hand_pull_priv": mdp2.ObservationGroup(terms=_HAND_PULL_PRIV_TERMS, concatenate=True, history_by_step=False),
        "task_meta": mdp2.ObservationGroup(terms=_TASK_META_TERMS, concatenate=True, history_by_step=False),
    },
    rewards={
        # -- unified velocity tracking (cmd_vel on cmd_walk, admittance v_eff on hand_pull)
        "track_lin_vel_xy_exp": mdp2.Reward(
            core_mdp.track_lin_vel_xy_yaw_frame_exp,
            inputs=_EFFECTIVE_VEL_INPUTS,
            params={"std": 0.35},
            weight=2.0,
        ),
        "track_ang_vel_z_exp": mdp2.Reward(
            core_mdp.track_ang_vel_z_world_exp,
            inputs={
                "command": mdp2.quantities.effective_target_velocity,
                "root_com_vel_w": robot.root_com_vel_w,
            },
            params={"std": 0.40},
            weight=1.5,
        ),
        # -- dual-threshold real-vel stepping gate driven by effective_target_velocity
        "feet_air_time": mdp2.Reward(
            x2_mdp.feet_air_time_omni_biped,
            inputs={
                "current_air_time": contact_forces.current_air_time,
                "current_contact_time": contact_forces.current_contact_time,
                **_STEPPING_INPUTS,
                "body_ids": foot_sensors,
            },
            params={
                "threshold": 0.38,
                "overstay_scale": 0.25,
                **_STEPPING_PARAMS,
            },
            weight=0.75,
        ),
        "feet_clearance": mdp2.Reward(
            x2_mdp.feet_clearance_swing,
            inputs={
                "body_link_pose_w": robot.body_link_pose_w,
                "body_com_vel_w": robot.body_com_vel_w,
                "net_normal_forces_w_history": contact_forces.net_normal_forces_w_history,
                **_STEPPING_INPUTS,
                "body_ids": foot_bodies,
                "sensor_ids": foot_sensors,
            },
            params={
                "target_clearance": 0.06,
                "std": 0.05,
                "tanh_mult": 2.0,
                "force_threshold": 1.0,
                **_STEPPING_PARAMS,
            },
            weight=0.5,
        ),
        "feet_slide": mdp2.Reward(
            core_mdp.feet_slide,
            inputs={
                "body_com_vel_w": robot.body_com_vel_w,
                "net_normal_forces_w_history": contact_forces.net_normal_forces_w_history,
                "body_ids": foot_bodies,
                "sensor_ids": foot_sensors,
            },
            weight=-0.20,
        ),
        "feet_too_near": mdp2.Reward(
            x2_mdp.feet_too_near,
            inputs={"body_link_pose_w": robot.body_link_pose_w, "body_ids": foot_bodies},
            params={"threshold": 0.18},
            weight=-1.0,
        ),
        "soft_landing": mdp2.Reward(
            x2_mdp.soft_landing,
            inputs={"ground_force_history": mdp2.quantities.ground_force_history},
            params={
                "step_dt": mdp2.step_dt,
                "force_threshold": 1.0,
                "min_air_time": 0.02,
                "impact_force_ref": 350.0,
                "impact_window_s": 0.06,
            },
            weight=-0.5,
        ),
        # -- dual-frame posture stability (pelvis + upper torso)
        "flat_orientation_l2": mdp2.Reward(
            core_mdp.flat_orientation_l2,
            inputs={"root_link_pose_w": robot.root_link_pose_w, "gravity_w": scene.gravity_w},
            weight=-5.0,
        ),
        "torso_orientation_l2": mdp2.Reward(
            x2_mdp.body_flat_orientation_l2,
            inputs={
                "body_link_pose_w": robot.body_link_pose_w,
                "gravity_w": scene.gravity_w,
                "body_ids": torso_body,
            },
            weight=-2.0,
        ),
        "lin_vel_z_l2": mdp2.Reward(
            core_mdp.lin_vel_z_l2,
            inputs={"root_link_pose_w": robot.root_link_pose_w, "root_com_vel_w": robot.root_com_vel_w},
            weight=-2.0,
        ),
        "ang_vel_xy_l2": mdp2.Reward(
            core_mdp.ang_vel_xy_l2,
            inputs={"root_link_pose_w": robot.root_link_pose_w, "root_com_vel_w": robot.root_com_vel_w},
            weight=-0.05,
        ),
        "base_height_l2": mdp2.Reward(
            core_mdp.base_height_l2,
            inputs={"root_link_pose_w": robot.root_link_pose_w},
            params={"target_height": DEFAULT_BASE_HEIGHT},
            weight=-10.0,
        ),
        # -- lateral stability & pull-compliant upper-body deviations
        "joint_deviation_hip": mdp2.Reward(
            core_mdp.joint_deviation_l1,
            inputs={
                "joint_pos": robot.joint_pos,
                "joint_ids": hip_roll_yaw_joints,
                "default_joint_pos": robot.default_joint_pos,
            },
            weight=-1.0,
        ),
        "joint_deviation_waist_pr": mdp2.Reward(
            hg_mdp.joint_deviation_l1_pull_scaled,
            inputs={
                "joint_pos": robot.joint_pos,
                "joint_ids": waist_pr_joints,
                "default_joint_pos": robot.default_joint_pos,
                "hand_pull": mdp2.commands.hand_pull,
            },
            params={"active_pull_scale": 0.3},
            weight=-1.0,
        ),
        "joint_deviation_waist_yaw": mdp2.Reward(
            hg_mdp.joint_deviation_l1_pull_scaled,
            inputs={
                "joint_pos": robot.joint_pos,
                "joint_ids": waist_yaw_joint,
                "default_joint_pos": robot.default_joint_pos,
                "hand_pull": mdp2.commands.hand_pull,
            },
            params={"active_pull_scale": 0.3},
            weight=-1.0,
        ),
        "joint_deviation_shoulder_pitch": mdp2.Reward(
            hg_mdp.joint_deviation_l1_arm_compliant,
            inputs={
                "joint_pos": robot.joint_pos,
                "default_joint_pos": robot.default_joint_pos,
                "left_joint_ids": left_shoulder_pitch_joint,
                "right_joint_ids": right_shoulder_pitch_joint,
                "hand_pull": mdp2.commands.hand_pull,
            },
            params={"pulled_scale": 0.0},
            weight=-0.10,
        ),
        "joint_deviation_arms_other": mdp2.Reward(
            hg_mdp.joint_deviation_l1_arm_compliant,
            inputs={
                "joint_pos": robot.joint_pos,
                "default_joint_pos": robot.default_joint_pos,
                "left_joint_ids": left_arm_other_joints,
                "right_joint_ids": right_arm_other_joints,
                "hand_pull": mdp2.commands.hand_pull,
            },
            params={"pulled_scale": 0.0},
            weight=-0.10,
        ),
        # -- smoothness & safety regularization
        "action_rate_l2": mdp2.Reward(
            core_mdp.action_rate_l2,
            inputs={"actions": mdp2.last_action},
            weight=-0.05,
        ),
        "dof_vel_l2": mdp2.Reward(
            core_mdp.joint_vel_l2,
            inputs={"joint_vel": robot.joint_vel, "joint_ids": policy_joints},
            weight=-0.001,
        ),
        "dof_acc_l2": mdp2.Reward(
            core_mdp.joint_acc_l2,
            inputs={"joint_acc": robot.joint_acc, "joint_ids": policy_joints},
            weight=-2.5e-7,
        ),
        "dof_torques_l2": mdp2.Reward(
            core_mdp.joint_torques_l2,
            inputs={"applied_effort": robot.applied_effort, "joint_ids": policy_joints},
            weight=-2.0e-5,
        ),
        "energy": mdp2.Reward(
            x2_mdp.energy_l1,
            inputs={"joint_vel": robot.joint_vel, "applied_effort": robot.applied_effort, "joint_ids": policy_joints},
            weight=-2.0e-5,
        ),
        "dof_pos_limits": mdp2.Reward(
            core_mdp.joint_pos_limits,
            inputs={
                "joint_pos": robot.joint_pos,
                "joint_ids": policy_joints,
                "soft_joint_pos_limits": robot.soft_joint_pos_limits,
            },
            weight=-5.0,
        ),
        "dof_vel_limits": mdp2.Reward(
            x2_mdp.joint_vel_limits,
            inputs={
                "joint_vel": robot.joint_vel,
                "joint_ids": policy_joints,
                "soft_joint_vel_limits": robot.soft_joint_vel_limits,
            },
            params={"soft_ratio": 0.9},
            weight=-1.0,
        ),
        "undesired_contacts": mdp2.Reward(
            core_mdp.undesired_contacts,
            inputs={
                "net_normal_forces_w_history": contact_forces.net_normal_forces_w_history,
                "body_ids": illegal_contact_sensors,
            },
            params={"threshold": 1.0},
            weight=-1.0,
        ),
        "termination_penalty": mdp2.Reward(
            core_mdp.is_terminated,
            inputs={"terminated": mdp2.terminated},
            weight=-50.0,
        ),
    },
    terminations={
        "time_out": mdp2.TimeLimit(episode_length_s=20.0),
        "base_height": mdp2.Termination(
            core_mdp.root_height_below_minimum,
            inputs={"root_link_pose_w": robot.root_link_pose_w},
            params={"minimum_height": 0.35},
        ),
        "bad_orientation": mdp2.Termination(
            core_mdp.bad_orientation,
            inputs={"root_link_pose_w": robot.root_link_pose_w, "gravity_w": scene.gravity_w},
            params={"limit_angle": 0.8},
        ),
        "base_contact": mdp2.Termination(
            x2_mdp.illegal_ground_contact,
            inputs={
                "normal_force_matrix_w": contact_forces.normal_force_matrix_w,
                "body_ids": base_contact_sensors,
            },
            params={"filter_index": 0, "threshold": 1.0},
        ),
        "joint_vel_limit": mdp2.Termination(
            x2_mdp.joint_vel_out_of_limit_scaled,
            inputs={
                "joint_vel": robot.joint_vel,
                "soft_joint_vel_limits": robot.soft_joint_vel_limits,
                "joint_ids": policy_joints,
            },
            params={"limit_scale": 1.0 / 0.9},
        ),
    },
    events={
        "mark_episode_reset": mdp2.Event(x2_mdp.mark_episode_reset),
        "physics_material": mdp2.Event(
            x2_mdp.randomize_uniform_friction,
            mode=mdp2.EventMode.STARTUP,
            inputs={"asset": robot, "body_ids": all_bodies},
            params={"friction_range": (0.3, 1.2), "restitution_range": (0.0, 0.0), "num_buckets": 64},
        ),
        "add_base_mass": mdp2.Event(
            core_mdp.randomize_rigid_body_mass,
            mode=mdp2.EventMode.STARTUP,
            inputs={"asset": robot, "body_ids": torso_body},
            params={"mass_distribution_params": (-1.5, 3.5), "operation": "add"},
        ),
        "base_com": mdp2.Event(
            core_mdp.randomize_rigid_body_com,
            mode=mdp2.EventMode.STARTUP,
            inputs={"asset": robot, "body_ids": torso_body},
            params={"com_range": ((-0.04, 0.04), (-0.04, 0.04), (-0.03, 0.03))},
        ),
        "reset_base": mdp2.Event(
            core_mdp.reset_root_state_uniform,
            inputs={
                "default_root_pose": robot.default_root_pose,
                "default_root_vel": robot.default_root_vel,
                "env_origins": scene.env_origins,
            },
            outputs={"root_link_pose_w": robot.root_link_pose_w, "root_com_vel_w": robot.root_com_vel_w},
            params={
                "pose_range": ((-0.5, 0.5), (-0.5, 0.5), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (-3.14, 3.14)),
                "velocity_range": ((-0.2, 0.2),) * 6,
            },
        ),
        "reset_robot_joints": mdp2.Event(
            core_mdp.reset_joints,
            inputs={
                "default_joint_pos": robot.default_joint_pos,
                "default_joint_vel": robot.default_joint_vel,
                "soft_joint_pos_limits": robot.soft_joint_pos_limits,
                "soft_joint_vel_limits": robot.soft_joint_vel_limits,
                "joint_ids": policy_joints,
            },
            outputs={"joint_pos": robot.joint_pos, "joint_vel": robot.joint_vel},
            params={"scale": ((0.85, 1.15), (0.0, 0.0))},
        ),
        "reset_passive_joints": mdp2.Event(
            core_mdp.reset_joints,
            inputs={
                "default_joint_pos": robot.default_joint_pos,
                "default_joint_vel": robot.default_joint_vel,
                "soft_joint_pos_limits": robot.soft_joint_pos_limits,
                "soft_joint_vel_limits": robot.soft_joint_vel_limits,
                "joint_ids": passive_joints,
            },
            outputs={"joint_pos": robot.joint_pos, "joint_vel": robot.joint_vel},
            params={"scale": ((1.0, 1.0), (0.0, 0.0))},
        ),
        "push_robot": mdp2.Event(
            hg_mdp.push_by_setting_velocity_cmd_only,
            inputs={"task_id": mdp2.commands.task_split},
            outputs={"root_com_vel_w": robot.root_com_vel_w},
            mode=mdp2.EventMode.INTERVAL,
            interval_range_s=(5.0, 5.0),
            params={"velocity_range": ((-0.5, 0.5), (-0.5, 0.5), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0))},
        ),
    },
)


def _for_play(task: mdp2.TaskCfg) -> mdp2.TaskCfg:
    """Disable observation noise and interval pushes; split play envs 50/50 between cmd_walk and hand_pull."""
    obs_groups = {}
    for group_name, group in task.observations.items():
        if isinstance(group, mdp2.ObservationGroup):
            clean_terms = {
                k: (dc_replace(v, noise=None) if v is not None else None) for k, v in group.terms.items()
            }
            obs_groups[group_name] = dc_replace(group, terms=clean_terms)
        else:
            obs_groups[group_name] = group

    split_cfg = task.commands["task_split"]
    return replace(
        task,
        commands={
            **task.commands,
            "task_split": replace(split_cfg, params={**split_cfg.params, "rel_pull_envs": 0.50}),
        },
        observations=obs_groups,
        events={**task.events, "push_robot": None},
    )


@configclass
class X2WalkEnvCfg(MDP2RLEnvCfg):
    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(
        dt=SIM_DT,
        render_interval=DECIMATION,
        physics=X2WalkPhysicsCfg(),
        physics_material=GROUND_MATERIAL,
    )
    scene: X2WalkSceneCfg = X2WalkSceneCfg(num_envs=4096, env_spacing=2.5)
    decimation: int = DECIMATION
    task: mdp2.TaskCfg = TASK

    def play_mode(self) -> None:
        super().play_mode()
        self.scene.num_envs = 16
        self.task = _for_play(self.task)
