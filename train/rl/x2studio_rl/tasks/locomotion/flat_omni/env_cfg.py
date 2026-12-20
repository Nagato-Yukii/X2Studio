"""MDP2 flat omnidirectional velocity-tracking task for AgiBot X2 Ultra (23-DoF policy).

Hardware spec (from `robot_specs/x2_ultra_spec.yaml` v1.3.0):
  - 23 policy joints: legs (12) + waist (3) + shoulders (6) + elbows (2)
  - 8 non-policy passive joints (6 wrists + 2 head): pure damping (Kp=0.0, Kd=1.5), matching
    LeggedSystem.cpp#L733-L734 damping/safe-default state; HEAD armature=0.001 is empirical
    (NOT provided by AgiBot)
  - Flat-foot default posture: hip_pitch=-0.25, knee=+0.45, ankle_pitch=-0.20 (R22=1.0)
  - Base heights: default_base_height=0.660 m (reward target), spawn_base_height=0.672 m (0% reset penetration)
  - Effort & velocity limits: 0.9x official URDF/manual values (soft vel reward + hard URDF termination)
  - PD & action_scale: DreamWaQ / BeyondMimic formula (fn=10 Hz, zeta=2.0, 0.25*tau_0.9/Kp)
  - Action delay: per-episode uniform in {0, 20, 40, 60} ms (0..3 control steps at 50 Hz)
  - 2-stage velocity curriculum with 10% dedicated per-episode standing envs in both stages
  - Self-collision enabled (PhysX + Newton)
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
from x2studio_rl.mdp import terms as x2_mdp

SIM_DT = 0.002
DECIMATION = 10  # 500 Hz physics / 10 = 50 Hz policy (matches x2ultraDeploy)
HISTORY_LEN = 5

# Ground friction = 0.1 intentionally!
# Newton MJWarp 4.1 resolves equal-priority contacts with mu_contact = max(mu_robot, mu_ground)
# (PhysX's friction_combine_mode="multiply" is ignored by MJWarp). Setting ground friction to 0.1
# ensures the robot's randomized friction in [0.3, 1.2] is always the effective contact friction
# across 100% of buckets instead of clamping [0.3, 1.0) up to 1.0.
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
shoulder_pitch_joints = robot.joints(".*_shoulder_pitch_joint")
arm_other_joints = robot.joints(".*_shoulder_roll_joint", ".*_shoulder_yaw_joint", ".*_elbow_joint")
torso_body = robot.bodies("torso_link")
foot_bodies = robot.bodies(".*_ankle_roll_link")
foot_sensors = contact_forces.bodies(".*_ankle_roll_link")
illegal_contact_sensors = contact_forces.bodies("(?!.*ankle_roll.*).*")
base_contact_sensors = contact_forces.bodies("pelvis", "torso_link")


@configclass
class X2FlatOmniSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        physics_material=GROUND_MATERIAL,
    )
    robot: ArticulationCfg = replace(X2_ULTRA_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/.*",
        filter_shape_prim_expr=["/World/ground/.*"],
        history_length=DECIMATION,  # full 20 ms control step (10 x 2 ms substeps)
        force_threshold=1.0,  # unified with reward/termination contact thresholds
        track_air_time=True,
        update_period=SIM_DT,
    )
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(intensity=750.0),
    )


@configclass
class X2FlatOmniPhysicsCfg(PresetCfg):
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


_VELOCITY_ERROR_INPUTS = {
    "command": mdp2.commands.base_velocity,
    "root_link_pose_w": robot.root_link_pose_w,
    "root_com_vel_w": robot.root_com_vel_w,
}

# Policy observations: strictly NO head, NO wrists (78 * 5 = 390 dims, term-stacked)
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
        core_mdp.generated_commands,
        inputs={"command": mdp2.commands.base_velocity},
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

# Critic observations: noise-free + privileged base_lin_vel + feet_height (83 * 5 = 415 dims)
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

TASK = mdp2.TaskCfg(
    actions={
        "joint_pos": mdp2.Action(
            x2_mdp.delayed_joint_position_action,
            inputs={
                "default_joint_pos": robot.default_joint_pos,
                "joint_ids": policy_joints,
                "delay_cmd": mdp2.commands.action_delay,
            },
            outputs={"joint_pos_target": robot.joint_pos_target},
            params={"scale_map": POLICY_ACTION_SCALES},
            rate=mdp2.ActionRate.CONTROL,
        ),
    },
    commands={
        "action_delay": mdp2.Command(
            x2_mdp.action_delay_command,
            resampling_time_range=(1.0e9, 1.0e9),  # sample once per episode reset
            params={
                "min_delay_steps": 0,
                "max_delay_steps": 3,  # {0, 20, 40, 60} ms at 50 Hz
            },
        ),
        "standing_env": mdp2.Command(
            x2_mdp.standing_env_command,
            resampling_time_range=(1.0e9, 1.0e9),  # fixed per-episode standing env mask
            params={"rel_standing_envs": 0.10},
        ),
        "base_velocity": mdp2.Command(
            x2_mdp.curriculum_velocity_command,
            inputs={
                "progress": mdp2.term_state("events.vel_curriculum", "fraction"),
                "standing_env": mdp2.commands.standing_env,
            },
            resampling_time_range=(6.0, 10.0),
            params={
                "stage1_lin_vel_x": (-0.4, 0.6),
                "stage2_lin_vel_x": (-0.8, 1.0),
                "stage1_lin_vel_y": (-0.3, 0.3),
                "stage2_lin_vel_y": (-0.5, 0.5),
                "stage1_ang_vel_z": (-0.5, 0.5),
                "stage2_ang_vel_z": (-1.0, 1.0),
                "deadzone": 0.05,
            },
        ),
    },
    quantities={
        "lin_vel_xy_error": mdp2.Quantity(x2_mdp.lin_vel_xy_yaw_error, inputs=_VELOCITY_ERROR_INPUTS),
        "ang_vel_z_error": mdp2.Quantity(
            x2_mdp.ang_vel_z_world_error,
            inputs={"command": mdp2.commands.base_velocity, "root_com_vel_w": robot.root_com_vel_w},
        ),
        "vel_xy_rmse": mdp2.Quantity(
            x2_mdp.episode_rms,
            inputs={"value": mdp2.quantities.lin_vel_xy_error},
            record="Metrics/base_velocity/vel_xy_rmse",
        ),
        "vel_yaw_rmse": mdp2.Quantity(
            x2_mdp.episode_rms,
            inputs={"value": mdp2.quantities.ang_vel_z_error},
            record="Metrics/base_velocity/vel_yaw_rmse",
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
    },
    rewards={
        # -- task tracking
        "track_lin_vel_xy_exp": mdp2.Reward(
            core_mdp.track_lin_vel_xy_yaw_frame_exp,
            inputs=_VELOCITY_ERROR_INPUTS,
            params={"std": 0.5},
            weight=1.5,
        ),
        "track_ang_vel_z_exp": mdp2.Reward(
            core_mdp.track_ang_vel_z_world_exp,
            inputs={
                "command": mdp2.commands.base_velocity,
                "root_com_vel_w": robot.root_com_vel_w,
            },
            params={"std": 0.5},
            weight=1.0,
        ),
        # -- stepping, clearance (exact 12-sphere rotated sole), and soft landing (full 20 ms history)
        "feet_air_time": mdp2.Reward(
            x2_mdp.feet_air_time_omni_biped,
            inputs={
                "current_air_time": contact_forces.current_air_time,
                "current_contact_time": contact_forces.current_contact_time,
                "command": mdp2.commands.base_velocity,
                "body_ids": foot_sensors,
            },
            params={"threshold": 0.38, "overstay_scale": 0.25, "lin_threshold": 0.05, "ang_threshold": 0.05},
            weight=0.75,
        ),
        "feet_clearance": mdp2.Reward(
            x2_mdp.feet_clearance_swing,
            inputs={
                "body_link_pose_w": robot.body_link_pose_w,
                "body_com_vel_w": robot.body_com_vel_w,
                "net_normal_forces_w_history": contact_forces.net_normal_forces_w_history,
                "command": mdp2.commands.base_velocity,
                "body_ids": foot_bodies,
                "sensor_ids": foot_sensors,
            },
            params={
                "target_clearance": 0.09,
                "std": 0.05,
                "tanh_mult": 2.0,
                "force_threshold": 1.0,
                "lin_threshold": 0.05,
                "ang_threshold": 0.05,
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
            weight=-0.25,
        ),
        "feet_too_near": mdp2.Reward(
            x2_mdp.feet_too_near,
            inputs={"body_link_pose_w": robot.body_link_pose_w, "body_ids": foot_bodies},
            params={"threshold": 0.18},
            weight=-1.0,
        ),
        "soft_landing": mdp2.Reward(
            x2_mdp.soft_landing,
            inputs={
                "net_normal_forces_w_history": contact_forces.net_normal_forces_w_history,
                "current_contact_time": contact_forces.current_contact_time,
                "last_air_time": contact_forces.last_air_time,
                "body_ids": foot_bodies,
                "sensor_ids": foot_sensors,
            },
            params={
                "step_dt": mdp2.step_dt,
                "force_threshold": 1.0,
                "min_air_time": 0.02,
                "impact_force_ref": 350.0,
            },
            weight=-0.5,
        ),
        # -- clean zero-command standing (10% dedicated standing envs)
        "feet_contact_without_cmd": mdp2.Reward(
            x2_mdp.feet_contact_without_cmd,
            inputs={
                "net_normal_forces_w_history": contact_forces.net_normal_forces_w_history,
                "command": mdp2.commands.base_velocity,
                "body_ids": foot_sensors,
            },
            params={"force_threshold": 1.0, "lin_threshold": 0.05, "ang_threshold": 0.05},
            weight=0.5,
        ),
        "stand_still": mdp2.Reward(
            x2_mdp.stand_still_joint_deviation_l1,
            inputs={
                "joint_pos": robot.joint_pos,
                "default_joint_pos": robot.default_joint_pos,
                "command": mdp2.commands.base_velocity,
                "joint_ids": policy_joints,
            },
            params={"lin_threshold": 0.05, "ang_threshold": 0.05},
            weight=-0.5,
        ),
        # -- dual-frame posture stability (pelvis + upper torso)
        "flat_orientation_l2": mdp2.Reward(
            core_mdp.flat_orientation_l2,
            inputs={"root_link_pose_w": robot.root_link_pose_w, "gravity_w": scene.gravity_w},
            weight=-2.5,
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
            weight=-1.5,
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
            weight=-2.0,
        ),
        # -- tiered upper-body & hip deviation penalties (allow natural arm swing)
        "joint_deviation_hip": mdp2.Reward(
            core_mdp.joint_deviation_l1,
            inputs={
                "joint_pos": robot.joint_pos,
                "joint_ids": hip_roll_yaw_joints,
                "default_joint_pos": robot.default_joint_pos,
            },
            weight=-0.25,
        ),
        "joint_deviation_waist_pr": mdp2.Reward(
            core_mdp.joint_deviation_l1,
            inputs={
                "joint_pos": robot.joint_pos,
                "joint_ids": waist_pr_joints,
                "default_joint_pos": robot.default_joint_pos,
            },
            weight=-0.40,
        ),
        "joint_deviation_waist_yaw": mdp2.Reward(
            core_mdp.joint_deviation_l1,
            inputs={
                "joint_pos": robot.joint_pos,
                "joint_ids": waist_yaw_joint,
                "default_joint_pos": robot.default_joint_pos,
            },
            weight=-0.15,
        ),
        "joint_deviation_shoulder_pitch": mdp2.Reward(
            core_mdp.joint_deviation_l1,
            inputs={
                "joint_pos": robot.joint_pos,
                "joint_ids": shoulder_pitch_joints,
                "default_joint_pos": robot.default_joint_pos,
            },
            weight=-0.08,
        ),
        "joint_deviation_arms_other": mdp2.Reward(
            core_mdp.joint_deviation_l1,
            inputs={
                "joint_pos": robot.joint_pos,
                "joint_ids": arm_other_joints,
                "default_joint_pos": robot.default_joint_pos,
            },
            weight=-0.20,
        ),
        # -- regularization for real-robot smoothness
        # Note (P1-11): IsaacLab v3.1.0 implicit-actuator `applied_effort` is control-rate PD telemetry
        # (Kp*(q*-q)+Kd*(qd*-qd), clipped to effort limit), not substep solver torque; evaluate once per 20 ms step.
        "action_rate_l2": mdp2.Reward(
            core_mdp.action_rate_l2,
            inputs={"actions": mdp2.last_action},
            weight=-0.02,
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
        # -- safety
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
            weight=-100.0,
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
        # Ground-only base contact termination: with self_collision_enabled=True, unfiltered
        # net_normal_forces_w_history would falsely terminate when a wrist brushes pelvis/torso
        # while standing upright. Self-collisions remain penalized via `undesired_contacts`.
        "base_contact": mdp2.Termination(
            x2_mdp.illegal_ground_contact,
            inputs={
                "normal_force_matrix_w": contact_forces.normal_force_matrix_w,
                "body_ids": base_contact_sensors,
            },
            params={"filter_index": 0, "threshold": 1.0},
        ),
        # MJWarp does not enforce joint_velocity_limit hard clamps; terminate above 100% official URDF speed.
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
        "vel_curriculum": mdp2.Event(
            core_mdp.step_threshold,
            inputs={"steps": mdp2.steps},
            params={"num_steps": 12000},  # switch Stage 1 -> Stage 2 after 12k control steps (~iter 500 PPO)
        ),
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
            core_mdp.push_by_setting_velocity,
            outputs={"root_com_vel_w": robot.root_com_vel_w},
            mode=mdp2.EventMode.INTERVAL,
            interval_range_s=(6.0, 12.0),
            params={"velocity_range": ((-0.5, 0.5), (-0.5, 0.5), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0))},
        ),
    },
)


def _for_play(task: mdp2.TaskCfg) -> mdp2.TaskCfg:
    """Disable pushes, obs noise, and action delay; unlock full Stage-2 velocity range."""
    obs_groups = {}
    for group_name, group in task.observations.items():
        if isinstance(group, mdp2.ObservationGroup):
            clean_terms = {
                k: (dc_replace(v, noise=None) if v is not None else None) for k, v in group.terms.items()
            }
            obs_groups[group_name] = dc_replace(group, terms=clean_terms)
        else:
            obs_groups[group_name] = group

    cmd_cfg = task.commands["base_velocity"]
    full_cmd_params = {
        **cmd_cfg.params,
        "stage1_lin_vel_x": cmd_cfg.params["stage2_lin_vel_x"],
        "stage1_lin_vel_y": cmd_cfg.params["stage2_lin_vel_y"],
        "stage1_ang_vel_z": cmd_cfg.params["stage2_ang_vel_z"],
    }
    delay_cfg = task.commands["action_delay"]
    play_delay_params = {
        **delay_cfg.params,
        "min_delay_steps": 0,
        "max_delay_steps": 0,
    }
    return replace(
        task,
        commands={
            **task.commands,
            "action_delay": replace(delay_cfg, params=play_delay_params),
            "base_velocity": replace(cmd_cfg, params=full_cmd_params),
        },
        observations=obs_groups,
        events={**task.events, "push_robot": None},
    )


@configclass
class X2FlatOmniEnvCfg(MDP2RLEnvCfg):
    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(
        dt=SIM_DT,
        render_interval=DECIMATION,
        physics=X2FlatOmniPhysicsCfg(),
        physics_material=GROUND_MATERIAL,
    )
    scene: X2FlatOmniSceneCfg = X2FlatOmniSceneCfg(num_envs=4096, env_spacing=2.5)
    decimation: int = DECIMATION
    task: mdp2.TaskCfg = TASK

    def play_mode(self) -> None:
        super().play_mode()
        self.scene.num_envs = 16
        self.task = _for_play(self.task)
