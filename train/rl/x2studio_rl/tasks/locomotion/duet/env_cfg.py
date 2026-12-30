"""Flat-ground DUET locomotion under independently driven upper-body motion."""

from __future__ import annotations

import math
from dataclasses import replace as dc_replace

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass, replace
from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnvCfg
from isaaclab_experimental.mdp2 import mdp as core_mdp
from isaaclab_newton.physics import (
    MJWarpSolverCfg,
    NewtonCfg,
    NewtonCollisionPipelineCfg,
    NewtonShapeCfg,
)
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_tasks.utils import PresetCfg

from x2studio_rl.assets import (
    DUET_OBS_JOINT_NAMES,
    DUET_RL_JOINT_NAMES,
    DUET_UPPER_JOINT_NAMES,
    X2_ULTRA_DUET_CFG,
)
from x2studio_rl.mdp import duet_commands, duet_terms
from x2studio_rl.mdp import terms as x2_mdp

SIM_DT = 0.002
DECIMATION = 10  # 500 Hz physics / 10 = 50 Hz policy
HISTORY_LEN = 5

# Ground friction = 0.1 intentionally: Newton MJWarp resolves equal-priority contacts with
# mu_contact = max(mu_robot, mu_ground), so setting ground friction to 0.1 ensures the robot's
# randomized friction in [0.3, 1.4] is always the effective contact friction.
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
policy_joints = robot.joints(*DUET_RL_JOINT_NAMES)
observed_joints = robot.joints(*DUET_OBS_JOINT_NAMES)
upper_joints = robot.joints(*DUET_UPPER_JOINT_NAMES)
hands = robot.bodies(".*_wrist_roll_link")
torso_body = robot.bodies("torso_link")
foot_bodies = robot.bodies(".*_ankle_roll_link")
foot_sensors = contact_forces.bodies(".*_ankle_roll_link")
illegal_contact_sensors = contact_forces.bodies(
    "pelvis",
    "torso_link",
    "waist_yaw_link",
    "waist_pitch_link",
    ".*_hip_.*_link",
    ".*_knee_link",
    ".*_ankle_pitch_link",
)
base_contact_sensors = contact_forces.bodies("pelvis", "torso_link")


# Mild floor-tolerance terrain mix for real-robot Sim2Real:
# 50% flat plane + 30% +-1.5 cm uniform roughness + 20% mild <=4 deg pyramid slope (ground z >= -0.015 m).
DUET_TERRAINS_CFG = terrain_gen.TerrainGeneratorCfg(
    curriculum=False,
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=6,
    num_cols=10,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.5),
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.3,
            noise_range=(-0.015, 0.015),
            noise_step=0.005,
            border_width=0.25,
            convert_to_heightfield=False,
        ),
        "mild_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.2,
            slope_range=(0.0, 0.07),
            platform_width=2.0,
            convert_to_heightfield=False,
        ),
    },
)


@configclass
class X2DuetSceneCfg(InteractiveSceneCfg):
    terrain = terrain_gen.TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=DUET_TERRAINS_CFG,
        physics_material=GROUND_MATERIAL,
    )
    robot: ArticulationCfg = replace(X2_ULTRA_DUET_CFG, prim_path="{ENV_REGEX_NS}/Robot")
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
class X2DuetPhysicsCfg(PresetCfg):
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


ROOT = {"root_link_pose_w": robot.root_link_pose_w, "root_com_vel_w": robot.root_com_vel_w}
COMMAND = mdp2.commands.base_velocity


def _obs(term, inputs, *, scale=1.0, noise=None):
    return mdp2.Observation(
        term,
        inputs,
        history_length=HISTORY_LEN,
        scale=scale,
        noise=mdp2.UniformNoise(-noise, noise) if noise else None,
    )


# Term-stacked histories, 85 x 5 policy and 117 x 5 critic.
POLICY = {
    "base_ang_vel": _obs(core_mdp.base_ang_vel, ROOT, scale=0.2, noise=0.2),
    "projected_gravity": _obs(
        core_mdp.projected_gravity,
        {
            "root_link_pose_w": robot.root_link_pose_w,
            "gravity_w": scene.gravity_w,
        },
        noise=0.05,
    ),
    "velocity_commands": _obs(core_mdp.generated_commands, {"command": COMMAND}),
    "height_command": _obs(core_mdp.generated_commands, {"command": mdp2.commands.base_height}),
    "gait_phase": duet_terms.GAIT_PHASE,
    "joint_pos_rel": _obs(
        core_mdp.joint_pos_rel,
        {
            "joint_pos": robot.joint_pos,
            "default_joint_pos": robot.default_joint_pos,
            "joint_ids": observed_joints,
        },
        noise=0.01,
    ),
    "joint_vel_rel": _obs(
        core_mdp.joint_vel_rel,
        {
            "joint_vel": robot.joint_vel,
            "default_joint_vel": robot.default_joint_vel,
            "joint_ids": observed_joints,
        },
        scale=0.05,
        noise=1.5,
    ),
    "last_action": _obs(core_mdp.last_action, {"actions": mdp2.last_action}),
}

CRITIC = {
    "base_lin_vel": _obs(core_mdp.base_lin_vel, ROOT, scale=2.0),
    **{name: dc_replace(term, noise=None) for name, term in POLICY.items()},
    "feet_height": _obs(x2_mdp.feet_height, {"body_link_pose_w": robot.body_link_pose_w, "body_ids": foot_bodies}),
    "feet_air_time": _obs(
        duet_terms.air_times,
        {
            "current_air_time": contact_forces.current_air_time,
            "sensor_ids": foot_sensors,
        },
    ),
    # Match Newton's normal-force threshold for contact timing. Include friction in the vector.
    "feet_contact": _obs(
        duet_terms.contacts, {"history": contact_forces.net_normal_forces_w_history, "sensor_ids": foot_sensors}
    ),
    "feet_contact_forces": _obs(
        duet_terms.log_forces, {"history": contact_forces.net_forces_w_history, "sensor_ids": foot_sensors}
    ),
    "upper_body_traj_vel": _obs(
        core_mdp.generated_commands,
        {
            "command": mdp2.term_state("commands.upper_body_pose", "traj_vel"),
        },
    ),
}


def _reset_joints(joints, scale):
    return mdp2.Event(
        core_mdp.reset_joints,
        inputs={
            "default_joint_pos": robot.default_joint_pos,
            "default_joint_vel": robot.default_joint_vel,
            "soft_joint_pos_limits": robot.soft_joint_pos_limits,
            "soft_joint_vel_limits": robot.soft_joint_vel_limits,
            "joint_ids": joints,
        },
        outputs={"joint_pos": robot.joint_pos, "joint_vel": robot.joint_vel},
        params={"scale": (scale, (0.0, 0.0))},
    )


TASK = mdp2.TaskCfg(
    actions=duet_commands.ACTIONS,
    commands=duet_commands.COMMANDS,
    quantities={
        "ground_force_history": mdp2.Quantity(
            x2_mdp.ground_force_history,
            inputs={"body_ids": foot_bodies, "sensor_ids": foot_sensors},
            params={"history_length": DECIMATION},
        ),
        "lin_vel_xy_error": mdp2.Quantity(x2_mdp.lin_vel_xy_yaw_error, inputs={**ROOT, "command": COMMAND}),
        "ang_vel_z_error": mdp2.Quantity(
            x2_mdp.ang_vel_z_world_error,
            inputs={
                "command": COMMAND,
                "root_com_vel_w": robot.root_com_vel_w,
            },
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
        "policy": mdp2.ObservationGroup(terms=POLICY, concatenate=True, history_by_step=False),
        "critic": mdp2.ObservationGroup(terms=CRITIC, concatenate=True, history_by_step=False),
    },
    rewards={
        **duet_terms.REWARDS,
        "pelvis_ang_vel_xy_l2": mdp2.Reward(core_mdp.ang_vel_xy_l2, ROOT, weight=-0.22),
        "track_lin_vel_xy_exp": mdp2.Reward(
            core_mdp.track_lin_vel_xy_yaw_frame_exp,
            inputs={**ROOT, "command": COMMAND},
            params={"std": 0.35},
            weight=2.0,
        ),
        "track_ang_vel_z_exp": mdp2.Reward(
            core_mdp.track_ang_vel_z_world_exp,
            inputs={
                "command": COMMAND,
                "root_com_vel_w": robot.root_com_vel_w,
            },
            params={"std": 0.30},
            weight=2.0,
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
                "impact_force_ref": 310.0,
                "impact_window_s": 0.06,
            },
            weight=-1.0,
        ),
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
            weight=-200.0,
        ),
    },
    terminations={
        "time_out": mdp2.TimeLimit(episode_length_s=20.0),
        "base_height": mdp2.Termination(
            duet_terms.base_height_below_minimum,
            inputs={
                "root": robot.root_link_pose_w,
                "poses": robot.body_link_pose_w,
                "feet": foot_bodies,
            },
            params={"minimum_height": 0.25},
        ),
        "bad_orientation": mdp2.Termination(
            core_mdp.bad_orientation,
            inputs={"root_link_pose_w": robot.root_link_pose_w, "gravity_w": scene.gravity_w},
            params={"limit_angle": math.radians(60.0)},
        ),
        "base_contact": mdp2.Termination(
            x2_mdp.illegal_ground_contact,
            inputs={
                "normal_force_matrix_w": contact_forces.normal_force_matrix_w,
                "body_ids": base_contact_sensors,
            },
            params={"filter_index": 0, "threshold": 1.0},
        ),
    },
    events={
        **duet_commands.EVENTS,
        "upper_gains": mdp2.Event(
            core_mdp.randomize_actuator_gains,
            mode=mdp2.EventMode.STARTUP,
            inputs={"asset": robot, "joint_ids": upper_joints},
            params={
                "operation": "scale",
                "stiffness_distribution_params": (0.7, 1.3),
                "damping_distribution_params": (0.7, 1.3),
            },
        ),
        "hand_payload": mdp2.Event(
            core_mdp.randomize_rigid_body_mass,
            mode=mdp2.EventMode.STARTUP,
            inputs={"asset": robot, "body_ids": hands},
            params={"mass_distribution_params": (0.0, 1.0), "operation": "add"},
        ),
        # The core CoM event draws one offset per world, so use separate draws for each hand.
        **{
            f"{side}_hand_com": mdp2.Event(
                core_mdp.randomize_rigid_body_com,
                mode=mdp2.EventMode.STARTUP,
                inputs={"asset": robot, "body_ids": robot.bodies(f"{side}_wrist_roll_link")},
                params={"com_range": ((-0.025, 0.025),) * 3},
            )
            for side in ("left", "right")
        },
        "physics_material": mdp2.Event(
            x2_mdp.randomize_uniform_friction,
            mode=mdp2.EventMode.STARTUP,
            inputs={"asset": robot, "body_ids": all_bodies},
            params={"friction_range": (0.3, 1.4), "restitution_range": (0.0, 0.0), "num_buckets": 64},
        ),
        "add_base_mass": mdp2.Event(
            core_mdp.randomize_rigid_body_mass,
            mode=mdp2.EventMode.STARTUP,
            inputs={"asset": robot, "body_ids": torso_body},
            params={"mass_distribution_params": (-1.0, 2.0), "operation": "add"},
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
        "reset_lower": _reset_joints(policy_joints, (0.85, 1.15)),
        "reset_upper": _reset_joints(robot.joints(*DUET_UPPER_JOINT_NAMES, "head_pitch_joint"), (1.0, 1.0)),
    },
)


@configclass
class X2DuetEnvCfg(MDP2RLEnvCfg):
    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(
        dt=SIM_DT,
        render_interval=DECIMATION,
        physics=X2DuetPhysicsCfg(),
        physics_material=GROUND_MATERIAL,
    )
    scene: X2DuetSceneCfg = X2DuetSceneCfg(num_envs=4096, env_spacing=2.5)
    decimation: int = DECIMATION
    task: mdp2.TaskCfg = TASK

    def play_mode(self) -> None:
        super().play_mode()
        self.scene.num_envs = 16
        clean_policy = {
            name: dc_replace(term, noise=None) for name, term in self.task.observations["policy"].terms.items()
        }
        self.task = replace(
            self.task,
            observations={
                **self.task.observations,
                "policy": dc_replace(self.task.observations["policy"], terms=clean_policy),
            },
            events={**self.task.events, "push_robot": None},
        )
