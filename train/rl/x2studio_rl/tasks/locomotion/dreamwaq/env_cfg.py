"""Blind X2 Ultra DreamWaQ locomotion across nine procedural rough terrains."""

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
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg, NewtonShapeCfg
from isaaclab_tasks.utils import PresetCfg

from x2studio_rl.assets import (
    ARM_POLICY_JOINT_NAMES, PASSIVE_JOINT_NAMES, POLICY_ACTION_SCALES, POLICY_JOINT_NAMES, WAIST_JOINT_NAMES, X2_ULTRA_CFG,
)
from x2studio_rl.mdp import dreamwaq_terms as dreamwaq
from x2studio_rl.mdp import terms as x2_mdp

SIM_DT = 0.002
DECIMATION = 10
EPISODE_S = 20.0
CONTACT_HISTORY = DECIMATION
GROUND_MATERIAL = sim_utils.PhysxRigidBodyMaterialCfg(
    friction_combine_mode="multiply", restitution_combine_mode="multiply",
    static_friction=0.1, dynamic_friction=0.1,
)

_STAIRS = dict(proportion=0.1, step_height_range=(0.0, 0.23), platform_width=3.0,
               border_width=1.0, convert_to_heightfield=False)
ROUGH_TERRAINS_CFG = terrain_gen.TerrainGeneratorCfg(
    curriculum=True, size=(8.0, 8.0), border_width=20.0, num_rows=10, num_cols=20,
    horizontal_scale=0.1, vertical_scale=0.005, slope_threshold=0.75, use_cache=False,
    sub_terrains={
        "stairs_up_28": terrain_gen.MeshPyramidStairsTerrainCfg(step_width=0.28, **_STAIRS),
        "stairs_up_32": terrain_gen.MeshPyramidStairsTerrainCfg(step_width=0.32, **_STAIRS),
        "stairs_down_30": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(step_width=0.30, **_STAIRS),
        "stairs_down_34": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(step_width=0.34, **_STAIRS),
        "boxes": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.1, grid_width=0.45, grid_height_range=(0.0, 0.15), platform_width=2.0,
            convert_to_heightfield=False,
        ),
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.15, noise_range=(-0.02, 0.04), noise_step=0.02, border_width=0.25, convert_to_heightfield=False,
        ),
        "wave": terrain_gen.HfWaveTerrainCfg(
            proportion=0.1, amplitude_range=(0.0, 0.2), num_waves=5, convert_to_heightfield=False,
        ),
        "slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.1, slope_range=(0.0, 0.3), platform_width=2.0, convert_to_heightfield=False,
        ),
        "high_platform": terrain_gen.MeshPitTerrainCfg(
            proportion=0.15, pit_depth_range=(0.0, 0.3), platform_width=2.0, double_pit=True, convert_to_heightfield=False,
        ),
    },
)


@configclass
class X2DreamWaQSceneCfg(InteractiveSceneCfg):
    terrain = terrain_gen.TerrainImporterCfg(
        class_type=dreamwaq.DreamWaQTerrainImporter, prim_path="/World/ground", terrain_type="generator",
        terrain_generator=ROUGH_TERRAINS_CFG, max_init_terrain_level=5, physics_material=GROUND_MATERIAL,
    )
    robot: ArticulationCfg = replace(X2_ULTRA_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/.*", filter_shape_prim_expr=["/World/ground/.*"],
        history_length=CONTACT_HISTORY, force_threshold=1.0, track_air_time=True, update_period=SIM_DT,
    )
    sky_light = AssetBaseCfg(prim_path="/World/skyLight", spawn=sim_utils.DomeLightCfg(intensity=750.0))


@configclass
class X2DreamWaQPhysicsCfg(PresetCfg):
    newton_mjwarp: NewtonCfg = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(njmax=512, nconmax=192, integrator="implicitfast", use_mujoco_contacts=False),
        collision_cfg=NewtonCollisionPipelineCfg(max_triangle_pairs=5_000_000),
        num_substeps=1,
        default_shape_cfg=NewtonShapeCfg(ke=160000.0, kd=1100.0),
    )
    default: NewtonCfg = newton_mjwarp


robot = mdp2.Entity("robot")
contact_forces = mdp2.Entity("contact_forces")
scene = mdp2.Entity("scene")
command = mdp2.commands.base_velocity
policy_joints = robot.joints(*POLICY_JOINT_NAMES)
passive_joints = robot.joints(*PASSIVE_JOINT_NAMES)
torso_body = robot.bodies("torso_link")
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
foot_bodies = robot.bodies(*FEET)
foot_sensors = contact_forces.bodies(*FEET)
# MDP2 subsets follow entity order. Bind each side separately for ordered observations and gait.
SIDES = {"left_sensor": contact_forces.bodies(FEET[0]), "right_sensor": contact_forces.bodies(FEET[1])}
ROOT = {"root_link_pose_w": robot.root_link_pose_w, "root_com_vel_w": robot.root_com_vel_w}
GRAVITY = {"root_link_pose_w": robot.root_link_pose_w, "gravity_w": scene.gravity_w}
HISTORY = contact_forces.net_forces_w_history
CLIP = (-100.0, 100.0)


def _obs(term, inputs, noise=0.0, **params):
    return mdp2.Observation(
        term, inputs, params=params, history_length=5, clip=CLIP,
        noise=mdp2.UniformNoise(-noise, noise) if noise else None,
    )


POLICY = {
    "ang_vel": _obs(core_mdp.base_ang_vel, ROOT, 0.2),
    "gravity": _obs(core_mdp.projected_gravity, GRAVITY, 0.05),
    "command": _obs(core_mdp.generated_commands, {"command": command}),
    "joint_pos_rel": _obs(core_mdp.joint_pos_rel, {
        "joint_pos": robot.joint_pos, "default_joint_pos": robot.default_joint_pos, "joint_ids": policy_joints,
    }, 0.01),
    "joint_vel_rel": _obs(core_mdp.joint_vel_rel, {
        "joint_vel": robot.joint_vel, "default_joint_vel": robot.default_joint_vel, "joint_ids": policy_joints,
    }, 1.5),
    "last_action": _obs(core_mdp.last_action, {"actions": mdp2.last_action}),
    "gait_phase": _obs(dreamwaq.gait_phase, {"episode_length": mdp2.episode_length}, step_dt=mdp2.step_dt),
}

CRITIC = {
    **{k: dc_replace(v, noise=None, history_length=1) for k, v in POLICY.items()},
    "base_lin_vel": mdp2.Observation(core_mdp.base_lin_vel, ROOT, clip=CLIP, history_length=1),
    "feet_state": mdp2.Observation(dreamwaq.feet_state, {
        **ROOT, **SIDES, "history": HISTORY, "left_body": robot.bodies(FEET[0]), "right_body": robot.bodies(FEET[1]),
        "body_link_pose_w": robot.body_link_pose_w, "body_com_vel_w": robot.body_com_vel_w,
    }, clip=CLIP, history_length=1),
    "height_scan": mdp2.Observation(dreamwaq.height_scan, {
        "body_link_pose_w": robot.body_link_pose_w, "body_ids": torso_body,
    }, clip=CLIP, history_length=1),
}

FOOT_FORCE = {"history": HISTORY, "sensor_ids": foot_sensors}
FOOT_POSE = {"body_link_pose_w": robot.body_link_pose_w, "body_ids": foot_bodies}
CMD_VEL = {"command": command, "root_com_vel_w": robot.root_com_vel_w}


def _deviation(weight, *patterns):
    return mdp2.Reward(core_mdp.joint_deviation_l1, {
        "joint_pos": robot.joint_pos, "default_joint_pos": robot.default_joint_pos,
        "joint_ids": robot.joints(*patterns),
    }, weight=weight)


REWARDS = {
    "track_lin_vel_xy_exp": mdp2.Reward(
        core_mdp.track_lin_vel_xy_yaw_frame_exp, {"command": command, **ROOT}, params={"std": 0.5}, weight=2.0,
    ),
    "track_ang_vel_z_exp": mdp2.Reward(core_mdp.track_ang_vel_z_world_exp, CMD_VEL, params={"std": 0.5}, weight=2.0),
    "lin_vel_z_l2": mdp2.Reward(core_mdp.lin_vel_z_l2, ROOT, weight=-1.0),
    "ang_vel_xy_l2": mdp2.Reward(core_mdp.ang_vel_xy_l2, ROOT, weight=-0.05),
    "energy": mdp2.Reward(dreamwaq.energy, {
        "joint_vel": robot.joint_vel, "applied_effort": robot.applied_effort, "joint_ids": policy_joints,
    }, weight=-1e-3),
    "dof_acc_l2": mdp2.Reward(
        core_mdp.joint_acc_l2, {"joint_acc": robot.joint_acc, "joint_ids": policy_joints}, weight=-2.5e-7,
    ),
    "action_rate_l2": mdp2.Reward(core_mdp.action_rate_l2, {"actions": mdp2.last_action}, weight=-0.01),
    "undesired_contacts": mdp2.Reward(core_mdp.undesired_contacts, {
        "net_normal_forces_w_history": HISTORY, "body_ids": contact_forces.bodies("(?!.*ankle_roll.*).*"),
    }, params={"threshold": 1.0}, weight=-1.0),
    "fly": mdp2.Reward(dreamwaq.fly, FOOT_FORCE, weight=-1.0),
    "body_orientation_l2": mdp2.Reward(x2_mdp.body_flat_orientation_l2, {
        "body_link_pose_w": robot.body_link_pose_w, "body_ids": torso_body, "gravity_w": scene.gravity_w,
    }, weight=-2.0),
    "flat_orientation_l2": mdp2.Reward(core_mdp.flat_orientation_l2, GRAVITY, weight=-1.0),
    "termination_penalty": mdp2.Reward(core_mdp.is_terminated_before_time_out, {
        "terminated": mdp2.terminated, "time_out": mdp2.time_out,
    }, weight=-200.0),
    "feet_air_time": mdp2.Reward(dreamwaq.feet_air_time, {
        "current_air_time": contact_forces.current_air_time, "current_contact_time": contact_forces.current_contact_time,
        **CMD_VEL, "sensor_ids": foot_sensors,
    }, weight=0.15),
    "feet_slide": mdp2.Reward(core_mdp.feet_slide, {
        "body_com_vel_w": robot.body_com_vel_w, "net_normal_forces_w_history": HISTORY,
        "body_ids": foot_bodies, "sensor_ids": foot_sensors,
    }, weight=-0.25),
    "feet_force": mdp2.Reward(dreamwaq.feet_force, FOOT_FORCE, weight=-3e-3),
    "feet_too_near": mdp2.Reward(dreamwaq.feet_too_near, FOOT_POSE, weight=-2.0),
    "feet_stumble": mdp2.Reward(dreamwaq.feet_stumble, FOOT_FORCE, weight=-2.0),
    "dof_pos_limits": mdp2.Reward(dreamwaq.dof_pos_limits, {
        "joint_pos": robot.joint_pos, "soft_joint_pos_limits": robot.soft_joint_pos_limits, "joint_ids": policy_joints,
    }, weight=-2.0),
    "joint_deviation_hip": _deviation(-0.3, ".*_hip_yaw_joint", ".*_hip_roll_joint"),
    "joint_deviation_ankle": _deviation(-0.2, ".*_ankle_pitch_joint", ".*_ankle_roll_joint"),
    "joint_deviation_arms": _deviation(-0.2, *WAIST_JOINT_NAMES, *ARM_POLICY_JOINT_NAMES),
    "joint_deviation_legs": _deviation(-0.02, ".*_hip_pitch_joint", ".*_knee_joint"),
    "alive": mdp2.Reward(dreamwaq.alive, {"episode_length": mdp2.episode_length}, weight=0.15),
    "idle_penalty": mdp2.Reward(dreamwaq.idle_when_commanded, CMD_VEL, weight=-2.0),
    "gait_phase_contact": mdp2.Reward(dreamwaq.gait_phase_contact, {
        "history": HISTORY, "episode_length": mdp2.episode_length, **SIDES, **CMD_VEL,
    }, params={"step_dt": mdp2.step_dt, "stance_threshold": 0.55}, weight=0.2),
    "feet_swing_height": mdp2.Reward(
        dreamwaq.feet_swing_height, {**FOOT_POSE, **FOOT_FORCE}, params={"target_height": 0.08}, weight=-0.2,
    ),
}


def _reset_joints(joints, scale):
    return mdp2.Event(
        core_mdp.reset_joints,
        inputs={
            "default_joint_pos": robot.default_joint_pos, "default_joint_vel": robot.default_joint_vel,
            "soft_joint_pos_limits": robot.soft_joint_pos_limits, "soft_joint_vel_limits": robot.soft_joint_vel_limits,
            "joint_ids": joints,
        },
        outputs={"joint_pos": robot.joint_pos, "joint_vel": robot.joint_vel},
        params={"scale": (scale, (0.0, 0.0))},
    )


TASK = mdp2.TaskCfg(
    actions={
        "joint_pos": mdp2.Action(
            dreamwaq.delayed_joint_pos,
            inputs={
                "joint_ids": policy_joints, "default_joint_pos": robot.default_joint_pos,
                "delay": mdp2.commands.action_delay,
            },
            outputs={"joint_pos_target": robot.joint_pos_target},
            params={"action_scales": POLICY_ACTION_SCALES}, rate=mdp2.ActionRate.CONTROL,
        ),
    },
    commands={
        "base_velocity": mdp2.Command(
            core_mdp.heading_velocity_command,
            inputs={"root_link_pose_w": robot.root_link_pose_w},
            resampling_time_range=(10.0, 10.0),
            params={
                "lin_vel_x": (-0.6, 1.0), "lin_vel_y": (-0.5, 0.5), "ang_vel_z": (-1.57, 1.57),
                "heading": (-math.pi, math.pi), "heading_control_stiffness": 0.5,
                "rel_standing_envs": 0.2, "rel_heading_envs": 1.0,
            },
        ),
        "action_delay": mdp2.Command(
            dreamwaq.action_delay, resampling_time_range=(1.0e9, 1.0e9), params={"min_delay": 0, "max_delay": 2},
        ),
    },
    quantities={
        "distance": mdp2.Quantity(core_mdp.distance_from_origin, {
            "root_link_pose_w": robot.root_link_pose_w, "env_origins": scene.env_origins,
        }),
        "demote_distance": mdp2.Quantity(
            core_mdp.commanded_distance, {"command": command}, params={"duration": EPISODE_S, "fraction": 0.5},
        ),
        "torso_ground": mdp2.Quantity(x2_mdp.ground_force_history, {
            "body_ids": torso_body, "sensor_ids": contact_forces.bodies("torso_link"),
        }, params={"history_length": CONTACT_HISTORY}),
    },
    observations={
        "policy": mdp2.ObservationGroup(terms=POLICY, history_by_step=True),
        "critic": mdp2.ObservationGroup(terms=CRITIC),
    },
    rewards=REWARDS,
    terminations={
        "time_out": mdp2.TimeLimit(episode_length_s=EPISODE_S),
        "torso_contact": mdp2.Termination(
            dreamwaq.torso_contact, {"forces": mdp2.quantities.torso_ground}, params={"threshold": 1.0},
        ),
    },
    events={
        "physics_material": mdp2.Event(
            core_mdp.randomize_rigid_body_material, mode=mdp2.EventMode.STARTUP,
            inputs={"asset": robot, "body_ids": robot.bodies(".*")},
            params={"friction_range": (0.6, 1.0), "restitution_range": (0.0, 0.005), "num_buckets": 64},
        ),
        "add_base_mass": mdp2.Event(
            core_mdp.randomize_rigid_body_mass, mode=mdp2.EventMode.STARTUP,
            inputs={"asset": robot, "body_ids": torso_body},
            params={"mass_distribution_params": (-5.0, 5.0), "operation": "add"},
        ),
        "randomize_actuator_gains": mdp2.Event(
            core_mdp.randomize_actuator_gains, mode=mdp2.EventMode.STARTUP,
            inputs={"asset": robot, "joint_ids": policy_joints},
            params={
                "stiffness_distribution_params": (0.8, 1.2), "damping_distribution_params": (0.8, 1.2),
                "operation": "scale", "distribution": "uniform",
            },
        ),
        "terrain_levels": mdp2.Event(
            core_mdp.terrain_levels,
            inputs={
                "distance": mdp2.quantities.distance, "demote_distance": mdp2.quantities.demote_distance,
                "level_origins": scene.level_origins,
            },
            outputs={"env_origins": scene.env_origins}, params={"promote_distance": 4.0},
        ),
        "reset_base": mdp2.Event(
            core_mdp.reset_root_state_uniform,
            inputs={
                "default_root_pose": robot.default_root_pose, "default_root_vel": robot.default_root_vel,
                "env_origins": scene.env_origins,
            },
            outputs=ROOT,
            params={
                "pose_range": ((-0.5, 0.5), (-0.5, 0.5), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (-3.14, 3.14)),
                "velocity_range": ((-0.5, 0.5),) * 6,
            },
        ),
        "reset_robot_joints": _reset_joints(policy_joints, (0.95, 1.05)),
        "reset_passive_joints": _reset_joints(passive_joints, (1.0, 1.0)),
        "push_robot": mdp2.Event(
            core_mdp.push_by_setting_velocity, mode=mdp2.EventMode.INTERVAL, interval_range_s=(10.0, 15.0),
            outputs={"root_com_vel_w": robot.root_com_vel_w},
            params={"velocity_range": ((-1.0, 1.0),) * 2 + ((0.0, 0.0),) * 4},
        ),
    },
)


@configclass
class X2DreamWaQEnvCfg(MDP2RLEnvCfg):
    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(
        dt=SIM_DT, render_interval=DECIMATION, physics=X2DreamWaQPhysicsCfg(), physics_material=GROUND_MATERIAL,
    )
    scene: X2DreamWaQSceneCfg = X2DreamWaQSceneCfg(num_envs=4096, env_spacing=2.5)
    decimation: int = DECIMATION
    task: mdp2.TaskCfg = TASK
