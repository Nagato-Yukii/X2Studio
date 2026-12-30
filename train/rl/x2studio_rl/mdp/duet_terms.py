"""DUET policy phase and reward terms, using the pelvis as the floating base."""

import torch
import warp as wp
from isaaclab.utils import math as math_utils
from isaaclab.utils.warp.math import yaw_quat
from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import State, Term, TermContext
from isaaclab_experimental.mdp2.mdp.observations import (
    projected_gravity_b,
    projected_gravity_torch,
)
from isaaclab_experimental.mdp2.terms import Implementation

from x2studio_rl.assets.x2_ultra import (
    DUET_RL_JOINT_NAMES,
    FOOT_COLLISION_SPHERES,
    FOOT_SOLE_OFFSET_Z,
    FOOT_SOLE_REF_LOCAL,
)

from .duet_commands import _moving, _moving_torch
from .terms import _foot_min_clearance_torch, _foot_min_clearance_wp


@wp.func
def _track_base_height(
    world: int,
    root: wp.array(dtype=wp.transformf),
    poses: wp.array2d(dtype=wp.transformf),
    feet: wp.array(dtype=wp.int32),
    height: wp.array2d(dtype=float),
) -> float:
    z = (
        wp.min(
            wp.transform_get_translation(poses[world, feet[0]])[2],
            wp.transform_get_translation(poses[world, feet[1]])[2],
        )
        - FOOT_SOLE_OFFSET_Z
    )
    return wp.exp(-4.0 * wp.abs(wp.transform_get_translation(root[world])[2] - z - height[world, 0]))


def _track_base_height_torch(root, poses, feet, height):
    z = poses[:, feet, 2].amin(1) - FOOT_SOLE_OFFSET_Z
    return (-4.0 * (root[:, 2] - z - height[:, 0]).abs()).exp()


@wp.func
def _base_height_below_minimum(
    world: int,
    root: wp.array(dtype=wp.transformf),
    poses: wp.array2d(dtype=wp.transformf),
    feet: wp.array(dtype=wp.int32),
    minimum_height: float,
) -> bool:
    z = (
        wp.min(
            wp.transform_get_translation(poses[world, feet[0]])[2],
            wp.transform_get_translation(poses[world, feet[1]])[2],
        )
        - FOOT_SOLE_OFFSET_Z
    )
    return (wp.transform_get_translation(root[world])[2] - z) < minimum_height


def _base_height_below_minimum_torch(root, poses, feet, *, minimum_height: float = 0.25):
    z = poses[:, feet, 2].amin(1) - FOOT_SOLE_OFFSET_Z
    return (root[:, 2] - z) < minimum_height


base_height_below_minimum = Term(torch=_base_height_below_minimum_torch, warp=_base_height_below_minimum)


@wp.func
def _pelvis_orientation_l2(
    world: int,
    root: wp.array(dtype=wp.transformf),
    gravity: wp.array(dtype=wp.vec3f),
    height: wp.array2d(dtype=float),
) -> float:
    g = projected_gravity_b(world, root, gravity)
    scale = 0.3 + 0.7 * wp.clamp((height[world, 0] - 0.40) / 0.12, 0.0, 1.0)
    return scale * (g[0] * g[0] + g[1] * g[1])


def _pelvis_orientation_l2_torch(root, gravity, height):
    g = projected_gravity_torch(root, gravity)
    scale = 0.3 + 0.7 * ((height[:, 0] - 0.40) / 0.12).clamp(0, 1)
    return scale * g[:, :2].square().sum(1)


def _init_posture(ctx: TermContext):
    # Columns are std_standing, std_walking and std_squatting in radians.
    tolerances = {
        "hip_pitch": (1.60, 0.50, 3.00),
        "hip_roll": (0.05, 0.15, 0.05),
        "hip_yaw": (0.05, 0.15, 0.05),
        "knee": (1.60, 0.50, 3.00),
        "ankle_pitch": (0.80, 0.15, 1.50),
        "ankle_roll": (0.05, 0.10, 0.05),
        "waist_roll": (0.05, 0.15, 0.05),
    }
    names = ctx.entity("joint_ids").joint_names
    keys = [
        names[j].removeprefix("left_").removeprefix("right_").removesuffix("_joint")
        for j in ctx.inputs["joint_ids"].tolist()
    ]
    std = ctx.state["std"]
    std.copy_(std.new_tensor([tolerances[k] for k in keys]))


@wp.func
def _variable_posture(
    world: int,
    command: wp.array2d(dtype=float),
    height: wp.array2d(dtype=float),
    joint_pos: wp.array2d(dtype=float),
    default_joint_pos: wp.array2d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32),
    std: wp.array2d(dtype=float),
) -> float:
    mode = int(_moving(world, command))
    squat = wp.clamp((0.60 - height[world, 0]) / 0.20, 0.0, 1.0)
    cost = float(0.0)  # noqa: UP018 - mutable Warp loop accumulator
    for k in range(joint_ids.shape[0]):
        j = joint_ids[k]
        sigma = wp.lerp(std[k, mode], std[k, 2], squat)
        error = (joint_pos[world, j] - default_joint_pos[world, j]) / sigma
        cost += error * error
    return wp.exp(-cost / float(joint_ids.shape[0]))


def _variable_posture_torch(command, height, joint_pos, default_joint_pos, joint_ids, std):
    sigma = torch.where(_moving_torch(command)[:, None], std[:, 1], std[:, 0])
    sigma = torch.lerp(sigma, std[:, 2], ((0.60 - height) / 0.20).clamp(0, 1))
    error = (joint_pos[:, joint_ids] - default_joint_pos[:, joint_ids]) / sigma
    return (-error.square().mean(1)).exp()


@wp.func
def _idle_base_motion(
    world: int,
    velocity: wp.array(dtype=wp.spatial_vectorf),
    command: wp.array2d(dtype=float),
) -> float:
    v = velocity[world]
    return wp.where(_moving(world, command), 0.0, v[0] * v[0] + v[1] * v[1] + 0.5 * v[5] * v[5])


def _idle_base_motion_torch(velocity, command):
    cost = velocity[:, :2].square().sum(1) + 0.5 * velocity[:, 5].square()
    return torch.where(_moving_torch(command), 0.0, cost)


@wp.func
def _idle_position_anchor(
    world: int,
    root: wp.array(dtype=wp.transformf),
    command: wp.array2d(dtype=float),
    anchor: wp.array2d(dtype=float),
) -> float:
    delta = wp.vec2f(
        wp.transform_get_translation(root[world])[0] - anchor[world, 0],
        wp.transform_get_translation(root[world])[1] - anchor[world, 1],
    )
    return wp.where(_moving(world, command), 0.0, wp.clamp(wp.length(delta) - 0.025, 0.0, 1.0))


def _idle_position_anchor_torch(root, command, anchor):
    drift = ((root[:, :2] - anchor).norm(dim=1) - 0.025).clamp(0, 1)
    return torch.where(_moving_torch(command), 0.0, drift)


@wp.func
def _idle_feet_still(
    world: int,
    command: wp.array2d(dtype=float),
    velocity: wp.array2d(dtype=wp.spatial_vectorf),
    feet: wp.array(dtype=wp.int32),
    contact: wp.array2d(dtype=float),
    sensors: wp.array(dtype=wp.int32),
) -> float:
    cost = float(0.0)  # noqa: UP018 - mutable Warp loop accumulator
    for i in range(2):
        v = velocity[world, feet[i]]
        cost += wp.length(wp.vec2f(v[0], v[1])) + float(contact[world, sensors[i]] <= 0.0)
    return wp.where(_moving(world, command), 0.0, cost)


def _idle_feet_still_torch(command, velocity, feet, contact, sensors):
    cost = velocity[:, feet, :2].norm(dim=-1).sum(1) + (contact[:, sensors] <= 0).sum(1)
    return torch.where(_moving_torch(command), 0.0, cost)


def _init_support(ctx: TermContext):
    # Startup randomization changes both the mass fractions and each local CoM.
    data = ctx.entity("all_body_ids").data
    ids = ctx.inputs["all_body_ids"]
    mass = data.body_mass.torch[:, ids]
    ctx.state["mass_fraction"].copy_(mass / mass.sum(1, keepdim=True))
    ctx.state["local_com"].copy_(data.body_com_pos_b.torch[:, ids])
    ctx.state["sole"].copy_(mass.new_tensor(FOOT_SOLE_REF_LOCAL))


_HALF_LENGTH = (
    max(x + r for x, y, z, r in FOOT_COLLISION_SPHERES) - min(x - r for x, y, z, r in FOOT_COLLISION_SPHERES)
) * 0.5
_HALF_WIDTH = max(abs(y) + r for x, y, z, r in FOOT_COLLISION_SPHERES)


@wp.func
def _com_support_region(
    world: int,
    command: wp.array2d(dtype=float),
    root: wp.array(dtype=wp.transformf),
    poses: wp.array2d(dtype=wp.transformf),
    feet: wp.array(dtype=wp.int32),
    all_body_ids: wp.array(dtype=wp.int32),
    contact: wp.array2d(dtype=float),
    sensors: wp.array(dtype=wp.int32),
    mass_fraction: wp.array2d(dtype=float),
    local_com: wp.array3d(dtype=float),
    sole: wp.array(dtype=float),
) -> float:
    if contact[world, sensors[0]] <= 0.0 or contact[world, sensors[1]] <= 0.0:
        return 0.0
    ref = wp.vec3f(sole[0], sole[1], sole[2])
    a = wp.transform_point(poses[world, feet[0]], ref)
    b = wp.transform_point(poses[world, feet[1]], ref)
    midpoint = (a + b) * 0.5
    delta = wp.vec3f(0.0)
    for i in range(all_body_ids.shape[0]):
        c = wp.vec3f(local_com[world, i, 0], local_com[world, i, 1], local_com[world, i, 2])
        delta += mass_fraction[world, i] * (wp.transform_point(poses[world, all_body_ids[i]], c) - midpoint)
    q = yaw_quat(wp.transform_get_rotation(root[world]))
    d = wp.quat_rotate_inv(q, delta)
    span = wp.quat_rotate_inv(q, a - b)
    dx = d[0] / (_HALF_LENGTH + 0.5 * wp.abs(span[0]))
    dy = d[1] / (_HALF_WIDTH + 0.5 * wp.abs(span[1]))
    r = wp.length(wp.vec2f(dx, dy))
    excess = wp.max(0.0, r - 0.5)
    cost = excess * excess + 2.0 * wp.max(0.0, r - 1.0)
    return wp.where(_moving(world, command), 0.25 * cost, cost)


def _com_support_region_torch(
    command, root, poses, feet, all_body_ids, contact, sensors, mass_fraction, local_com, sole
):
    foot_pose = poses[:, feet]
    refs = foot_pose[..., :3] + math_utils.quat_apply(foot_pose[..., 3:], sole.expand_as(foot_pose[..., :3]))
    com = poses[:, all_body_ids, :3] + math_utils.quat_apply(poses[:, all_body_ids, 3:], local_com)
    delta = ((com - refs.mean(1, keepdim=True)) * mass_fraction[..., None]).sum(1)
    q = math_utils.yaw_quat(root[:, 3:])
    d = math_utils.quat_apply_inverse(q, delta)
    span = math_utils.quat_apply_inverse(q, refs[:, 0] - refs[:, 1]).abs()
    dx = d[:, 0] / (_HALF_LENGTH + 0.5 * span[:, 0])
    dy = d[:, 1] / (_HALF_WIDTH + 0.5 * span[:, 1])
    r = (dx.square() + dy.square()).sqrt()
    cost = (r - 0.5).relu().square() + 2.0 * (r - 1.0).relu()
    double_support = (contact[:, sensors] > 0).all(1)
    return cost * double_support * torch.where(_moving_torch(command), 0.25, 1.0)


# Current contact sample in the world frame. Keep feet and axes contiguous
# within each sample of the term-stacked critic history.
@wp.func
def _air_times(
    world: int,
    index: int,
    current_air_time: wp.array2d(dtype=float),
    sensor_ids: wp.array(dtype=wp.int32),
) -> float:
    return current_air_time[world, sensor_ids[index]]


@wp.func
def _contacts(
    world: int,
    index: int,
    history: wp.array3d(dtype=wp.vec3f),
    sensor_ids: wp.array(dtype=wp.int32),
) -> float:
    return wp.where(wp.length(history[world, 0, sensor_ids[index]]) > 1.0, 1.0, 0.0)


@wp.func
def _log_forces(
    world: int,
    index: int,
    history: wp.array3d(dtype=wp.vec3f),
    sensor_ids: wp.array(dtype=wp.int32),
) -> float:
    force = history[world, 0, sensor_ids[index // 3]][index % 3]
    return wp.sign(force) * wp.log(1.0 + wp.abs(force))


def _log_forces_torch(history, sensor_ids):
    forces = history[:, 0, sensor_ids].flatten(1)
    return forces.sign() * forces.abs().log1p()


air_times = Term(
    warp=_air_times,
    torch=lambda current_air_time, sensor_ids: current_air_time[:, sensor_ids],
    shape=("worlds", "sensor_ids"),
)
contacts = Term(
    warp=_contacts,
    torch=lambda history, sensor_ids: (history[:, 0, sensor_ids].norm(dim=-1) > 1.0).float(),
    shape=("worlds", "sensor_ids"),
)
log_forces = Term(warp=_log_forces, torch=_log_forces_torch, shape=("worlds", 6))


# Integer phase avoids left/right contact disagreement at cycle boundaries (40 steps = 0.80 s).
_PERIOD = 40


@wp.func
def _gait_phase(
    world: int,
    index: int,
    command: wp.array2d(dtype=float),
    steps: wp.array(dtype=wp.int32),
) -> float:
    if not _moving(world, command):
        return 0.0
    angle = 2.0 * wp.pi * float(steps[world] % _PERIOD) / float(_PERIOD)
    return wp.where(index == 0, wp.sin(angle), wp.cos(angle))


def _gait_phase_torch(command, steps):
    angle = 2.0 * torch.pi * (steps % _PERIOD).float() / _PERIOD
    return torch.stack((angle.sin(), angle.cos()), dim=1) * _moving_torch(command)[:, None]


@wp.func
def _feet_gait(
    world: int,
    command: wp.array2d(dtype=float),
    steps: wp.array(dtype=wp.int32),
    contact: wp.array2d(dtype=float),
    left: wp.array(dtype=wp.int32),
    right: wp.array(dtype=wp.int32),
) -> float:
    phase = float(steps[world] % _PERIOD) / float(_PERIOD)
    a = (contact[world, left[0]] > 0.0) == (phase < 0.56)
    b = (contact[world, right[0]] > 0.0) == ((phase + 0.5) % 1.0 < 0.56)
    return wp.where(_moving(world, command), 0.5 * (float(a) + float(b)), 0.0)


def _feet_gait_torch(command, steps, contact, left, right):
    phase = (steps % _PERIOD).float() / _PERIOD
    a = (contact[:, left][:, 0] > 0) == (phase < 0.56)
    b = (contact[:, right][:, 0] > 0) == ((phase + 0.5) % 1.0 < 0.56)
    return 0.5 * (a.float() + b.float()) * _moving_torch(command)


@wp.func
def _feet_air_time(
    world: int,
    command: wp.array2d(dtype=float),
    air: wp.array2d(dtype=float),
    contact: wp.array2d(dtype=float),
    sensors: wp.array(dtype=wp.int32),
) -> float:
    a = sensors[0]
    b = sensors[1]
    if not _moving(world, command) or ((contact[world, a] > 0.0) == (contact[world, b] > 0.0)):
        return 0.0
    t = wp.min(wp.max(contact[world, a], air[world, a]), wp.max(contact[world, b], air[world, b]))
    return wp.max(0.0, 0.30 - wp.abs(0.30 - t))


def _feet_air_time_torch(command, air, contact, sensors):
    single_stance = (contact[:, sensors] > 0).sum(1) == 1
    t = torch.maximum(contact[:, sensors], air[:, sensors]).amin(1)
    return (0.30 - (0.30 - t).abs()).relu() * single_stance * _moving_torch(command)


@wp.func
def _feet_clearance_swing(
    world: int,
    command: wp.array2d(dtype=float),
    poses: wp.array2d(dtype=wp.transformf),
    feet: wp.array(dtype=wp.int32),
    velocity: wp.array2d(dtype=wp.spatial_vectorf),
    history: wp.array3d(dtype=float),
) -> float:
    if not _moving(world, command):
        return 0.0
    cost = float(0.0)  # noqa: UP018 - mutable Warp loop accumulator
    for i in range(2):
        if history[world, 0, i] <= 1.0:
            v = velocity[world, feet[i]]
            h = _foot_min_clearance_wp(poses[world, feet[i]])
            cost += wp.abs(h - 0.065) * wp.length(wp.vec2f(v[0], v[1]))
    return cost


def _feet_clearance_swing_torch(command, poses, feet, velocity, history):
    h = _foot_min_clearance_torch(poses[:, feet])
    cost = (h - 0.065).abs() * velocity[:, feet, :2].norm(dim=-1)
    return (cost * (history[:, 0] <= 1.0)).sum(1) * _moving_torch(command)


@wp.func
def _feet_force(world: int, history: wp.array3d(dtype=float), threshold: float) -> float:
    peak = float(0.0)  # noqa: UP018 - mutable Warp loop accumulator
    for t in range(history.shape[1]):
        peak = wp.max(peak, wp.length(wp.vec2f(history[world, t, 0], history[world, t, 1])))
    return wp.clamp(peak - threshold, 0.0, 10000.0)


def _feet_force_torch(history, threshold):
    return (history.norm(dim=-1).amax(1) - threshold).clamp(0, 10000)


@wp.func
def _action_smoothness_l2(
    world: int,
    actions: wp.array2d(dtype=float),
    previous: wp.array2d(dtype=float),
    older: wp.array2d(dtype=float),
) -> float:
    cost = float(0.0)  # noqa: UP018 - mutable Warp loop accumulator
    for k in range(actions.shape[1]):
        diff = actions[world, k] - 2.0 * previous[world, k] + older[world, k]
        cost += diff * diff
    return cost


@wp.func
def _advance_actions(
    world: int,
    actions: wp.array2d(dtype=float),
    previous: wp.array2d(dtype=float),
    older: wp.array2d(dtype=float),
):
    for k in range(actions.shape[1]):
        older[world, k] = previous[world, k]
        previous[world, k] = actions[world, k]


def _advance_actions_torch(actions, previous, older):
    older.copy_(previous)
    previous.copy_(actions)


action_smoothness_l2 = Term(
    torch=Implementation(
        compute=lambda actions, previous, older: (actions - 2.0 * previous + older).square().sum(1),
        update=_advance_actions_torch,
    ),
    warp=Implementation(compute=_action_smoothness_l2, update=_advance_actions),
    state={"previous": State(("worlds", "actions")), "older": State(("worlds", "actions"))},
)
variable_posture = Term(
    torch=_variable_posture_torch,
    warp=_variable_posture,
    init=_init_posture,
    state={"std": State(("joint_ids", 3), persistent=True)},
)
com_support_region = Term(
    torch=_com_support_region_torch,
    warp=_com_support_region,
    init=_init_support,
    init_after_startup=True,
    state={
        "mass_fraction": State(("worlds", "all_body_ids"), persistent=True),
        "local_com": State(("worlds", "all_body_ids", 3), persistent=True),
        "sole": State((3,), persistent=True),
    },
)

_robot = mdp2.Entity("robot")
_sensor = mdp2.Entity("contact_forces")
_command = mdp2.commands.base_velocity
_height = mdp2.commands.base_height
_feet = _robot.bodies(".*_ankle_roll_link")
_foot_pose = {"poses": _robot.body_link_pose_w, "feet": _feet}
_foot_contacts = {"contact": _sensor.current_contact_time, "sensors": _sensor.bodies(".*_ankle_roll_link")}
_clock = {"command": _command, "steps": mdp2.episode_length}
_history = mdp2.quantities.ground_force_history

GAIT_PHASE = mdp2.Observation(
    Term(torch=_gait_phase_torch, warp=_gait_phase, shape=("worlds", 2)),
    inputs=_clock,
    history_length=5,
)

REWARDS = {
    "track_base_height": mdp2.Reward(
        Term(torch=_track_base_height_torch, warp=_track_base_height),
        {**_foot_pose, "root": _robot.root_link_pose_w, "height": _height},
        weight=2.0,
    ),
    "pelvis_orientation_l2": mdp2.Reward(
        Term(torch=_pelvis_orientation_l2_torch, warp=_pelvis_orientation_l2),
        {"root": _robot.root_link_pose_w, "gravity": mdp2.Entity("scene").gravity_w, "height": _height},
        weight=-2.5,
    ),
    "variable_posture": mdp2.Reward(
        variable_posture,
        {
            "command": _command,
            "height": _height,
            "joint_pos": _robot.joint_pos,
            "default_joint_pos": _robot.default_joint_pos,
            "joint_ids": _robot.joints(*DUET_RL_JOINT_NAMES),
        },
        weight=1.0,
    ),
    "idle_base_motion": mdp2.Reward(
        Term(torch=_idle_base_motion_torch, warp=_idle_base_motion),
        {"command": _command, "velocity": _robot.root_com_vel_w},
        weight=-1.0,
    ),
    "idle_position_anchor": mdp2.Reward(
        Term(torch=_idle_position_anchor_torch, warp=_idle_position_anchor),
        {"command": _command, "root": _robot.root_link_pose_w, "anchor": mdp2.commands.idle_anchor},
        weight=-5.0,
    ),
    "idle_feet_still": mdp2.Reward(
        Term(torch=_idle_feet_still_torch, warp=_idle_feet_still),
        {**_foot_contacts, "command": _command, "velocity": _robot.body_com_vel_w, "feet": _feet},
        weight=-0.25,
    ),
    "com_support_region": mdp2.Reward(
        com_support_region,
        {
            **_foot_pose,
            **_foot_contacts,
            "command": _command,
            "root": _robot.root_link_pose_w,
            "all_body_ids": _robot.bodies(".*"),
        },
        weight=-1.0,
    ),
    "feet_gait": mdp2.Reward(
        Term(torch=_feet_gait_torch, warp=_feet_gait),
        {
            **_clock,
            "contact": _sensor.current_contact_time,
            "left": _sensor.bodies("left_ankle_roll_link"),
            "right": _sensor.bodies("right_ankle_roll_link"),
        },
        weight=0.5,
    ),
    "feet_air_time": mdp2.Reward(
        Term(torch=_feet_air_time_torch, warp=_feet_air_time),
        {**_foot_contacts, "command": _command, "air": _sensor.current_air_time},
        weight=0.5,
    ),
    "feet_clearance_swing": mdp2.Reward(
        Term(torch=_feet_clearance_swing_torch, warp=_feet_clearance_swing),
        {**_foot_pose, "command": _command, "velocity": _robot.body_com_vel_w, "history": _history},
        weight=-1.0,
    ),
    "feet_force": mdp2.Reward(
        Term(torch=_feet_force_torch, warp=_feet_force),
        {"history": _history},
        params={"threshold": 420.0},
        weight=-0.003,
    ),
    "action_smoothness_l2": mdp2.Reward(action_smoothness_l2, {"actions": mdp2.last_action}, weight=-0.02),
}
