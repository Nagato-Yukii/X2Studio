"""DUET command generators, push perturbations and split position-target control."""

from __future__ import annotations

import torch
import warp as wp
from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2.eager import TermContext
from isaaclab_experimental.mdp2.rng import uniform
from isaaclab_experimental.mdp2.terms import Implementation, State, Term

from x2studio_rl.assets import (
    DUET_ACTION_SCALES,
    DUET_RL_JOINT_NAMES,
    DUET_UPPER_JOINT_NAMES,
)


@wp.func
def _moving(world: int, command: wp.array2d(dtype=float)) -> bool:
    return wp.length(wp.vec3f(command[world, 0], command[world, 1], command[world, 2])) > 0.1


def _moving_torch(command: torch.Tensor) -> torch.Tensor:
    return command.norm(dim=-1) > 0.1


def _write(dst, value, mask):
    """Update only active worlds, retaining the array bound at graph capture."""
    if mask is None:
        dst.copy_(value)
    else:
        dst.copy_(torch.where(mask[:, None] if dst.ndim == 2 else mask, value, dst))


@wp.func
def _velocity(
    world: int,
    command: wp.array2d(dtype=float),
    steps: wp.array(dtype=wp.int32),
    init_progress: float,
    ramp_steps: float,
    lin_vel_x: wp.vec2f,
    lin_vel_y: wp.vec2f,
    ang_vel_z: wp.vec2f,
    deadzone: float,
    rng: wp.int32,
):
    t = wp.min(init_progress + float(steps[world]) / ramp_steps, 1.0)
    scale = 0.5 + 0.5 * t
    if wp.randf(wp.rand_init(rng, 3)) < 0.20 + 0.10 * t:
        scale = 0.0
    vx = scale * wp.randf(wp.rand_init(rng, 0), lin_vel_x[0], lin_vel_x[1])
    vy = scale * wp.randf(wp.rand_init(rng, 1), lin_vel_y[0], lin_vel_y[1])
    wz = scale * wp.randf(wp.rand_init(rng, 2), ang_vel_z[0], ang_vel_z[1])
    if wp.abs(vx) < deadzone:
        vx = 0.0
    if wp.abs(vy) < deadzone:
        vy = 0.0
    if wp.abs(wz) < deadzone:
        wz = 0.0
    if wp.length(wp.vec3f(vx, vy, wz)) <= 0.1:
        vx = 0.0
        vy = 0.0
        wz = 0.0
    command[world, 0] = vx
    command[world, 1] = vy
    command[world, 2] = wz


def _velocity_torch(mask, command, steps, init_progress, ramp_steps, lin_vel_x, lin_vel_y, ang_vel_z, deadzone, rng):
    t = (init_progress + steps / ramp_steps).clamp_max(1.0)
    stand = uniform(rng, 0.0, 1.0, offset=3) < 0.20 + 0.10 * t
    scale = torch.where(stand, 0.0, 0.5 + 0.5 * t)
    vals = []
    for i, bounds in enumerate((lin_vel_x, lin_vel_y, ang_vel_z)):
        v = scale * uniform(rng, *bounds, offset=i)
        vals.append(torch.where(v.abs() < deadzone, 0.0, v))
    vel = torch.stack(vals, dim=1)
    vel = torch.where((vel.norm(dim=1, keepdim=True) <= 0.1), 0.0, vel)
    _write(command, vel, mask)


# Draw both modes so a velocity change between height resamples takes effect immediately.
@wp.func
def _select_height(
    world: int, command: wp.array2d(dtype=float), velocity: wp.array2d(dtype=float), heights: wp.array2d(dtype=float)
):
    command[world, 0] = heights[world, int(_moving(world, velocity))]


def _select_height_torch(mask, command, velocity, heights):
    _write(command[:, 0], torch.where(_moving_torch(velocity), heights[:, 1], heights[:, 0]), mask)


@wp.func
def _height(
    world: int,
    command: wp.array2d(dtype=float),
    velocity: wp.array2d(dtype=float),
    heights: wp.array2d(dtype=float),
    steps: wp.array(dtype=wp.int32),
    init_progress: float,
    ramp_steps: float,
    walk_range: wp.vec2f,
    rng: wp.int32,
):
    t = wp.min(init_progress + float(steps[world]) / ramp_steps, 1.0)
    nominal = wp.randf(wp.rand_init(rng, 0)) < 0.50 - 0.35 * t
    floor = wp.max(0.40, 0.58 - 0.18 * t)
    heights[world, 0] = wp.where(nominal, 0.65, wp.randf(wp.rand_init(rng, 1), floor, 0.65))
    heights[world, 1] = wp.where(nominal, walk_range[1], wp.randf(wp.rand_init(rng, 2), walk_range[0], walk_range[1]))
    _select_height(world, command, velocity, heights)


def _height_torch(mask, command, velocity, heights, steps, init_progress, ramp_steps, walk_range, rng):
    t = (init_progress + steps / ramp_steps).clamp_max(1.0)
    nominal = uniform(rng, 0.0, 1.0) < 0.50 - 0.35 * t
    floor = (0.58 - 0.18 * t).clamp_min(0.40)
    stand = floor + uniform(rng, 0.0, 1.0, offset=1) * (0.65 - floor)
    _write(heights[:, 0], torch.where(nominal, 0.65, stand), mask)
    _write(heights[:, 1], torch.where(nominal, walk_range[1], uniform(rng, *walk_range, offset=2)), mask)
    _select_height_torch(mask, command, velocity, heights)


# Re-latch on reset, on entry to standing and on a push (the event explicitly writes the same XY).
@wp.func
def _anchor(
    world: int,
    command: wp.array2d(dtype=float),
    root_link_pose_w: wp.array(dtype=wp.transformf),
    velocity: wp.array2d(dtype=float),
    was_moving: wp.array(dtype=float),
):
    pos = wp.transform_get_translation(root_link_pose_w[world])
    command[world, 0] = pos[0]
    command[world, 1] = pos[1]
    was_moving[world] = wp.where(_moving(world, velocity), 1.0, 0.0)


@wp.func
def _anchor_update(
    world: int,
    command: wp.array2d(dtype=float),
    root_link_pose_w: wp.array(dtype=wp.transformf),
    velocity: wp.array2d(dtype=float),
    was_moving: wp.array(dtype=float),
):
    if was_moving[world] > 0.5 or _moving(world, velocity):
        _anchor(world, command, root_link_pose_w, velocity, was_moving)


def _anchor_torch(mask, command, root_link_pose_w, velocity, was_moving):
    _write(command, root_link_pose_w[:, :2], mask)
    _write(was_moving, _moving_torch(velocity).float(), mask)


def _anchor_update_torch(mask, command, root_link_pose_w, velocity, was_moving):
    latch = (was_moving > 0.5) | _moving_torch(velocity)
    _anchor_torch(latch if mask is None else latch & mask, command, root_link_pose_w, velocity, was_moving)


@wp.func
def _push(
    world: int,
    root_com_vel_w: wp.array(dtype=wp.spatial_vectorf),
    root_link_pose_w: wp.array(dtype=wp.transformf),
    anchor: wp.array2d(dtype=float),
    was_moving: wp.array(dtype=float),
    steps: wp.array(dtype=wp.int32),
    init_progress: float,
    ramp_steps: float,
    rng: wp.int32,
):
    scale = 0.1 + 0.9 * wp.min(init_progress + float(steps[world]) / ramp_steps, 1.0)
    dv = wp.spatial_vectorf()
    pos = wp.transform_get_translation(root_link_pose_w[world])
    for i in range(2):
        dv[i] = scale * wp.randf(wp.rand_init(rng, i), -0.5, 0.5)
        if was_moving[world] < 0.5:
            anchor[world, i] = pos[i]
    root_com_vel_w[world] = root_com_vel_w[world] + dv


def _push_torch(mask, root_com_vel_w, root_link_pose_w, anchor, was_moving, steps, init_progress, ramp_steps, rng):
    scale = 0.1 + 0.9 * (init_progress + steps / ramp_steps).clamp_max(1.0)
    dv = scale[:, None] * uniform(rng, -0.5, 0.5, shape=(2,))
    _write(root_com_vel_w[:, :2], root_com_vel_w[:, :2] + dv, mask)
    _write(anchor, root_link_pose_w[:, :2], mask & (was_moving < 0.5))


# Safe upper-body workspace (rad) adapted to X2 Ultra, intersected with USD soft limits.
# Restricting shoulder_pitch upper bound (+0.8) and elbow upper bound (-0.25) avoids
# hyper-extended arms sweeping into the floor during 0.40 m squats.
UPPER_WORKSPACE_LIMITS: dict[str, tuple[float, float]] = {
    "waist_yaw_joint": (-0.785, 0.785),
    "waist_pitch_joint": (-0.785, 0.785),
    "left_shoulder_pitch_joint": (-2.0, 0.8),
    "right_shoulder_pitch_joint": (-2.0, 0.8),
    "left_shoulder_roll_joint": (-0.05, 1.50),
    "right_shoulder_roll_joint": (-1.50, 0.05),
    "left_shoulder_yaw_joint": (-1.0, 1.0),
    "right_shoulder_yaw_joint": (-1.0, 1.0),
    "left_elbow_joint": (-1.80, -0.05),
    "right_elbow_joint": (-1.80, -0.05),
    "left_wrist_yaw_joint": (-1.2, 1.2),
    "right_wrist_yaw_joint": (-1.2, 1.2),
    "left_wrist_pitch_joint": (-0.50, 0.50),
    "right_wrist_pitch_joint": (-0.50, 0.50),
    "left_wrist_roll_joint": (-0.65, 0.65),
    "right_wrist_roll_joint": (-0.65, 0.65),
    "head_yaw_joint": (-0.33, 0.33),
}

# Typical dual-arm forward carry / outstretched box-holding workspace (rad), sampled with carry_prob.
CARRY_WORKSPACE_LIMITS: dict[str, tuple[float, float]] = {
    "waist_yaw_joint": (-0.25, 0.25),
    "waist_pitch_joint": (-0.08, 0.22),
    "left_shoulder_pitch_joint": (-1.57, -1.05),
    "right_shoulder_pitch_joint": (-1.57, -1.05),
    "left_shoulder_roll_joint": (0.05, 0.25),
    "right_shoulder_roll_joint": (-0.25, -0.05),
    "left_shoulder_yaw_joint": (-0.20, 0.20),
    "right_shoulder_yaw_joint": (-0.20, 0.20),
    "left_elbow_joint": (-0.55, -0.05),
    "right_elbow_joint": (-0.55, -0.05),
    "left_wrist_yaw_joint": (-0.25, 0.25),
    "right_wrist_yaw_joint": (-0.25, 0.25),
    "left_wrist_pitch_joint": (-0.20, 0.20),
    "right_wrist_pitch_joint": (-0.20, 0.20),
    "left_wrist_roll_joint": (-0.20, 0.20),
    "right_wrist_roll_joint": (-0.20, 0.20),
    "head_yaw_joint": (-0.20, 0.20),
}


def _init_workspace(ctx: TermContext, **params):
    """Cache the USD soft limit intersection with X2 safe workspace and side of each joint."""
    ids = ctx.inputs["joint_ids"].long()
    names = [ctx.entity("joint_ids").joint_names[i] for i in ids.tolist()]
    limits = ctx.inputs["soft_joint_pos_limits"][:, ids].clone()
    carry_limits = limits.clone()
    for idx, name in enumerate(names):
        if name not in UPPER_WORKSPACE_LIMITS:
            raise ValueError(f"Missing workspace limit for DUET upper-body joint {name!r}")
        ws_lo, ws_hi = UPPER_WORKSPACE_LIMITS[name]
        limits[:, idx, 0] = limits[:, idx, 0].clamp_min(ws_lo)
        limits[:, idx, 1] = limits[:, idx, 1].clamp_max(ws_hi)
        c_lo, c_hi = CARRY_WORKSPACE_LIMITS.get(name, (ws_lo, ws_hi))
        carry_limits[:, idx, 0] = carry_limits[:, idx, 0].clamp_min(max(ws_lo, c_lo))
        carry_limits[:, idx, 1] = carry_limits[:, idx, 1].clamp_max(min(ws_hi, c_hi))
    lo, hi = limits.unbind(-1)
    carry_lo, carry_hi = carry_limits.unbind(-1)
    default = ctx.inputs["default_joint_pos"][:, ids]
    if not ((lo <= default) & (default <= hi)).all():
        raise ValueError("DUET upper body workspace must contain the default posture")
    ctx.state["lo"].copy_(lo)
    ctx.state["hi"].copy_(hi)
    ctx.state["carry_lo"].copy_(carry_lo)
    ctx.state["carry_hi"].copy_(carry_hi)
    groups = [0 if name.startswith("left_") else 1 if name.startswith("right_") else 2 for name in names]
    ctx.state["side"].copy_(torch.tensor(groups, device=limits.device))


@wp.func
def _sample_pose(
    world: int,
    command: wp.array2d(dtype=float),
    goal: wp.array2d(dtype=float),
    sampled: wp.array2d(dtype=float),
    traj_vel: wp.array2d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32),
    roll_id: wp.array(dtype=wp.int32),
    velocity: wp.array2d(dtype=float),
    default_joint_pos: wp.array2d(dtype=float),
    steps: wp.array(dtype=wp.int32),
    episode: wp.array(dtype=wp.int32),
    lo: wp.array2d(dtype=float),
    hi: wp.array2d(dtype=float),
    carry_lo: wp.array2d(dtype=float),
    carry_hi: wp.array2d(dtype=float),
    side: wp.array(dtype=float),
    clean: wp.array(dtype=float),
    enabled: wp.array(dtype=float),
    init_progress: float,
    ramp_steps: float,
    clean_env_ratio_init: float,
    clean_env_ratio: float,
    hold_prob: float,
    stationary_arm_prob: float,
    carry_prob: float,
    rng: wp.int32,
):
    t = wp.min(init_progress + float(steps[world]) / ramp_steps, 1.0)
    reset = episode[world] == 0
    if reset:
        clean_prob = clean_env_ratio_init + (clean_env_ratio - clean_env_ratio_init) * t
        clean[world] = wp.where(wp.randf(wp.rand_init(rng, 0)) < clean_prob, 1.0, 0.0)
    ratio = 0.15 + 0.85 * t
    hold = not reset and (enabled[world] > 0.5 or wp.randf(wp.rand_init(rng, 1)) < hold_prob)
    carry = wp.randf(wp.rand_init(rng, 4)) < carry_prob
    for j in range(joint_ids.shape[0]):
        i = joint_ids[j]
        rest = default_joint_pos[world, i]
        if reset:
            command[world, j] = rest
            traj_vel[world, j] = 0.0
        if i == roll_id[0] and _moving(world, velocity):
            sampled[world, j] = 0.0
        elif not hold:
            stationary = (not carry) and side[j] < 2.0 and wp.randf(wp.rand_init(rng, 2 + int(side[j]))) < stationary_arm_prob
            j_lo = wp.where(carry, carry_lo[world, j], lo[world, j])
            j_hi = wp.where(carry, carry_hi[world, j], hi[world, j])
            sample = wp.randf(wp.rand_init(rng, 5 + j), j_lo, j_hi)
            target = wp.where(clean[world] > 0.5, rest, rest + ratio * (sample - rest))
            sampled[world, j] = wp.where(stationary, command[world, j], target)
        goal[world, j] = sampled[world, j]


def _sample_pose_torch(
    mask,
    command,
    goal,
    sampled,
    traj_vel,
    joint_ids,
    roll_id,
    velocity,
    default_joint_pos,
    steps,
    episode,
    lo,
    hi,
    carry_lo,
    carry_hi,
    side,
    clean,
    enabled,
    init_progress,
    ramp_steps,
    clean_env_ratio_init,
    clean_env_ratio,
    hold_prob,
    stationary_arm_prob,
    carry_prob,
    rng,
):
    t = (init_progress + steps / ramp_steps).clamp_max(1.0)
    reset = episode == 0
    rest = default_joint_pos[:, joint_ids]
    clean_prob = clean_env_ratio_init + (clean_env_ratio - clean_env_ratio_init) * t
    _write(clean, (uniform(rng, 0.0, 1.0) < clean_prob).float(), mask & reset)
    _write(command, rest, mask & reset)
    _write(traj_vel, 0.0, mask & reset)
    ratio = 0.15 + 0.85 * t
    hold = ~reset & ((enabled > 0.5) | (uniform(rng, 0.0, 1.0, offset=1) < hold_prob))
    carry = uniform(rng, 0.0, 1.0, offset=4) < carry_prob
    stationary = (~carry[:, None]) & (side < 2) & (uniform(rng, 0.0, 1.0, (3,), offset=2)[:, side.long()] < stationary_arm_prob)
    j_lo = torch.where(carry[:, None], carry_lo, lo)
    j_hi = torch.where(carry[:, None], carry_hi, hi)
    sample = j_lo + uniform(rng, 0.0, 1.0, (len(joint_ids),), offset=5) * (j_hi - j_lo)
    target = torch.where(clean[:, None] > 0.5, rest, rest + ratio[:, None] * (sample - rest))
    target = torch.where(hold[:, None], sampled, torch.where(stationary, command, target))
    _write(sampled, torch.where(_moving_torch(velocity)[:, None] & (joint_ids == roll_id[0]), 0.0, target), mask)
    _write(goal, sampled, mask)


# The half-step correction in braking speed bounds the discrete stopping distance.
@wp.func
def _advance_pose(
    world: int,
    command: wp.array2d(dtype=float),
    goal: wp.array2d(dtype=float),
    sampled: wp.array2d(dtype=float),
    traj_vel: wp.array2d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32),
    roll_id: wp.array(dtype=wp.int32),
    velocity: wp.array2d(dtype=float),
    steps: wp.array(dtype=wp.int32),
    lo: wp.array2d(dtype=float),
    hi: wp.array2d(dtype=float),
    external: wp.array2d(dtype=float),
    enabled: wp.array(dtype=float),
    init_progress: float,
    ramp_steps: float,
    dt: float,
    vmax_init: float,
    vmax: float,
    amax_init: float,
    amax: float,
):
    t = wp.min(init_progress + float(steps[world]) / ramp_steps, 1.0)
    v_lim = vmax_init + (vmax - vmax_init) * t
    a_lim = amax_init + (amax - amax_init) * t
    h = 0.5 * a_lim * dt
    for j in range(joint_ids.shape[0]):
        target = wp.where(enabled[world] > 0.5, external[world, j], sampled[world, j])
        if joint_ids[j] == roll_id[0] and _moving(world, velocity):
            sampled[world, j] = 0.0
            target = 0.0
        goal[world, j] = wp.clamp(target, lo[world, j], hi[world, j])
        pos = command[world, j]
        vel = traj_vel[world, j]
        err = goal[world, j] - pos
        speed = wp.sqrt(h * h + 2.0 * a_lim * wp.abs(err)) - h
        desired = wp.sign(err) * wp.min(v_lim, wp.min(speed, wp.abs(err) / dt))
        vel += wp.clamp(desired - vel, -a_lim * dt, a_lim * dt)
        next_pos = wp.clamp(pos + dt * vel, lo[world, j], hi[world, j])
        command[world, j] = next_pos
        traj_vel[world, j] = (next_pos - pos) / dt


def _advance_pose_torch(
    mask,
    command,
    goal,
    sampled,
    traj_vel,
    joint_ids,
    roll_id,
    velocity,
    steps,
    lo,
    hi,
    external,
    enabled,
    init_progress,
    ramp_steps,
    dt,
    vmax_init,
    vmax,
    amax_init,
    amax,
):
    t = (init_progress + steps / ramp_steps).clamp_max(1.0)[:, None]
    v_lim = vmax_init + (vmax - vmax_init) * t
    a_lim = amax_init + (amax - amax_init) * t
    target = torch.where(enabled[:, None] > 0.5, external, sampled)
    gated = _moving_torch(velocity)[:, None] & (joint_ids == roll_id[0])
    _write(sampled, torch.where(gated, 0.0, sampled), mask)
    _write(goal, torch.where(gated, 0.0, target).clamp(lo, hi), mask)
    err = goal - command
    h = 0.5 * a_lim * dt
    speed = torch.sqrt(h * h + 2.0 * a_lim * err.abs()) - h
    desired = err.sign() * torch.minimum(torch.minimum(speed, v_lim), err.abs() / dt)
    vel = traj_vel + (desired - traj_vel).clamp(-a_lim * dt, a_lim * dt)
    next_pos = (command + dt * vel).clamp(lo, hi)
    _write(traj_vel, (next_pos - command) / dt, mask)
    _write(command, next_pos, mask)


def set_external_target(env, target: torch.Tensor | None) -> None:
    """Inject a 17-vector or N×17 absolute goal in entity order until cleared with None.

    Pass the unwrapped environment. Bounds, waist-roll gating and the speed and
    acceleration limits still apply. Writes update the captured buffers in place.
    """
    arrays = env.state.arrays
    if target is not None:
        buf = arrays[mdp2.term_state("commands.upper_body_pose", "external")].torch
        if target.shape not in (buf.shape[1:], buf.shape) or not target.isfinite().all():
            raise ValueError(f"Expected a finite external pose of shape {buf.shape[1:]} or {buf.shape}")
        buf.copy_(target.detach())
    arrays[mdp2.term_state("commands.upper_body_pose", "enabled")].torch.fill_(float(target is not None))


@wp.func
def _apply_pose(
    world: int,
    joint_pos_target: wp.array2d(dtype=float),
    pose: wp.array2d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32),
    dummy: wp.array(dtype=wp.int32),
):
    for j in range(joint_ids.shape[0]):
        joint_pos_target[world, joint_ids[j]] = pose[world, j]
    joint_pos_target[world, dummy[0]] = 0.0


def _apply_pose_torch(mask, joint_pos_target, pose, joint_ids, dummy, **kwargs):
    if mask is None:
        joint_pos_target[:, joint_ids] = pose
        joint_pos_target.index_fill_(1, dummy.long(), 0.0)
    else:
        joint_pos_target[:, joint_ids] = torch.where(mask[:, None], pose, joint_pos_target[:, joint_ids])
        joint_pos_target[:, dummy] = torch.where(mask[:, None], 0.0, joint_pos_target[:, dummy])


_robot = mdp2.Entity("robot")
_upper = _robot.joints(*DUET_UPPER_JOINT_NAMES)
_STEPS_PER_ITER = 24

COMMANDS = {
    "base_velocity": mdp2.Command(
        Term(warp=_velocity, torch=_velocity_torch, shape=("worlds", 3), random=True),
        inputs={"steps": mdp2.steps},
        params={
            "init_progress": 0.0,
            "ramp_steps": float(6000 * _STEPS_PER_ITER),
            "lin_vel_x": (-0.8, 1.0),
            "lin_vel_y": (-0.35, 0.35),
            "ang_vel_z": (-1.0, 1.0),
            "deadzone": 0.08,
        },
        resampling_time_range=(3.0, 8.0),
    ),
    "base_height": mdp2.Command(
        Term(
            warp=Implementation(_height, update=_select_height),
            torch=Implementation(_height_torch, update=_select_height_torch),
            shape=("worlds", 1),
            random=True,
            state={"heights": State(("worlds", 2))},
        ),
        inputs={"steps": mdp2.steps, "velocity": mdp2.commands.base_velocity},
        params={"init_progress": 0.0, "ramp_steps": float(6000 * _STEPS_PER_ITER), "walk_range": (0.50, 0.60)},
        resampling_time_range=(3.0, 8.0),
    ),
    "idle_anchor": mdp2.Command(
        Term(
            warp=Implementation(_anchor, update=_anchor_update),
            torch=Implementation(_anchor_torch, update=_anchor_update_torch),
            shape=("worlds", 2),
            state={"was_moving": State()},
        ),
        inputs={"velocity": mdp2.commands.base_velocity, "root_link_pose_w": _robot.root_link_pose_w},
    ),
    "upper_body_pose": mdp2.Command(
        Term(
            init=_init_workspace,
            warp=Implementation(_sample_pose, update=_advance_pose),
            torch=Implementation(_sample_pose_torch, update=_advance_pose_torch),
            shape=("worlds", "joint_ids"),
            random=True,
            state={
                "goal": State(("worlds", "joint_ids")),
                "sampled": State(("worlds", "joint_ids")),
                "traj_vel": State(("worlds", "joint_ids")),
                "clean": State(),
                "lo": State(("worlds", "joint_ids"), persistent=True),
                "hi": State(("worlds", "joint_ids"), persistent=True),
                "carry_lo": State(("worlds", "joint_ids"), persistent=True),
                "carry_hi": State(("worlds", "joint_ids"), persistent=True),
                "side": State(("joint_ids",), persistent=True),
                "external": State(("worlds", "joint_ids"), persistent=True),
                "enabled": State(persistent=True),
            },
        ),
        inputs={
            "joint_ids": _upper,
            "roll_id": _robot.joints("waist_roll_joint"),
            "default_joint_pos": _robot.default_joint_pos,
            "soft_joint_pos_limits": _robot.soft_joint_pos_limits,
            "velocity": mdp2.commands.base_velocity,
            "steps": mdp2.steps,
            "episode": mdp2.episode_length,
        },
        params={
            "init_progress": 0.0,
            "dt": mdp2.step_dt,
            "vmax_init": 0.5,
            "vmax": 1.2,
            "amax_init": 1.5,
            "amax": 4.0,
            "hold_prob": 0.45,
            "stationary_arm_prob": 0.35,
            "carry_prob": 0.20,
            "clean_env_ratio_init": 0.45,
            "clean_env_ratio": 0.25,
            "ramp_steps": float(6000 * _STEPS_PER_ITER),
        },
        resampling_time_range=(3.0, 6.0),
    ),
}

ACTIONS = {
    "joint_pos": mdp2.DirectAction(
        target=_robot.joint_pos_target,
        subset=_robot.joints(*DUET_RL_JOINT_NAMES),
        scale={f"^{name}$": val for name, val in DUET_ACTION_SCALES.items()},
        offset=_robot.default_joint_pos,
        rate=mdp2.ActionRate.CONTROL,
    ),
    "upper_body_pose": mdp2.Action(
        Term(warp=_apply_pose, torch=_apply_pose_torch, shape=("worlds", 0)),
        inputs={"pose": mdp2.commands.upper_body_pose, "joint_ids": _upper, "dummy": _robot.joints("head_pitch_joint")},
        outputs={"joint_pos_target": _robot.joint_pos_target},
        rate=mdp2.ActionRate.CONTROL,
    ),
}

EVENTS = {
    "push_robot": mdp2.Event(
        Term(warp=_push, torch=_push_torch, random=True),
        inputs={
            "steps": mdp2.steps,
            "root_link_pose_w": _robot.root_link_pose_w,
            "was_moving": mdp2.term_state("commands.idle_anchor", "was_moving"),
        },
        outputs={"root_com_vel_w": _robot.root_com_vel_w, "anchor": mdp2.commands.idle_anchor},
        params={"init_progress": 0.0, "ramp_steps": float(5000 * _STEPS_PER_ITER)},
        mode=mdp2.EventMode.INTERVAL,
        interval_range_s=(4.0, 7.0),
    ),
}
