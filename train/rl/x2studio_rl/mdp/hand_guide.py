"""MDP2 terms for zero-command hand-guided compliance locomotion (`X2-Walk-v0`).

Preserves CUDA graph capturability (``env.is_captured == True``) and exact sagittal mirror
symmetry for compatibility with ``RslRlSymmetryCfg`` mirror loss.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import warp as wp

from isaaclab.utils import math as math_utils
from isaaclab_experimental.mdp2.eager import TermContext
from isaaclab_experimental.mdp2.rng import uniform
from isaaclab_experimental.mdp2.terms import Implementation, State, Term


# ---------------------------------------------------------------------------
# task_split_command (deterministic permanent world split: 0=cmd_walk, 1=hand_pull)
# ---------------------------------------------------------------------------


@wp.func
def _task_split_command(world: int, command: wp.array2d(dtype=float), rel_pull_envs: float):
    n_worlds = command.shape[0]
    n_cmd = int(wp.rint((1.0 - rel_pull_envs) * float(n_worlds)))
    if rel_pull_envs > 0.0 and rel_pull_envs < 1.0 and n_worlds >= 2:
        n_cmd = wp.clamp(n_cmd, 1, n_worlds - 1)
    command[world, 0] = wp.where(world >= n_cmd, 1.0, 0.0)


def _task_split_command_torch(
    mask: torch.Tensor,
    command: torch.Tensor,
    *,
    rel_pull_envs: float,
) -> None:
    n_worlds = command.shape[0]
    n_cmd = int(round((1.0 - rel_pull_envs) * n_worlds))
    if 0.0 < rel_pull_envs < 1.0 and n_worlds >= 2:
        n_cmd = max(1, min(n_worlds - 1, n_cmd))
    ids = torch.arange(n_worlds, device=command.device)
    flag = (ids >= n_cmd).to(command.dtype)[:, None]
    command.copy_(torch.where(mask[:, None], flag, command))


task_split_command = Term(
    torch=_task_split_command_torch,
    warp=_task_split_command,
    shape=("worlds", 1),
    params={"rel_pull_envs": 0.30},
)
"""Deterministic permanent split assigning ``0.0`` (``cmd_walk``) vs ``1.0`` (``hand_pull``)."""


# ---------------------------------------------------------------------------
# cmd_walk_standing_env_command (10% standing on cmd_walk, forced 1.0 on hand_pull)
# ---------------------------------------------------------------------------


@wp.func
def _cmd_walk_standing_env_command(
    world: int,
    command: wp.array2d(dtype=float),
    task_id: wp.array2d(dtype=float),
    rel_standing_envs: float,
    rng: wp.int32,
):
    if task_id[world, 0] > 0.5:
        command[world, 0] = 1.0
        return
    standing = wp.randf(wp.rand_init(rng, 0)) < rel_standing_envs
    command[world, 0] = wp.where(standing, 1.0, 0.0)


def _cmd_walk_standing_env_command_torch(
    mask: torch.Tensor,
    command: torch.Tensor,
    task_id: torch.Tensor,
    rng: torch.Tensor,
    *,
    rel_standing_envs: float,
) -> None:
    u = uniform(rng, 0.0, 1.0, offset=0)
    is_pull = task_id[:, 0] > 0.5
    flag = (is_pull | (u < rel_standing_envs)).to(command.dtype)[:, None]
    command.copy_(torch.where(mask[:, None], flag, command))


cmd_walk_standing_env_command = Term(
    torch=_cmd_walk_standing_env_command_torch,
    warp=_cmd_walk_standing_env_command,
    shape=("worlds", 1),
    params={"rel_standing_envs": 0.10},
    random=True,
)
"""Standing flag: ``1.0`` on all ``hand_pull`` worlds (keeps ``base_velocity == 0``), ``rel_standing_envs`` on ``cmd_walk``."""


# ---------------------------------------------------------------------------
# Admittance helper (pure Torch, shared by command update and unit tests)
# ---------------------------------------------------------------------------


def compute_hand_admittance_torch(
    cur_force: torch.Tensor,
    hand_mask: torch.Tensor,
    root_link_pose_w: torch.Tensor,
    left_hand_pos_w: torch.Tensor,
    right_hand_pos_w: torch.Tensor,
    *,
    force_deadband: float = 14.0,
    kv_lin: float = 0.022,
    kv_lat: float = 0.018,
    vx_limits: tuple[float, float] = (-0.6, 0.8),
    vy_limits: tuple[float, float] = (-0.30, 0.30),
    kw_lat: float = 0.025,
    lat_fwd_boost: float = 1.0,
    torque_deadband: float = 2.0,
    kw_yaw: float = 0.11,
    wz_limits: tuple[float, float] = (-0.8, 0.8),
) -> torch.Tensor:
    """Map robot-yaw-frame hand forces ``(N, 6)`` -> effective target velocity ``(N, 3)``.

    Planar translation uses the net horizontal force ``F_l + F_r`` past ``force_deadband``.
    Yaw combines two sagittally symmetric terms:
      1. Heading-aligning lateral pull: ``kw_lat * (1 + lat_fwd_boost * cos_fwd) * F_y_eff``
         so diagonal-forward pulls naturally turn toward the pull direction (independent of
         arm retraction), pure lateral pulls yield gentle crab-walk + mild turn, and pure
         forward/backward pulls yield strictly zero yaw.
      2. Two-hand steering-wheel differential torque:
         ``both_active * (-r_l.y * F_l.x - r_r.y * F_r.x)`` for pure in-place turning.
    """
    f_l = cur_force[:, 0:3]
    f_r = cur_force[:, 3:6]

    # Planar translation admittance with radial deadband
    f_tot_x = f_l[:, 0] + f_r[:, 0]
    f_tot_y = f_l[:, 1] + f_r[:, 1]
    f_norm = torch.sqrt(f_tot_x.square() + f_tot_y.square())
    f_eff = (f_norm - force_deadband).clamp(min=0.0)
    scale = f_eff / f_norm.clamp(min=1e-6)
    vx_eff = (kv_lin * scale * f_tot_x).clamp(min=vx_limits[0], max=vx_limits[1])
    vy_eff = (kv_lat * scale * f_tot_y).clamp(min=vy_limits[0], max=vy_limits[1])

    # Heading-aligning yaw from net lateral pull past deadband (stronger when pulling forward-diagonally)
    f_y_eff = scale * f_tot_y
    cos_fwd = (f_tot_x / f_norm.clamp(min=1e-6)).clamp(min=0.0, max=1.0)
    wz_heading = kw_lat * (1.0 + lat_fwd_boost * cos_fwd) * f_y_eff

    # Two-hand steering-wheel differential yaw (strictly zero for single-hand or symmetric forward pull)
    root_pos_w = root_link_pose_w[:, 0:3]
    q_yaw = math_utils.yaw_quat(root_link_pose_w[:, 3:7])
    r_l_yaw = math_utils.quat_apply_inverse(q_yaw, left_hand_pos_w - root_pos_w)
    r_r_yaw = math_utils.quat_apply_inverse(q_yaw, right_hand_pos_w - root_pos_w)

    both_active = (hand_mask[:, 0] * hand_mask[:, 1]).clamp(0.0, 1.0).pow(3)
    tau_steer = both_active * (-r_l_yaw[:, 1] * f_l[:, 0] - r_r_yaw[:, 1] * f_r[:, 0])
    tau_eff = (tau_steer.abs() - torque_deadband).clamp(min=0.0)
    wz_steer = kw_yaw * torch.sign(tau_steer) * tau_eff

    wz_eff = (wz_heading + wz_steer).clamp(min=wz_limits[0], max=wz_limits[1])

    return torch.stack((vx_eff, vy_eff, wz_eff), dim=-1)


# ---------------------------------------------------------------------------
# hand_pull_force_command (sustained wrist forces via permanent_wrench_composer)
# ---------------------------------------------------------------------------


def _init_hand_pull_force(
    ctx: TermContext,
    *,
    left_body_name: str,
    right_body_name: str,
    **params: Any,
) -> None:
    """Resolve wrist body indices by name and arm ``permanent_wrench_composer`` before CUDA graph capture."""
    asset = ctx.entity("asset")
    body_names = list(asset.body_names)
    if left_body_name not in body_names or right_body_name not in body_names:
        raise ValueError(
            f"Hand bodies ({left_body_name!r}, {right_body_name!r}) not found in robot bodies: {body_names}"
        )
    left_id = body_names.index(left_body_name)
    right_id = body_names.index(right_body_name)

    device = ctx.state["cur_force"].device
    num_bodies = asset.num_bodies
    hand_mask_torch = torch.zeros(num_bodies, dtype=torch.bool, device=device)
    hand_mask_torch[left_id] = True
    hand_mask_torch[right_id] = True

    scratch_forces = torch.zeros((ctx.num_worlds, num_bodies, 3), dtype=torch.float32, device=device)
    scratch_forces_wp = wp.from_torch(scratch_forces, dtype=wp.vec3f)
    hand_body_mask_wp = wp.from_torch(hand_mask_torch)

    ctx.cache["left_id"] = left_id
    ctx.cache["right_id"] = right_id
    ctx.cache["scratch_forces"] = scratch_forces
    ctx.cache["scratch_forces_wp"] = scratch_forces_wp
    ctx.cache["hand_body_mask_wp"] = hand_body_mask_wp

    # Trigger WrenchComposer._mark_active() once BEFORE CUDA graph capture so that
    # permanent_wrench_composer.pending is True during capture and subsequent replays.
    asset.permanent_wrench_composer.set_forces_and_torques_mask(
        forces=scratch_forces_wp,
        torques=None,
        body_mask=hand_body_mask_wp,
        env_mask=None,
        is_global=True,
    )


def _hand_pull_force_compute(
    mask: torch.Tensor,
    command: torch.Tensor,
    task_id: torch.Tensor,
    reset_flag: torch.Tensor,
    start_mask: torch.Tensor,
    target_mask: torch.Tensor,
    cur_mask: torch.Tensor,
    start_force: torch.Tensor,
    target_force: torch.Tensor,
    cur_force: torch.Tensor,
    ramp_step: torch.Tensor,
    rng: torch.Tensor,
    *,
    p_release: float,
    p_left: float,
    p_right: float,
    p_both_pure_steer: float,
    force_mag_range: tuple[float, float],
    force_z_range: tuple[float, float],
    two_hand_diff_x_range: tuple[float, float],
    two_hand_pure_steer_range: tuple[float, float],
    **params: Any,
) -> None:
    """Sample a new hand-pull mode & target force on reset or mid-episode resample."""
    is_pull = task_id[:, 0] > 0.5
    is_reset = reset_flag > 0.5

    u_mode = uniform(rng, 0.0, 1.0, offset=0)
    mag = uniform(rng, force_mag_range[0], force_mag_range[1], offset=1)
    theta = uniform(rng, -math.pi, math.pi, offset=2)
    fz = uniform(rng, force_z_range[0], force_z_range[1], offset=3)
    f_diff = uniform(rng, two_hand_diff_x_range[0], two_hand_diff_x_range[1], offset=4)
    u_pure_steer = uniform(rng, 0.0, 1.0, offset=5)
    steer_sign = uniform(rng, 0.0, 1.0, offset=6)
    steer_mag = uniform(rng, two_hand_pure_steer_range[0], two_hand_pure_steer_range[1], offset=7)

    fx = mag * torch.cos(theta)
    fy = mag * torch.sin(theta)
    zeros = torch.zeros_like(fx)

    c_left = p_release + p_left
    c_right = c_left + p_right

    mode_left = is_pull & (u_mode >= p_release) & (u_mode < c_left)
    mode_right = is_pull & (u_mode >= c_left) & (u_mode < c_right)
    mode_both = is_pull & (u_mode >= c_right)
    pure_steer = mode_both & (u_pure_steer < p_both_pure_steer)

    # Zero planar net force for pure two-hand steering (retains mild vertical fz perturbation).
    both_fx = torch.where(pure_steer, zeros, fx)
    both_fy = torch.where(pure_steer, zeros, fy)
    both_fdiff = torch.where(pure_steer, torch.where(steer_sign < 0.5, -steer_mag, steer_mag), f_diff)

    new_mask_l = (mode_left | mode_both).to(command.dtype)
    new_mask_r = (mode_right | mode_both).to(command.dtype)
    new_target_mask = torch.stack((new_mask_l, new_mask_r), dim=-1)

    f_l_x = torch.where(mode_left, fx, torch.where(mode_both, 0.5 * both_fx - 0.5 * both_fdiff, zeros))
    f_l_y = torch.where(mode_left, fy, torch.where(mode_both, 0.5 * both_fy, zeros))
    f_l_z = torch.where(mode_left, fz, torch.where(mode_both, 0.5 * fz, zeros))

    f_r_x = torch.where(mode_right, fx, torch.where(mode_both, 0.5 * both_fx + 0.5 * both_fdiff, zeros))
    f_r_y = torch.where(mode_right, fy, torch.where(mode_both, 0.5 * both_fy, zeros))
    f_r_z = torch.where(mode_right, fz, torch.where(mode_both, 0.5 * fz, zeros))

    new_target_force = torch.stack((f_l_x, f_l_y, f_l_z, f_r_x, f_r_y, f_r_z), dim=-1)

    # On episode reset: snap current force AND engagement mask to 0 so reset worlds start unpulled.
    # On mid-episode resample: ramp both force and engagement mask smoothly from current -> target.
    zero2 = torch.zeros_like(cur_mask)
    zero6 = torch.zeros_like(cur_force)
    new_cur_mask = torch.where(is_reset[:, None], zero2, cur_mask)
    new_start_mask = torch.where(is_reset[:, None], zero2, cur_mask)
    new_cur_force = torch.where(is_reset[:, None], zero6, cur_force)
    new_start_force = torch.where(is_reset[:, None], zero6, cur_force)

    # Force non-pull worlds strictly to zero.
    new_cur_mask = torch.where(is_pull[:, None], new_cur_mask, zero2)
    new_start_mask = torch.where(is_pull[:, None], new_start_mask, zero2)
    new_target_mask = torch.where(is_pull[:, None], new_target_mask, zero2)
    new_cur_force = torch.where(is_pull[:, None], new_cur_force, zero6)
    new_start_force = torch.where(is_pull[:, None], new_start_force, zero6)
    new_target_force = torch.where(is_pull[:, None], new_target_force, zero6)

    target_mask.copy_(torch.where(mask[:, None], new_target_mask, target_mask))
    start_mask.copy_(torch.where(mask[:, None], new_start_mask, start_mask))
    cur_mask.copy_(torch.where(mask[:, None], new_cur_mask, cur_mask))
    target_force.copy_(torch.where(mask[:, None], new_target_force, target_force))
    start_force.copy_(torch.where(mask[:, None], new_start_force, start_force))
    cur_force.copy_(torch.where(mask[:, None], new_cur_force, cur_force))
    ramp_step.copy_(torch.where(mask, torch.zeros_like(ramp_step), ramp_step))

    # On reset, zero the entire command row (mask, force, v_eff all start at 0).
    # On mid-episode resample, keep existing cur_mask / cur_force / v_eff until update() advances the ramp.
    reset_and_mask = mask & is_reset
    command.copy_(torch.where(reset_and_mask[:, None], torch.zeros_like(command), command))


def _hand_pull_force_update(
    command: torch.Tensor,
    asset: Any,
    task_id: torch.Tensor,
    root_link_pose_w: torch.Tensor,
    body_link_pose_w: torch.Tensor,
    start_mask: torch.Tensor,
    target_mask: torch.Tensor,
    cur_mask: torch.Tensor,
    start_force: torch.Tensor,
    target_force: torch.Tensor,
    cur_force: torch.Tensor,
    ramp_step: torch.Tensor,
    *,
    cache: dict[str, Any],
    ramp_steps: int,
    force_deadband: float,
    kv_lin: float,
    kv_lat: float,
    vx_limits: tuple[float, float],
    vy_limits: tuple[float, float],
    kw_lat: float,
    lat_fwd_boost: float,
    torque_deadband: float,
    kw_yaw: float,
    wz_limits: tuple[float, float],
    **params: Any,
) -> None:
    """Advance smooth force + engagement ramp, write world-frame wrench, and update admittance."""
    is_pull = task_id[:, 0] > 0.5
    steps_f = float(max(int(ramp_steps), 1))

    ramp_step.copy_((ramp_step + 1.0).clamp(max=steps_f))
    alpha = (ramp_step / steps_f).clamp(0.0, 1.0)[:, None]
    ramped_mask = start_mask + alpha * (target_mask - start_mask)
    ramped_force = start_force + alpha * (target_force - start_force)
    cur_mask.copy_(torch.where(is_pull[:, None], ramped_mask, torch.zeros_like(ramped_mask)))
    cur_force.copy_(torch.where(is_pull[:, None], ramped_force, torch.zeros_like(ramped_force)))

    # Rotate robot-yaw-frame forces into world frame and write to permanent_wrench_composer.
    q_yaw = math_utils.yaw_quat(root_link_pose_w[:, 3:7])
    f_l_w = math_utils.quat_apply(q_yaw, cur_force[:, 0:3])
    f_r_w = math_utils.quat_apply(q_yaw, cur_force[:, 3:6])

    scratch = cache["scratch_forces"]
    left_id = cache["left_id"]
    right_id = cache["right_id"]
    scratch[:, left_id, :] = f_l_w
    scratch[:, right_id, :] = f_r_w

    asset.permanent_wrench_composer.set_forces_and_torques_mask(
        forces=cache["scratch_forces_wp"],
        torques=None,
        body_mask=cache["hand_body_mask_wp"],
        env_mask=None,
        is_global=True,
    )

    # Compute admittance target velocity aligned with the force applied on the next physics step.
    left_pos_w = body_link_pose_w[:, left_id, 0:3]
    right_pos_w = body_link_pose_w[:, right_id, 0:3]
    v_eff = compute_hand_admittance_torch(
        cur_force=cur_force,
        hand_mask=cur_mask,
        root_link_pose_w=root_link_pose_w,
        left_hand_pos_w=left_pos_w,
        right_hand_pos_w=right_pos_w,
        force_deadband=force_deadband,
        kv_lin=kv_lin,
        kv_lat=kv_lat,
        vx_limits=vx_limits,
        vy_limits=vy_limits,
        kw_lat=kw_lat,
        lat_fwd_boost=lat_fwd_boost,
        torque_deadband=torque_deadband,
        kw_yaw=kw_yaw,
        wz_limits=wz_limits,
    )
    v_eff = torch.where(is_pull[:, None], v_eff, torch.zeros_like(v_eff))

    command[:, 0:2].copy_(cur_mask)
    command[:, 2:8].copy_(cur_force)
    command[:, 8:11].copy_(v_eff)


hand_pull_force_command = Term(
    torch=Implementation(compute=_hand_pull_force_compute, update=_hand_pull_force_update),
    init=_init_hand_pull_force,
    shape=("worlds", 11),
    state={
        "start_mask": State(shape=("worlds", 2), persistent=True),
        "target_mask": State(shape=("worlds", 2), persistent=True),
        "cur_mask": State(shape=("worlds", 2), persistent=True),
        "start_force": State(shape=("worlds", 6), persistent=True),
        "target_force": State(shape=("worlds", 6), persistent=True),
        "cur_force": State(shape=("worlds", 6), persistent=True),
        "ramp_step": State(shape=("worlds",), persistent=True),
    },
    params={
        "left_body_name": "left_wrist_roll_link",
        "right_body_name": "right_wrist_roll_link",
        "p_release": 0.18,
        "p_left": 0.30,
        "p_right": 0.30,
        "p_both_pure_steer": 0.40,
        "force_mag_range": (2.0, 48.0),
        "force_z_range": (-4.0, 10.0),
        "two_hand_diff_x_range": (-26.0, 26.0),
        "two_hand_pure_steer_range": (16.0, 44.0),
        "ramp_steps": 12,
        "force_deadband": 14.0,
        "kv_lin": 0.022,
        "kv_lat": 0.018,
        "vx_limits": (-0.6, 0.8),
        "vy_limits": (-0.30, 0.30),
        "kw_lat": 0.025,
        "lat_fwd_boost": 1.0,
        "torque_deadband": 2.0,
        "kw_yaw": 0.11,
        "wz_limits": (-0.8, 0.8),
    },
    random=True,
    capturable=True,
)
"""Sustained hand-pull force command: ``[mask_l, mask_r, F_l_yaw(3), F_r_yaw(3), vx_eff, vy_eff, wz_eff]``."""


# ---------------------------------------------------------------------------
# Routing / observation / quantity terms (dual Warp + Torch)
# ---------------------------------------------------------------------------


@wp.func
def _masked_actor_velocity_command(
    world: int,
    i: int,
    base_velocity: wp.array2d(dtype=float),
    task_id: wp.array2d(dtype=float),
) -> float:
    return wp.where(task_id[world, 0] > 0.5, 0.0, base_velocity[world, i])


def _masked_actor_velocity_command_torch(base_velocity: torch.Tensor, task_id: torch.Tensor) -> torch.Tensor:
    is_pull = task_id[:, 0:1] > 0.5
    return torch.where(is_pull, torch.zeros_like(base_velocity), base_velocity)


masked_actor_velocity_command = Term(
    torch=_masked_actor_velocity_command_torch,
    warp=_masked_actor_velocity_command,
    shape=("worlds", 3),
)
"""Actor-visible velocity command: ``base_velocity`` on ``cmd_walk``, strictly ``[0, 0, 0]`` on ``hand_pull``."""


@wp.func
def _effective_target_velocity(
    world: int,
    i: int,
    base_velocity: wp.array2d(dtype=float),
    hand_pull: wp.array2d(dtype=float),
    task_id: wp.array2d(dtype=float),
) -> float:
    return wp.where(task_id[world, 0] > 0.5, hand_pull[world, 8 + i], base_velocity[world, i])


def _effective_target_velocity_torch(
    base_velocity: torch.Tensor,
    hand_pull: torch.Tensor,
    task_id: torch.Tensor,
) -> torch.Tensor:
    is_pull = task_id[:, 0:1] > 0.5
    return torch.where(is_pull, hand_pull[:, 8:11], base_velocity)


effective_target_velocity = Term(
    torch=_effective_target_velocity_torch,
    warp=_effective_target_velocity,
    shape=("worlds", 3),
)
"""Unified target velocity ``[vx, vy, wz]``: ``base_velocity`` on ``cmd_walk``, admittance ``v_eff`` on ``hand_pull``."""


@wp.func
def _task_meta_obs(
    world: int,
    i: int,
    task_id: wp.array2d(dtype=float),
    base_velocity: wp.array2d(dtype=float),
    hand_pull: wp.array2d(dtype=float),
) -> float:
    is_pull = task_id[world, 0] > 0.5
    if i == 0:
        return task_id[world, 0]
    return wp.where(is_pull, hand_pull[world, 7 + i], base_velocity[world, i - 1])


def _task_meta_obs_torch(
    task_id: torch.Tensor,
    base_velocity: torch.Tensor,
    hand_pull: torch.Tensor,
) -> torch.Tensor:
    is_pull = task_id[:, 0:1] > 0.5
    target_vel = torch.where(is_pull, hand_pull[:, 8:11], base_velocity)
    return torch.cat((task_id, target_vel), dim=-1)


task_meta_obs = Term(
    torch=_task_meta_obs_torch,
    warp=_task_meta_obs,
    shape=("worlds", 4),
)
"""Privileged routing & aux-loss metadata ``[task_id, vx_target, vy_target, wz_target]`` (computed directly from commands in OBSERVATIONS phase)."""


@wp.func
def _hand_pull_priv_obs(
    world: int,
    i: int,
    hand_pull: wp.array2d(dtype=float),
    task_id: wp.array2d(dtype=float),
    force_scale: float,
) -> float:
    if task_id[world, 0] <= 0.5:
        return 0.0
    if i >= 2 and i < 8:
        return hand_pull[world, i] / force_scale
    return hand_pull[world, i]


def _hand_pull_priv_obs_torch(
    hand_pull: torch.Tensor,
    task_id: torch.Tensor,
    *,
    force_scale: float,
) -> torch.Tensor:
    out = hand_pull.clone()
    out[:, 2:8] = out[:, 2:8] / force_scale
    is_pull = task_id[:, 0:1] > 0.5
    return torch.where(is_pull, out, torch.zeros_like(out))


hand_pull_priv_obs = Term(
    torch=_hand_pull_priv_obs_torch,
    warp=_hand_pull_priv_obs,
    shape=("worlds", 11),
    params={"force_scale": 48.0},
)
"""Privileged ``critic_pull`` features: ``[mask_l, mask_r, F_l_yaw/48(3), F_r_yaw/48(3), vx_eff, vy_eff, wz_eff]``."""


@wp.func
def _hand_pull_force_norm(
    world: int,
    hand_pull: wp.array2d(dtype=float),
) -> float:
    fx = hand_pull[world, 2] + hand_pull[world, 5]
    fy = hand_pull[world, 3] + hand_pull[world, 6]
    return wp.sqrt(fx * fx + fy * fy)


def _hand_pull_force_norm_torch(hand_pull: torch.Tensor) -> torch.Tensor:
    fx = hand_pull[:, 2] + hand_pull[:, 5]
    fy = hand_pull[:, 3] + hand_pull[:, 6]
    return torch.sqrt(fx.square() + fy.square())


hand_pull_force_norm = Term(
    torch=_hand_pull_force_norm_torch,
    warp=_hand_pull_force_norm,
    shape=("worlds",),
)
"""Net planar hand-pull force magnitude [N] for telemetry."""


# ---------------------------------------------------------------------------
# Compliant upper-body deviation rewards & cmd-only push event (dual Warp + Torch)
# ---------------------------------------------------------------------------


@wp.func
def _joint_deviation_l1_arm_compliant(
    world: int,
    joint_pos: wp.array2d(dtype=float),
    default_joint_pos: wp.array2d(dtype=float),
    left_joint_ids: wp.array(dtype=wp.int32),
    right_joint_ids: wp.array(dtype=wp.int32),
    hand_pull: wp.array2d(dtype=float),
    pulled_scale: float,
    force_deadband: float,
) -> float:
    m_l = wp.clamp(hand_pull[world, 0], 0.0, 1.0)
    m_r = wp.clamp(hand_pull[world, 1], 0.0, 1.0)
    fl_xy = wp.sqrt(hand_pull[world, 2] * hand_pull[world, 2] + hand_pull[world, 3] * hand_pull[world, 3])
    fr_xy = wp.sqrt(hand_pull[world, 5] * hand_pull[world, 5] + hand_pull[world, 6] * hand_pull[world, 6])
    db = wp.max(force_deadband, 1.0e-3)
    eng_l = m_l * wp.clamp(fl_xy / db, 0.0, 1.0)
    eng_r = m_r * wp.clamp(fr_xy / db, 0.0, 1.0)
    w_l = 1.0 - (1.0 - pulled_scale) * eng_l
    w_r = 1.0 - (1.0 - pulled_scale) * eng_r
    acc = float(0.0)
    for k in range(left_joint_ids.shape[0]):
        j = left_joint_ids[k]
        acc += w_l * wp.abs(joint_pos[world, j] - default_joint_pos[world, j])
    for k in range(right_joint_ids.shape[0]):
        j = right_joint_ids[k]
        acc += w_r * wp.abs(joint_pos[world, j] - default_joint_pos[world, j])
    return acc


def _joint_deviation_l1_arm_compliant_torch(
    joint_pos: torch.Tensor,
    default_joint_pos: torch.Tensor,
    left_joint_ids: torch.Tensor,
    right_joint_ids: torch.Tensor,
    hand_pull: torch.Tensor,
    *,
    pulled_scale: float = 0.0,
    force_deadband: float = 14.0,
) -> torch.Tensor:
    m_l = hand_pull[:, 0].clamp(0.0, 1.0)
    m_r = hand_pull[:, 1].clamp(0.0, 1.0)
    fl_xy = torch.sqrt(hand_pull[:, 2].square() + hand_pull[:, 3].square())
    fr_xy = torch.sqrt(hand_pull[:, 5].square() + hand_pull[:, 6].square())
    db = max(float(force_deadband), 1.0e-3)
    eng_l = m_l * (fl_xy / db).clamp(0.0, 1.0)
    eng_r = m_r * (fr_xy / db).clamp(0.0, 1.0)
    w_l = 1.0 - (1.0 - pulled_scale) * eng_l
    w_r = 1.0 - (1.0 - pulled_scale) * eng_r
    err_l = (joint_pos[:, left_joint_ids] - default_joint_pos[:, left_joint_ids]).abs().sum(dim=-1)
    err_r = (joint_pos[:, right_joint_ids] - default_joint_pos[:, right_joint_ids]).abs().sum(dim=-1)
    return w_l * err_l + w_r * err_r


joint_deviation_l1_arm_compliant = Term(
    torch=_joint_deviation_l1_arm_compliant_torch,
    warp=_joint_deviation_l1_arm_compliant,
    params={"pulled_scale": 0.0, "force_deadband": 14.0},
)
"""Arm L1 deviation penalty smoothly relaxed toward ``pulled_scale`` as planar pull approaches ``force_deadband``."""


@wp.func
def _joint_deviation_l1_pull_scaled(
    world: int,
    joint_pos: wp.array2d(dtype=float),
    default_joint_pos: wp.array2d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32),
    hand_pull: wp.array2d(dtype=float),
    active_pull_scale: float,
    force_deadband: float,
) -> float:
    any_pull = wp.clamp(wp.max(hand_pull[world, 0], hand_pull[world, 1]), 0.0, 1.0)
    fl_xy = wp.sqrt(hand_pull[world, 2] * hand_pull[world, 2] + hand_pull[world, 3] * hand_pull[world, 3])
    fr_xy = wp.sqrt(hand_pull[world, 5] * hand_pull[world, 5] + hand_pull[world, 6] * hand_pull[world, 6])
    f_xy = wp.max(fl_xy, fr_xy)
    eng = any_pull * wp.clamp(f_xy / wp.max(force_deadband, 1.0e-3), 0.0, 1.0)
    scale = 1.0 - (1.0 - active_pull_scale) * eng
    acc = float(0.0)
    for k in range(joint_ids.shape[0]):
        j = joint_ids[k]
        acc += wp.abs(joint_pos[world, j] - default_joint_pos[world, j])
    return scale * acc


def _joint_deviation_l1_pull_scaled_torch(
    joint_pos: torch.Tensor,
    default_joint_pos: torch.Tensor,
    joint_ids: torch.Tensor,
    hand_pull: torch.Tensor,
    *,
    active_pull_scale: float = 0.15,
    force_deadband: float = 14.0,
) -> torch.Tensor:
    any_pull = torch.maximum(hand_pull[:, 0], hand_pull[:, 1]).clamp(0.0, 1.0)
    fl_xy = torch.sqrt(hand_pull[:, 2].square() + hand_pull[:, 3].square())
    fr_xy = torch.sqrt(hand_pull[:, 5].square() + hand_pull[:, 6].square())
    f_xy = torch.maximum(fl_xy, fr_xy)
    eng = any_pull * (f_xy / max(float(force_deadband), 1.0e-3)).clamp(0.0, 1.0)
    scale = 1.0 - (1.0 - active_pull_scale) * eng
    err = (joint_pos[:, joint_ids] - default_joint_pos[:, joint_ids]).abs().sum(dim=-1)
    return scale * err


joint_deviation_l1_pull_scaled = Term(
    torch=_joint_deviation_l1_pull_scaled_torch,
    warp=_joint_deviation_l1_pull_scaled,
    params={"active_pull_scale": 0.15, "force_deadband": 14.0},
)
"""Joint L1 deviation penalty smoothly relaxed toward ``active_pull_scale`` as max per-hand pull approaches ``force_deadband``."""


@wp.func
def _push_by_setting_velocity_cmd_only(
    world: int,
    root_com_vel_w: wp.array(dtype=wp.spatial_vectorf),
    task_id: wp.array2d(dtype=float),
    velocity_range: wp.types.matrix(shape=(6, 2), dtype=wp.float32),
    rng: wp.int32,
):
    if task_id[world, 0] > 0.5:
        return
    sample = wp.spatial_vectorf()
    for j in range(6):
        sample[j] = wp.randf(wp.rand_init(rng, j), velocity_range[j, 0], velocity_range[j, 1])
    root_com_vel_w[world] = root_com_vel_w[world] + sample


def _push_by_setting_velocity_cmd_only_torch(
    mask: torch.Tensor,
    root_com_vel_w: torch.Tensor,
    task_id: torch.Tensor,
    rng: torch.Tensor,
    *,
    velocity_range: tuple[tuple[float, float], ...],
) -> None:
    apply_mask = mask & (task_id[:, 0] <= 0.5)
    sample = torch.stack(
        [uniform(rng, low, high, offset=j) for j, (low, high) in enumerate(velocity_range)],
        dim=-1,
    )
    root_com_vel_w.copy_(torch.where(apply_mask[:, None], root_com_vel_w + sample, root_com_vel_w))


push_by_setting_velocity_cmd_only = Term(
    torch=_push_by_setting_velocity_cmd_only_torch,
    warp=_push_by_setting_velocity_cmd_only,
    random=True,
)
"""Interval root-velocity push applied strictly to ``cmd_walk`` worlds (``task_id <= 0.5``)."""
