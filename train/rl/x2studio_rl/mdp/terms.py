"""Shared dual Warp + Torch MDP2 atomic terms for X2Studio locomotion tasks."""

from __future__ import annotations

import math
from typing import Any

import torch
import warp as wp

from isaaclab.utils import math as math_utils
from isaaclab.utils.warp.math import yaw_quat as yaw_quat_wp
from isaaclab_experimental.mdp2.eager import TermContext
from isaaclab_experimental.mdp2.mdp.events import _init_rigid_body_material
from isaaclab_experimental.mdp2.mdp.rewards import _align_foot_contacts
from isaaclab_experimental.mdp2.rng import uniform
from isaaclab_experimental.mdp2.terms import Implementation, State, Term

from x2studio_rl.assets.x2_ultra import FOOT_COLLISION_SPHERES

# Expected exact 12-sphere foot geometry from x2_ultra_spec.yaml (left/right_ankle_roll_link frame).
_EXPECTED_FOOT_SPHERES: tuple[tuple[float, float, float, float], ...] = (
    (-0.050, 0.050, -0.068, 0.005),
    (-0.065, 0.025, -0.068, 0.005),
    (-0.050, -0.050, -0.068, 0.005),
    (-0.065, -0.025, -0.068, 0.005),
    (0.110, 0.050, -0.068, 0.005),
    (0.110, -0.050, -0.068, 0.005),
    (-0.020, -0.060, -0.068, 0.005),
    (-0.020, 0.060, -0.068, 0.005),
    (0.070, -0.060, -0.068, 0.005),
    (0.070, 0.060, -0.068, 0.005),
    (0.139, 0.000, -0.066, 0.005),
    (0.128, 0.000, -0.020, 0.005),
)
if FOOT_COLLISION_SPHERES != _EXPECTED_FOOT_SPHERES:
    raise ValueError(
        "FOOT_COLLISION_SPHERES in x2_ultra_spec.yaml drifted from unrolled Warp foot geometry; "
        "update _foot_min_clearance_wp and _EXPECTED_FOOT_SPHERES together."
    )

_FOOT_SPHERE_CACHE: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}


def _get_foot_spheres_torch(device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    key = (device, dtype)
    cached = _FOOT_SPHERE_CACHE.get(key)
    if cached is None:
        raw = torch.tensor(FOOT_COLLISION_SPHERES, device=device, dtype=dtype)
        cached = (raw[:, :3].contiguous(), raw[:, 3].contiguous())
        _FOOT_SPHERE_CACHE[key] = cached
    return cached


@wp.func
def _foot_min_clearance_wp(pose: wp.transformf) -> float:
    """Minimum world-Z bottom height across all 12 URDF collision spheres on an ankle_roll_link."""
    pz = wp.transform_get_translation(pose)[2]
    q = wp.transform_get_rotation(pose)

    h = pz + wp.quat_rotate(q, wp.vec3f(-0.050, 0.050, -0.068))[2] - 0.005
    h = wp.min(h, pz + wp.quat_rotate(q, wp.vec3f(-0.065, 0.025, -0.068))[2] - 0.005)
    h = wp.min(h, pz + wp.quat_rotate(q, wp.vec3f(-0.050, -0.050, -0.068))[2] - 0.005)
    h = wp.min(h, pz + wp.quat_rotate(q, wp.vec3f(-0.065, -0.025, -0.068))[2] - 0.005)
    h = wp.min(h, pz + wp.quat_rotate(q, wp.vec3f(0.110, 0.050, -0.068))[2] - 0.005)
    h = wp.min(h, pz + wp.quat_rotate(q, wp.vec3f(0.110, -0.050, -0.068))[2] - 0.005)
    h = wp.min(h, pz + wp.quat_rotate(q, wp.vec3f(-0.020, -0.060, -0.068))[2] - 0.005)
    h = wp.min(h, pz + wp.quat_rotate(q, wp.vec3f(-0.020, 0.060, -0.068))[2] - 0.005)
    h = wp.min(h, pz + wp.quat_rotate(q, wp.vec3f(0.070, -0.060, -0.068))[2] - 0.005)
    h = wp.min(h, pz + wp.quat_rotate(q, wp.vec3f(0.070, 0.060, -0.068))[2] - 0.005)
    h = wp.min(h, pz + wp.quat_rotate(q, wp.vec3f(0.139, 0.000, -0.066))[2] - 0.005)
    h = wp.min(h, pz + wp.quat_rotate(q, wp.vec3f(0.128, 0.000, -0.020))[2] - 0.005)
    return h


def _foot_min_clearance_torch(poses: torch.Tensor) -> torch.Tensor:
    """Minimum world-Z bottom height for foot poses of shape ``(N, K, 7)`` -> ``(N, K)``."""
    centers, radii = _get_foot_spheres_torch(poses.device, poses.dtype)
    n_worlds, n_feet, _ = poses.shape
    n_spheres = centers.shape[0]
    p_z = poses[..., 2:3]  # (N, K, 1)
    q = poses[..., 3:7].unsqueeze(2).expand(n_worlds, n_feet, n_spheres, 4).reshape(-1, 4)
    c = centers.view(1, 1, n_spheres, 3).expand(n_worlds, n_feet, n_spheres, 3).reshape(-1, 3)
    rotated_z = math_utils.quat_apply(q, c)[..., 2].view(n_worlds, n_feet, n_spheres)
    return (p_z + rotated_z - radii.view(1, 1, n_spheres)).amin(dim=-1)


def _is_cmd_active_torch(command: torch.Tensor, lin_threshold: float, ang_threshold: float) -> torch.Tensor:
    return (torch.sqrt(command[:, 0].square() + command[:, 1].square()) >= lin_threshold) | (
        command[:, 2].abs() >= ang_threshold
    )


@wp.func
def _curriculum_bounds_wp(
    initial_lin_vel_x: wp.vec2f,
    limit_lin_vel_x: wp.vec2f,
    initial_lin_vel_y: wp.vec2f,
    limit_lin_vel_y: wp.vec2f,
    initial_ang_vel_z: wp.vec2f,
    limit_ang_vel_z: wp.vec2f,
    lin_delta: float,
    ang_delta: float,
):
    dl = wp.max(lin_delta, 0.0)
    da = wp.max(ang_delta, 0.0)
    vx_lo = wp.max(initial_lin_vel_x[0] - dl, limit_lin_vel_x[0])
    vx_hi = wp.min(initial_lin_vel_x[1] + dl, limit_lin_vel_x[1])
    vy_lo = wp.max(initial_lin_vel_y[0] - dl, limit_lin_vel_y[0])
    vy_hi = wp.min(initial_lin_vel_y[1] + dl, limit_lin_vel_y[1])
    wz_lo = wp.max(initial_ang_vel_z[0] - da, limit_ang_vel_z[0])
    wz_hi = wp.min(initial_ang_vel_z[1] + da, limit_ang_vel_z[1])
    return vx_lo, vx_hi, vy_lo, vy_hi, wz_lo, wz_hi


def _curriculum_bounds_torch(
    lin_delta: torch.Tensor,
    ang_delta: torch.Tensor,
    *,
    initial_lin_vel_x: tuple[float, float],
    limit_lin_vel_x: tuple[float, float],
    initial_lin_vel_y: tuple[float, float],
    limit_lin_vel_y: tuple[float, float],
    initial_ang_vel_z: tuple[float, float],
    limit_ang_vel_z: tuple[float, float],
):
    dl = lin_delta.clamp(min=0.0)
    da = ang_delta.clamp(min=0.0)
    vx_lo = (initial_lin_vel_x[0] - dl).clamp(min=limit_lin_vel_x[0])
    vx_hi = (initial_lin_vel_x[1] + dl).clamp(max=limit_lin_vel_x[1])
    vy_lo = (initial_lin_vel_y[0] - dl).clamp(min=limit_lin_vel_y[0])
    vy_hi = (initial_lin_vel_y[1] + dl).clamp(max=limit_lin_vel_y[1])
    wz_lo = (initial_ang_vel_z[0] - da).clamp(min=limit_ang_vel_z[0])
    wz_hi = (initial_ang_vel_z[1] + da).clamp(max=limit_ang_vel_z[1])
    return vx_lo, vx_hi, vy_lo, vy_hi, wz_lo, wz_hi


@wp.func
def _is_real_vel_in_range(
    root_link_pose_w: wp.array(dtype=wp.transformf),
    root_com_vel_w: wp.array(dtype=wp.spatial_vectorf),
    command: wp.array2d(dtype=float),
    lin_delta: wp.array(dtype=float),
    ang_delta: wp.array(dtype=float),
    world: int,
    initial_lin_vel_x: wp.vec2f,
    limit_lin_vel_x: wp.vec2f,
    initial_lin_vel_y: wp.vec2f,
    limit_lin_vel_y: wp.vec2f,
    initial_ang_vel_z: wp.vec2f,
    limit_ang_vel_z: wp.vec2f,
    min_lin_speed: float,
    min_ang_speed: float,
    zero_cmd_min_lin_speed: float,
    zero_cmd_min_ang_speed: float,
    cmd_lin_threshold: float,
    cmd_ang_threshold: float,
) -> bool:
    dl = lin_delta[world]
    da = ang_delta[world]
    if not wp.isfinite(dl) or not wp.isfinite(da):
        return False

    cmd_vx = command[world, 0]
    cmd_vy = command[world, 1]
    cmd_wz = command[world, 2]
    if not wp.isfinite(cmd_vx) or not wp.isfinite(cmd_vy) or not wp.isfinite(cmd_wz):
        return False

    quat = yaw_quat_wp(wp.transform_get_rotation(root_link_pose_w[world]))
    linear = wp.spatial_top(root_com_vel_w[world])
    vel_yaw = wp.quat_rotate_inv(quat, linear)
    vx = vel_yaw[0]
    vy = vel_yaw[1]
    wz = wp.spatial_bottom(root_com_vel_w[world])[2]

    vx_lo, vx_hi, vy_lo, vy_hi, wz_lo, wz_hi = _curriculum_bounds_wp(
        initial_lin_vel_x,
        limit_lin_vel_x,
        initial_lin_vel_y,
        limit_lin_vel_y,
        initial_ang_vel_z,
        limit_ang_vel_z,
        dl,
        da,
    )

    cmd_active = (
        wp.sqrt(cmd_vx * cmd_vx + cmd_vy * cmd_vy) >= cmd_lin_threshold or wp.abs(cmd_wz) >= cmd_ang_threshold
    )
    req_lin = wp.where(cmd_active, min_lin_speed, zero_cmd_min_lin_speed)
    req_ang = wp.where(cmd_active, min_ang_speed, zero_cmd_min_ang_speed)

    # Planar speed is yaw invariant; test it before rotation to preserve the exact boundary.
    outside_deadzone = wp.sqrt(linear[0] * linear[0] + linear[1] * linear[1]) >= req_lin or wp.abs(wz) >= req_ang
    in_bounds = vx >= vx_lo and vx <= vx_hi and vy >= vy_lo and vy <= vy_hi and wz >= wz_lo and wz <= wz_hi
    return outside_deadzone and in_bounds


def _is_real_vel_in_range_torch(
    root_link_pose_w: torch.Tensor,
    root_com_vel_w: torch.Tensor,
    command: torch.Tensor,
    lin_delta: torch.Tensor,
    ang_delta: torch.Tensor,
    *,
    initial_lin_vel_x: tuple[float, float],
    limit_lin_vel_x: tuple[float, float],
    initial_lin_vel_y: tuple[float, float],
    limit_lin_vel_y: tuple[float, float],
    initial_ang_vel_z: tuple[float, float],
    limit_ang_vel_z: tuple[float, float],
    min_lin_speed: float = 0.1,
    min_ang_speed: float = 0.1,
    zero_cmd_min_lin_speed: float = 0.3,
    zero_cmd_min_ang_speed: float = 0.3,
    cmd_lin_threshold: float = 0.05,
    cmd_ang_threshold: float = 0.05,
) -> torch.Tensor:
    quat = math_utils.yaw_quat(root_link_pose_w[:, 3:7])
    vel_yaw = math_utils.quat_apply_inverse(quat, root_com_vel_w[:, :3])
    vx = vel_yaw[:, 0]
    vy = vel_yaw[:, 1]
    wz = root_com_vel_w[:, 5]

    vx_lo, vx_hi, vy_lo, vy_hi, wz_lo, wz_hi = _curriculum_bounds_torch(
        lin_delta,
        ang_delta,
        initial_lin_vel_x=initial_lin_vel_x,
        limit_lin_vel_x=limit_lin_vel_x,
        initial_lin_vel_y=initial_lin_vel_y,
        limit_lin_vel_y=limit_lin_vel_y,
        initial_ang_vel_z=initial_ang_vel_z,
        limit_ang_vel_z=limit_ang_vel_z,
    )

    cmd_finite = torch.isfinite(command).all(dim=-1)
    cmd_active = _is_cmd_active_torch(command, cmd_lin_threshold, cmd_ang_threshold)
    req_lin = torch.where(cmd_active, min_lin_speed, zero_cmd_min_lin_speed)
    req_ang = torch.where(cmd_active, min_ang_speed, zero_cmd_min_ang_speed)

    outside_deadzone = (
        torch.sqrt(root_com_vel_w[:, 0].square() + root_com_vel_w[:, 1].square()) >= req_lin
    ) | (wz.abs() >= req_ang)
    in_bounds = (vx >= vx_lo) & (vx <= vx_hi) & (vy >= vy_lo) & (vy <= vy_hi) & (wz >= wz_lo) & (wz <= wz_hi)
    return torch.isfinite(lin_delta) & torch.isfinite(ang_delta) & cmd_finite & outside_deadzone & in_bounds


# ---------------------------------------------------------------------------
# mark_episode_reset (ephemeral flag distinguishing reset vs mid-episode resample)
# ---------------------------------------------------------------------------


@wp.func
def _mark_episode_reset(world: int, flag: wp.array(dtype=float)):
    flag[world] = 1.0


def _mark_episode_reset_torch(mask: torch.Tensor, flag: torch.Tensor) -> None:
    flag.copy_(torch.where(mask, torch.ones_like(flag), flag))


mark_episode_reset = Term(
    torch=_mark_episode_reset_torch,
    warp=_mark_episode_reset,
    state={"flag": State()},
)
"""Set non-persistent ``flag=1.0`` during reset events (before command resample, cleared by RESET_STATE)."""


# ---------------------------------------------------------------------------
# curriculum_velocity_command (Unitree-style 3-axis delta bounds + deadzone exclusion)
# ---------------------------------------------------------------------------


@wp.func
def _curriculum_velocity_command(
    world: int,
    command: wp.array2d(dtype=float),
    standing_env: wp.array2d(dtype=float),
    reset_flag: wp.array(dtype=float),
    lin_delta: wp.array(dtype=float),
    ang_delta: wp.array(dtype=float),
    lin_track_sum: wp.array(dtype=float),
    ang_track_sum: wp.array(dtype=float),
    lin_baseline_sum: wp.array(dtype=float),
    ang_baseline_sum: wp.array(dtype=float),
    skip_update: wp.array(dtype=float),
    initial_lin_vel_x: wp.vec2f,
    limit_lin_vel_x: wp.vec2f,
    initial_lin_vel_y: wp.vec2f,
    limit_lin_vel_y: wp.vec2f,
    initial_ang_vel_z: wp.vec2f,
    limit_ang_vel_z: wp.vec2f,
    deadzone: float,
    max_episode_steps: float,
    lin_promote_threshold: float,
    ang_promote_threshold: float,
    baseline_margin: float,
    delta_step: float,
    max_lin_delta: float,
    max_ang_delta: float,
    rng: wp.int32,
):
    is_reset = reset_flag[world] > 0.5
    if is_reset:
        # Standing envs never accumulate track/baseline sums, so promotion only triggers on finished walking episodes.
        # Run promotion BEFORE the new standing_env early return so a finished walking episode still gets credit.
        # Require beating BOTH the absolute threshold and the zero-velocity baseline + margin so a motionless policy
        # cannot promote on low-amplitude Stage 1 commands (e.g. wz in [-0.5, 0.5] scores ~0.651 at real wz=0).
        margin = baseline_margin * max_episode_steps
        if (
            lin_track_sum[world] > lin_promote_threshold * max_episode_steps
            and lin_track_sum[world] > lin_baseline_sum[world] + margin
        ):
            lin_delta[world] = wp.min(lin_delta[world] + delta_step, max_lin_delta)
        if (
            ang_track_sum[world] > ang_promote_threshold * max_episode_steps
            and ang_track_sum[world] > ang_baseline_sum[world] + margin
        ):
            ang_delta[world] = wp.min(ang_delta[world] + delta_step, max_ang_delta)
        lin_track_sum[world] = 0.0
        ang_track_sum[world] = 0.0
        lin_baseline_sum[world] = 0.0
        ang_baseline_sum[world] = 0.0
        skip_update[world] = 0.0
    else:
        # Mid-episode resample overwrites command right before update runs; skip that mismatched step.
        skip_update[world] = 1.0

    if standing_env[world, 0] > 0.5:
        command[world, 0] = 0.0
        command[world, 1] = 0.0
        command[world, 2] = 0.0
        return

    vx_lo, vx_hi, vy_lo, vy_hi, wz_lo, wz_hi = _curriculum_bounds_wp(
        initial_lin_vel_x,
        limit_lin_vel_x,
        initial_lin_vel_y,
        limit_lin_vel_y,
        initial_ang_vel_z,
        limit_ang_vel_z,
        lin_delta[world],
        ang_delta[world],
    )

    accepted = bool(False)
    vx = float(0.0)
    vy = float(0.0)
    wz = float(0.0)
    for attempt in range(16):
        u0 = wp.randf(wp.rand_init(rng, 3 * attempt + 0), 0.0, 1.0)
        u1 = wp.randf(wp.rand_init(rng, 3 * attempt + 1), 0.0, 1.0)
        u2 = wp.randf(wp.rand_init(rng, 3 * attempt + 2), 0.0, 1.0)
        cand_vx = vx_lo + (vx_hi - vx_lo) * u0
        cand_vy = vy_lo + (vy_hi - vy_lo) * u1
        cand_wz = wz_lo + (wz_hi - wz_lo) * u2
        valid = wp.sqrt(cand_vx * cand_vx + cand_vy * cand_vy) >= deadzone or wp.abs(cand_wz) >= deadzone
        if not accepted:
            vx = cand_vx
            vy = cand_vy
            wz = cand_wz
            if valid:
                accepted = True

    if not accepted:
        if vx >= 0.0:
            vx = wp.min(wp.max(vx, deadzone), vx_hi)
        else:
            vx = wp.max(wp.min(vx, -deadzone), vx_lo)

    command[world, 0] = vx
    command[world, 1] = vy
    command[world, 2] = wz


@wp.func
def _curriculum_velocity_command_update(
    world: int,
    command: wp.array2d(dtype=float),
    root_link_pose_w: wp.array(dtype=wp.transformf),
    root_com_vel_w: wp.array(dtype=wp.spatial_vectorf),
    standing_env: wp.array2d(dtype=float),
    lin_track_sum: wp.array(dtype=float),
    ang_track_sum: wp.array(dtype=float),
    lin_baseline_sum: wp.array(dtype=float),
    ang_baseline_sum: wp.array(dtype=float),
    skip_update: wp.array(dtype=float),
    lin_std: float,
    ang_std: float,
):
    if skip_update[world] > 0.5:
        skip_update[world] = 0.0
        return
    if standing_env[world, 0] > 0.5:
        return

    quat = yaw_quat_wp(wp.transform_get_rotation(root_link_pose_w[world]))
    vel = wp.quat_rotate_inv(quat, wp.spatial_top(root_com_vel_w[world]))
    cx = command[world, 0]
    cy = command[world, 1]
    cw = command[world, 2]
    ex = cx - vel[0]
    ey = cy - vel[1]
    lin_err_sq = ex * ex + ey * ey
    lin_cmd_sq = cx * cx + cy * cy
    ang_err = cw - wp.spatial_bottom(root_com_vel_w[world])[2]
    ang_err_sq = ang_err * ang_err
    ang_cmd_sq = cw * cw
    inv_lin_var = 1.0 / (lin_std * lin_std)
    inv_ang_var = 1.0 / (ang_std * ang_std)
    if wp.isfinite(lin_err_sq) and wp.isfinite(lin_cmd_sq):
        lin_track_sum[world] = lin_track_sum[world] + wp.exp(-lin_err_sq * inv_lin_var)
        lin_baseline_sum[world] = lin_baseline_sum[world] + wp.exp(-lin_cmd_sq * inv_lin_var)
    if wp.isfinite(ang_err_sq) and wp.isfinite(ang_cmd_sq):
        ang_track_sum[world] = ang_track_sum[world] + wp.exp(-ang_err_sq * inv_ang_var)
        ang_baseline_sum[world] = ang_baseline_sum[world] + wp.exp(-ang_cmd_sq * inv_ang_var)


def _curriculum_velocity_command_torch(
    mask: torch.Tensor,
    command: torch.Tensor,
    standing_env: torch.Tensor,
    reset_flag: torch.Tensor,
    lin_delta: torch.Tensor,
    ang_delta: torch.Tensor,
    lin_track_sum: torch.Tensor,
    ang_track_sum: torch.Tensor,
    lin_baseline_sum: torch.Tensor,
    ang_baseline_sum: torch.Tensor,
    skip_update: torch.Tensor,
    rng: torch.Tensor,
    *,
    initial_lin_vel_x: tuple[float, float],
    limit_lin_vel_x: tuple[float, float],
    initial_lin_vel_y: tuple[float, float],
    limit_lin_vel_y: tuple[float, float],
    initial_ang_vel_z: tuple[float, float],
    limit_ang_vel_z: tuple[float, float],
    deadzone: float = 0.1,
    max_episode_steps: float = 1000.0,
    lin_promote_threshold: float = 0.72,
    ang_promote_threshold: float = 0.52,
    baseline_margin: float = 0.05,
    delta_step: float = 0.1,
    max_lin_delta: float = 0.4,
    max_ang_delta: float = 0.5,
) -> None:
    is_reset = mask & (reset_flag > 0.5)
    margin = baseline_margin * max_episode_steps
    promote_lin = (
        is_reset
        & (lin_track_sum > lin_promote_threshold * max_episode_steps)
        & (lin_track_sum > lin_baseline_sum + margin)
    )
    promote_ang = (
        is_reset
        & (ang_track_sum > ang_promote_threshold * max_episode_steps)
        & (ang_track_sum > ang_baseline_sum + margin)
    )
    lin_delta.copy_(torch.where(promote_lin, (lin_delta + delta_step).clamp(max=max_lin_delta), lin_delta))
    ang_delta.copy_(torch.where(promote_ang, (ang_delta + delta_step).clamp(max=max_ang_delta), ang_delta))
    lin_track_sum.copy_(torch.where(is_reset, torch.zeros_like(lin_track_sum), lin_track_sum))
    ang_track_sum.copy_(torch.where(is_reset, torch.zeros_like(ang_track_sum), ang_track_sum))
    lin_baseline_sum.copy_(torch.where(is_reset, torch.zeros_like(lin_baseline_sum), lin_baseline_sum))
    ang_baseline_sum.copy_(torch.where(is_reset, torch.zeros_like(ang_baseline_sum), ang_baseline_sum))
    skip_update.copy_(torch.where(mask, torch.where(is_reset, 0.0, 1.0), skip_update))

    vx_lo, vx_hi, vy_lo, vy_hi, wz_lo, wz_hi = _curriculum_bounds_torch(
        lin_delta,
        ang_delta,
        initial_lin_vel_x=initial_lin_vel_x,
        limit_lin_vel_x=limit_lin_vel_x,
        initial_lin_vel_y=initial_lin_vel_y,
        limit_lin_vel_y=limit_lin_vel_y,
        initial_ang_vel_z=initial_ang_vel_z,
        limit_ang_vel_z=limit_ang_vel_z,
    )

    accepted = torch.zeros(command.shape[0], dtype=torch.bool, device=command.device)
    vx = torch.zeros_like(lin_delta)
    vy = torch.zeros_like(lin_delta)
    wz = torch.zeros_like(lin_delta)
    for attempt in range(16):
        u0 = uniform(rng, 0.0, 1.0, offset=3 * attempt + 0)
        u1 = uniform(rng, 0.0, 1.0, offset=3 * attempt + 1)
        u2 = uniform(rng, 0.0, 1.0, offset=3 * attempt + 2)
        cand_vx = vx_lo + (vx_hi - vx_lo) * u0
        cand_vy = vy_lo + (vy_hi - vy_lo) * u1
        cand_wz = wz_lo + (wz_hi - wz_lo) * u2
        valid = (torch.sqrt(cand_vx * cand_vx + cand_vy * cand_vy) >= deadzone) | (cand_wz.abs() >= deadzone)
        take = ~accepted
        vx = torch.where(take, cand_vx, vx)
        vy = torch.where(take, cand_vy, vy)
        wz = torch.where(take, cand_wz, wz)
        accepted = accepted | valid

    pushed_vx = torch.where(
        vx >= 0.0,
        vx.clamp(min=deadzone).minimum(vx_hi),
        vx.clamp(max=-deadzone).maximum(vx_lo),
    )
    vx = torch.where(accepted, vx, pushed_vx)

    vel = torch.stack([vx, vy, wz], dim=-1)
    is_standing = standing_env[:, 0] > 0.5
    vel = torch.where(is_standing[:, None], torch.zeros_like(vel), vel)
    command.copy_(torch.where(mask[:, None], vel, command))


def _curriculum_velocity_command_update_torch(
    mask: torch.Tensor | None,
    command: torch.Tensor,
    root_link_pose_w: torch.Tensor,
    root_com_vel_w: torch.Tensor,
    standing_env: torch.Tensor,
    lin_track_sum: torch.Tensor,
    ang_track_sum: torch.Tensor,
    lin_baseline_sum: torch.Tensor,
    ang_baseline_sum: torch.Tensor,
    skip_update: torch.Tensor,
    *,
    lin_std: float = 0.35,
    ang_std: float = 0.40,
) -> None:
    active = torch.ones_like(skip_update, dtype=torch.bool) if mask is None else mask
    skip = active & (skip_update > 0.5)
    accum = active & ~skip & (standing_env[:, 0] <= 0.5)

    quat = math_utils.yaw_quat(root_link_pose_w[:, 3:7])
    vel = math_utils.quat_apply_inverse(quat, root_com_vel_w[:, :3])
    lin_err_sq = (command[:, :2] - vel[:, :2]).square().sum(dim=-1)
    lin_cmd_sq = command[:, :2].square().sum(dim=-1)
    ang_err_sq = (command[:, 2] - root_com_vel_w[:, 5]).square()
    ang_cmd_sq = command[:, 2].square()
    inv_lin_var = 1.0 / (lin_std * lin_std)
    inv_ang_var = 1.0 / (ang_std * ang_std)
    lin_valid = accum & torch.isfinite(lin_err_sq) & torch.isfinite(lin_cmd_sq)
    ang_valid = accum & torch.isfinite(ang_err_sq) & torch.isfinite(ang_cmd_sq)

    lin_track_sum.copy_(torch.where(lin_valid, lin_track_sum + torch.exp(-lin_err_sq * inv_lin_var), lin_track_sum))
    lin_baseline_sum.copy_(
        torch.where(lin_valid, lin_baseline_sum + torch.exp(-lin_cmd_sq * inv_lin_var), lin_baseline_sum)
    )
    ang_track_sum.copy_(torch.where(ang_valid, ang_track_sum + torch.exp(-ang_err_sq * inv_ang_var), ang_track_sum))
    ang_baseline_sum.copy_(
        torch.where(ang_valid, ang_baseline_sum + torch.exp(-ang_cmd_sq * inv_ang_var), ang_baseline_sum)
    )
    skip_update.copy_(torch.where(skip, torch.zeros_like(skip_update), skip_update))


curriculum_velocity_command = Term(
    torch=Implementation(
        compute=_curriculum_velocity_command_torch,
        update=_curriculum_velocity_command_update_torch,
    ),
    warp=Implementation(
        compute=_curriculum_velocity_command,
        update=_curriculum_velocity_command_update,
    ),
    shape=("worlds", 3),
    state={
        "lin_delta": State(persistent=True, checkpoint=True),
        "ang_delta": State(persistent=True, checkpoint=True),
        "lin_track_sum": State(persistent=True),
        "ang_track_sum": State(persistent=True),
        "lin_baseline_sum": State(persistent=True),
        "ang_baseline_sum": State(persistent=True),
        "skip_update": State(persistent=True),
    },
    random=True,
)
"""Progressive 3-axis velocity command excluding ``deadzone`` around zero, with self-contained Unitree-style curriculum."""


# ---------------------------------------------------------------------------
# feet_height (Critic privileged obs: exact 12-sphere rotated foot-sole clearance)
# ---------------------------------------------------------------------------


@wp.func
def _feet_height(
    world: int,
    index: int,
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    body_ids: wp.array(dtype=wp.int32),
) -> float:
    return _foot_min_clearance_wp(body_link_pose_w[world, body_ids[index]])


def _feet_height_torch(
    body_link_pose_w: torch.Tensor,
    body_ids: torch.Tensor,
) -> torch.Tensor:
    poses = body_link_pose_w.index_select(1, body_ids.long())
    return _foot_min_clearance_torch(poses)


feet_height = Term(
    torch=_feet_height_torch,
    warp=_feet_height,
    shape=("worlds", "body_ids"),
)
"""Exact minimum foot-sole height above ground across the 12 rotated URDF collision spheres."""


# ---------------------------------------------------------------------------
# body_flat_orientation_l2 (keep torso_link upright independently of pelvis)
# ---------------------------------------------------------------------------


@wp.func
def _body_flat_orientation_l2(
    world: int,
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    gravity_w: wp.array(dtype=wp.vec3f),
    body_ids: wp.array(dtype=wp.int32),
) -> float:
    q = wp.transform_get_rotation(body_link_pose_w[world, body_ids[0]])
    g_b = wp.quat_rotate_inv(q, wp.normalize(gravity_w[world]))
    return g_b[0] * g_b[0] + g_b[1] * g_b[1]


def _body_flat_orientation_l2_torch(
    body_link_pose_w: torch.Tensor,
    gravity_w: torch.Tensor,
    body_ids: torch.Tensor,
) -> torch.Tensor:
    g_unit = torch.nn.functional.normalize(gravity_w, dim=-1)
    body_quat = body_link_pose_w.index_select(1, body_ids.long())[:, 0, 3:7]
    g_b = math_utils.quat_apply_inverse(body_quat, g_unit)
    return g_b[:, 0].square() + g_b[:, 1].square()


body_flat_orientation_l2 = Term(
    torch=_body_flat_orientation_l2_torch,
    warp=_body_flat_orientation_l2,
)
"""Penalize non-flat orientation (`g_x^2 + g_y^2`) of `body_ids[0]` (e.g. `torso_link`)."""


# ---------------------------------------------------------------------------
# Ground-filtered foot forces and per-touchdown impact penalty
# ---------------------------------------------------------------------------


def _init_ground_force_history(ctx: TermContext, history_length: int) -> None:
    _align_foot_contacts(ctx)
    # The sensor updates this native buffer in place. Keep a live view, not a snapshot.
    history = ctx.entity("sensor_ids").data.normal_force_matrix_w_history
    if history is None or history.warp.shape[1] != history_length or history.warp.shape[3] < 1:
        raise ValueError("soft_landing requires a full control step of ground-filtered normal forces.")
    ctx.cache["history"] = history


@wp.kernel
def _gather_ground_forces(
    history: wp.array4d(dtype=wp.vec3f),
    aligned_sensor_ids: wp.array(dtype=float),
    out: wp.array3d(dtype=float),
):
    world, t, foot = wp.tid()
    out[world, t, foot] = wp.length(history[world, t, int(aligned_sensor_ids[foot]), 0])


def _ground_force_history_warp(cache: dict, aligned_sensor_ids: wp.array, out: wp.array) -> None:
    wp.launch(
        _gather_ground_forces,
        dim=out.shape,
        inputs=[cache["history"].warp, aligned_sensor_ids],
        outputs=[out],
        device=out.device,
    )


def _ground_force_history_torch(cache: dict, aligned_sensor_ids: torch.Tensor) -> torch.Tensor:
    ground = cache["history"].torch[:, :, :, 0, :]
    return ground.index_select(2, aligned_sensor_ids.long()).norm(dim=-1)


ground_force_history = Term(
    torch=_ground_force_history_torch,
    warp=_ground_force_history_warp,
    init=_init_ground_force_history,
    shape=("worlds", "history_length", "body_ids"),
    state={"aligned_sensor_ids": State(("body_ids",), initial=float("nan"), persistent=True)},
)


@wp.func
def _soft_landing(
    world: int,
    ground_force_history: wp.array3d(dtype=float),
    air_steps: wp.array2d(dtype=float),
    remaining_steps: wp.array2d(dtype=float),
    peak_excess: wp.array2d(dtype=float),
    step_dt: float,
    force_threshold: float,
    min_air_time: float,
    impact_force_ref: float,
    impact_window_s: float,
) -> float:
    # Count physics samples instead of accumulating seconds. Touchdown is sample 1.
    history_len = ground_force_history.shape[1]
    samples_per_s = float(history_len) / step_dt
    min_air = wp.ceil(min_air_time * samples_per_s - 1.0e-5)
    window = wp.floor(impact_window_s * samples_per_s + 1.0e-5)
    total = float(0.0)
    for foot in range(ground_force_history.shape[2]):
        air = air_steps[world, foot]
        remaining = remaining_steps[world, foot]
        peak = peak_excess[world, foot]
        for i in range(history_len):
            force = ground_force_history[world, history_len - 1 - i, foot]
            loaded = wp.isfinite(force) and force > force_threshold
            # Recontact inside this window cannot start a second impact or clear its peak.
            if loaded and remaining <= 0.0 and air >= min_air:
                remaining = window
                peak = 0.0
            if loaded and remaining > 0.0:
                excess = wp.clamp((force - impact_force_ref) / impact_force_ref, 0.0, 5.0)
                if excess > peak:
                    total += excess - peak
                    peak = excess
            air = wp.where(wp.isfinite(force) and not loaded, wp.min(air + 1.0, min_air), 0.0)
            remaining = wp.max(remaining - 1.0, 0.0)
        air_steps[world, foot] = air
        remaining_steps[world, foot] = remaining
        peak_excess[world, foot] = peak
    return total


def _soft_landing_torch(
    ground_force_history: torch.Tensor,
    air_steps: torch.Tensor,
    remaining_steps: torch.Tensor,
    peak_excess: torch.Tensor,
    *,
    step_dt: float,
    force_threshold: float = 1.0,
    min_air_time: float = 0.02,
    impact_force_ref: float = 350.0,
    impact_window_s: float = 0.06,
) -> torch.Tensor:
    samples_per_s = ground_force_history.shape[1] / step_dt
    min_air = math.ceil(min_air_time * samples_per_s - 1.0e-5)
    window = math.floor(impact_window_s * samples_per_s + 1.0e-5)
    air, remaining, peak = air_steps, remaining_steps, peak_excess
    total = torch.zeros_like(peak)
    for force in reversed(ground_force_history.unbind(1)):
        valid = torch.isfinite(force)
        loaded = valid & (force > force_threshold)
        touchdown = loaded & (remaining <= 0) & (air >= min_air)
        remaining = torch.where(touchdown, window, remaining)
        peak = torch.where(touchdown, 0.0, peak)
        excess = ((force - impact_force_ref) / impact_force_ref).clamp(0.0, 5.0)
        higher = loaded & (remaining > 0) & (excess > peak)
        total = total + torch.where(higher, excess - peak, 0.0)
        peak = torch.where(higher, excess, peak)
        air = torch.where(valid & ~loaded, (air + 1).clamp(max=min_air), 0.0)
        remaining = (remaining - 1).clamp(min=0)
    air_steps.copy_(air)
    remaining_steps.copy_(remaining)
    peak_excess.copy_(peak)
    return total.sum(dim=1)


soft_landing = Term(
    torch=_soft_landing_torch,
    warp=_soft_landing,
    # MDP2 resets only the selected worlds to zero, leaving ongoing impacts intact.
    state={name: State(("worlds", "body_ids")) for name in ("air_steps", "remaining_steps", "peak_excess")},
)
"""Charge only increases in capped peak excess during a touchdown's impact window."""


# ---------------------------------------------------------------------------
# feet_air_time_omni_biped
# ---------------------------------------------------------------------------


@wp.func
def _feet_air_time_omni_biped(
    world: int,
    current_air_time: wp.array2d(dtype=float),
    current_contact_time: wp.array2d(dtype=float),
    root_link_pose_w: wp.array(dtype=wp.transformf),
    root_com_vel_w: wp.array(dtype=wp.spatial_vectorf),
    command: wp.array2d(dtype=float),
    lin_delta: wp.array(dtype=float),
    ang_delta: wp.array(dtype=float),
    body_ids: wp.array(dtype=wp.int32),
    threshold: float,
    overstay_scale: float,
    initial_lin_vel_x: wp.vec2f,
    limit_lin_vel_x: wp.vec2f,
    initial_lin_vel_y: wp.vec2f,
    limit_lin_vel_y: wp.vec2f,
    initial_ang_vel_z: wp.vec2f,
    limit_ang_vel_z: wp.vec2f,
    min_lin_speed: float,
    min_ang_speed: float,
    zero_cmd_min_lin_speed: float,
    zero_cmd_min_ang_speed: float,
    cmd_lin_threshold: float,
    cmd_ang_threshold: float,
) -> float:
    active = _is_real_vel_in_range(
        root_link_pose_w,
        root_com_vel_w,
        command,
        lin_delta,
        ang_delta,
        world,
        initial_lin_vel_x,
        limit_lin_vel_x,
        initial_lin_vel_y,
        limit_lin_vel_y,
        initial_ang_vel_z,
        limit_ang_vel_z,
        min_lin_speed,
        min_ang_speed,
        zero_cmd_min_lin_speed,
        zero_cmd_min_ang_speed,
        cmd_lin_threshold,
        cmd_ang_threshold,
    )

    contacts = int(0)
    min_duration = threshold
    overstay = float(0.0)
    valid_feet = bool(True)
    for k in range(body_ids.shape[0]):
        body = body_ids[k]
        air_time = current_air_time[world, body]
        if not wp.isfinite(air_time):
            air_time = 0.0
        contact_time = current_contact_time[world, body]
        if not wp.isfinite(contact_time):
            valid_feet = False
            contact_time = 0.0
        in_contact = contact_time > 0.0
        contacts += int(in_contact)
        min_duration = wp.min(min_duration, wp.where(in_contact, contact_time, air_time))
        overstay += wp.max(air_time - threshold, 0.0)
    reward = wp.where(active and valid_feet and contacts == 1, min_duration, 0.0)
    return reward - wp.max(overstay_scale, 0.0) * overstay


def _feet_air_time_omni_biped_torch(
    current_air_time: torch.Tensor,
    current_contact_time: torch.Tensor,
    root_link_pose_w: torch.Tensor,
    root_com_vel_w: torch.Tensor,
    command: torch.Tensor,
    lin_delta: torch.Tensor,
    ang_delta: torch.Tensor,
    body_ids: torch.Tensor,
    *,
    threshold: float,
    overstay_scale: float,
    initial_lin_vel_x: tuple[float, float],
    limit_lin_vel_x: tuple[float, float],
    initial_lin_vel_y: tuple[float, float],
    limit_lin_vel_y: tuple[float, float],
    initial_ang_vel_z: tuple[float, float],
    limit_ang_vel_z: tuple[float, float],
    min_lin_speed: float = 0.1,
    min_ang_speed: float = 0.1,
    zero_cmd_min_lin_speed: float = 0.3,
    zero_cmd_min_ang_speed: float = 0.3,
    cmd_lin_threshold: float = 0.05,
    cmd_ang_threshold: float = 0.05,
) -> torch.Tensor:
    b_ids = body_ids.long()
    air_time = current_air_time.index_select(1, b_ids)
    air_time = torch.where(torch.isfinite(air_time), air_time, 0.0)
    contact_time = current_contact_time.index_select(1, b_ids)
    valid_feet = torch.isfinite(contact_time).all(dim=1)
    contact_time = torch.where(torch.isfinite(contact_time), contact_time, 0.0)
    in_contact = contact_time > 0.0
    mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = in_contact.sum(dim=1) == 1
    active = _is_real_vel_in_range_torch(
        root_link_pose_w,
        root_com_vel_w,
        command,
        lin_delta,
        ang_delta,
        initial_lin_vel_x=initial_lin_vel_x,
        limit_lin_vel_x=limit_lin_vel_x,
        initial_lin_vel_y=initial_lin_vel_y,
        limit_lin_vel_y=limit_lin_vel_y,
        initial_ang_vel_z=initial_ang_vel_z,
        limit_ang_vel_z=limit_ang_vel_z,
        min_lin_speed=min_lin_speed,
        min_ang_speed=min_ang_speed,
        zero_cmd_min_lin_speed=zero_cmd_min_lin_speed,
        zero_cmd_min_ang_speed=zero_cmd_min_ang_speed,
        cmd_lin_threshold=cmd_lin_threshold,
        cmd_ang_threshold=cmd_ang_threshold,
    )
    reward = torch.where(active & valid_feet & single_stance, mode_time.amin(dim=1).clamp(max=threshold), 0.0)
    overstay = (air_time - threshold).clamp(min=0.0).sum(dim=1)
    return reward - max(overstay_scale, 0.0) * overstay


feet_air_time_omni_biped = Term(
    torch=_feet_air_time_omni_biped_torch,
    warp=_feet_air_time_omni_biped,
)
"""Reward single stance when measured velocity is in the active range outside the deadzone; always penalize overstay."""


# ---------------------------------------------------------------------------
# feet_clearance_swing (non-contact masked, exact 12-sphere sole height, std^2)
# ---------------------------------------------------------------------------


@wp.func
def _feet_clearance_swing(
    world: int,
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    body_com_vel_w: wp.array2d(dtype=wp.spatial_vectorf),
    net_normal_forces_w_history: wp.array3d(dtype=wp.vec3f),
    root_link_pose_w: wp.array(dtype=wp.transformf),
    root_com_vel_w: wp.array(dtype=wp.spatial_vectorf),
    command: wp.array2d(dtype=float),
    lin_delta: wp.array(dtype=float),
    ang_delta: wp.array(dtype=float),
    body_ids: wp.array(dtype=wp.int32),
    aligned_sensor_ids: wp.array(dtype=float),
    target_clearance: float,
    std: float,
    tanh_mult: float,
    force_threshold: float,
    initial_lin_vel_x: wp.vec2f,
    limit_lin_vel_x: wp.vec2f,
    initial_lin_vel_y: wp.vec2f,
    limit_lin_vel_y: wp.vec2f,
    initial_ang_vel_z: wp.vec2f,
    limit_ang_vel_z: wp.vec2f,
    min_lin_speed: float,
    min_ang_speed: float,
    zero_cmd_min_lin_speed: float,
    zero_cmd_min_ang_speed: float,
    cmd_lin_threshold: float,
    cmd_ang_threshold: float,
) -> float:
    active = _is_real_vel_in_range(
        root_link_pose_w,
        root_com_vel_w,
        command,
        lin_delta,
        ang_delta,
        world,
        initial_lin_vel_x,
        limit_lin_vel_x,
        initial_lin_vel_y,
        limit_lin_vel_y,
        initial_ang_vel_z,
        limit_ang_vel_z,
        min_lin_speed,
        min_ang_speed,
        zero_cmd_min_lin_speed,
        zero_cmd_min_ang_speed,
        cmd_lin_threshold,
        cmd_ang_threshold,
    )
    if not active:
        return 0.0

    inv_var = 1.0 / (std * std)
    history_len = net_normal_forces_w_history.shape[1]
    reward = float(0.0)
    for k in range(body_ids.shape[0]):
        s = int(aligned_sensor_ids[k])
        touching = bool(False)
        for t in range(history_len):
            force = wp.length(net_normal_forces_w_history[world, t, s])
            touching = touching or not wp.isfinite(force) or force > force_threshold
        if not touching:
            b = body_ids[k]
            h = _foot_min_clearance_wp(body_link_pose_w[world, b])
            vel = wp.spatial_top(body_com_vel_w[world, b])
            v_xy = wp.sqrt(vel[0] * vel[0] + vel[1] * vel[1])
            if wp.isfinite(h) and wp.isfinite(v_xy):
                dz = h - target_clearance
                reward += wp.tanh(tanh_mult * v_xy) * wp.exp(-(dz * dz) * inv_var)
    return reward


def _feet_clearance_swing_torch(
    body_link_pose_w: torch.Tensor,
    body_com_vel_w: torch.Tensor,
    net_normal_forces_w_history: torch.Tensor,
    root_link_pose_w: torch.Tensor,
    root_com_vel_w: torch.Tensor,
    command: torch.Tensor,
    lin_delta: torch.Tensor,
    ang_delta: torch.Tensor,
    body_ids: torch.Tensor,
    aligned_sensor_ids: torch.Tensor,
    *,
    target_clearance: float,
    std: float,
    tanh_mult: float,
    initial_lin_vel_x: tuple[float, float],
    limit_lin_vel_x: tuple[float, float],
    initial_lin_vel_y: tuple[float, float],
    limit_lin_vel_y: tuple[float, float],
    initial_ang_vel_z: tuple[float, float],
    limit_ang_vel_z: tuple[float, float],
    force_threshold: float = 1.0,
    min_lin_speed: float = 0.1,
    min_ang_speed: float = 0.1,
    zero_cmd_min_lin_speed: float = 0.3,
    zero_cmd_min_ang_speed: float = 0.3,
    cmd_lin_threshold: float = 0.05,
    cmd_ang_threshold: float = 0.05,
) -> torch.Tensor:
    b_ids = body_ids.long()
    s_ids = aligned_sensor_ids.long()
    forces = net_normal_forces_w_history.index_select(2, s_ids).norm(dim=-1)
    swing = (forces <= force_threshold).all(dim=1)
    h = _foot_min_clearance_torch(body_link_pose_w.index_select(1, b_ids))
    foot_vel = body_com_vel_w.index_select(1, b_ids)[..., :2]
    v_xy = torch.sqrt(foot_vel[..., 0].square() + foot_vel[..., 1].square())
    valid_foot = torch.isfinite(h) & torch.isfinite(v_xy)
    h_safe = torch.where(valid_foot, h, 0.0)
    v_safe = torch.where(valid_foot, v_xy, 0.0)
    per_foot = torch.tanh(tanh_mult * v_safe) * torch.exp(-((h_safe - target_clearance) ** 2) / (std * std))
    active = _is_real_vel_in_range_torch(
        root_link_pose_w,
        root_com_vel_w,
        command,
        lin_delta,
        ang_delta,
        initial_lin_vel_x=initial_lin_vel_x,
        limit_lin_vel_x=limit_lin_vel_x,
        initial_lin_vel_y=initial_lin_vel_y,
        limit_lin_vel_y=limit_lin_vel_y,
        initial_ang_vel_z=initial_ang_vel_z,
        limit_ang_vel_z=limit_ang_vel_z,
        min_lin_speed=min_lin_speed,
        min_ang_speed=min_ang_speed,
        zero_cmd_min_lin_speed=zero_cmd_min_lin_speed,
        zero_cmd_min_ang_speed=zero_cmd_min_ang_speed,
        cmd_lin_threshold=cmd_lin_threshold,
        cmd_ang_threshold=cmd_ang_threshold,
    )
    return torch.where(active[:, None] & swing & valid_foot, per_foot, 0.0).sum(dim=1)


def _init_feet_clearance(ctx: TermContext, **params: Any) -> None:
    _align_foot_contacts(ctx)
    # Upload the constant sphere geometry before any CUDA graph capture.
    poses = ctx.inputs["body_link_pose_w"]
    _get_foot_spheres_torch(poses.device, poses.dtype)


feet_clearance_swing = Term(
    torch=_feet_clearance_swing_torch,
    warp=_feet_clearance_swing,
    init=_init_feet_clearance,
    state={"aligned_sensor_ids": State(("body_ids",), initial=float("nan"), persistent=True)},
)
"""Reward exact 12-sphere foot-sole clearance during non-contact swing when real velocity is in range outside deadzone."""


# ---------------------------------------------------------------------------
# feet_too_near
# ---------------------------------------------------------------------------


@wp.func
def _feet_too_near(
    world: int,
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    body_ids: wp.array(dtype=wp.int32),
    threshold: float,
) -> float:
    p0 = wp.transform_get_translation(body_link_pose_w[world, body_ids[0]])
    p1 = wp.transform_get_translation(body_link_pose_w[world, body_ids[1]])
    dx = p0[0] - p1[0]
    dy = p0[1] - p1[1]
    dist_xy = wp.sqrt(dx * dx + dy * dy)
    return wp.max(threshold - dist_xy, 0.0)


def _feet_too_near_torch(
    body_link_pose_w: torch.Tensor,
    body_ids: torch.Tensor,
    *,
    threshold: float,
) -> torch.Tensor:
    feet_xy = body_link_pose_w.index_select(1, body_ids.long())[:, :, :2]
    dist_xy = (feet_xy[:, 0] - feet_xy[:, 1]).norm(dim=-1)
    return (threshold - dist_xy).clamp(min=0.0)


feet_too_near = Term(torch=_feet_too_near_torch, warp=_feet_too_near)
"""Penalize feet getting closer than `threshold` [m] in the XY plane."""


# ---------------------------------------------------------------------------
# joint_vel_limits & joint_vel_out_of_limit_scaled (BeyondMimic-style soft/hard limits)
# ---------------------------------------------------------------------------


@wp.func
def _joint_vel_limits(
    world: int,
    joint_vel: wp.array2d(dtype=float),
    soft_joint_vel_limits: wp.array2d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32),
    soft_ratio: float,
) -> float:
    total = float(0.0)
    for k in range(joint_ids.shape[0]):
        j = joint_ids[k]
        excess = wp.abs(joint_vel[world, j]) - soft_ratio * soft_joint_vel_limits[world, j]
        total += wp.max(excess, 0.0)
    return total


def _joint_vel_limits_torch(
    joint_vel: torch.Tensor,
    soft_joint_vel_limits: torch.Tensor,
    joint_ids: torch.Tensor,
    *,
    soft_ratio: float = 0.9,
) -> torch.Tensor:
    j_ids = joint_ids.long()
    excess = joint_vel.index_select(1, j_ids).abs() - soft_ratio * soft_joint_vel_limits.index_select(1, j_ids)
    return excess.clamp(min=0.0).sum(dim=-1)


joint_vel_limits = Term(torch=_joint_vel_limits_torch, warp=_joint_vel_limits)
"""Penalize joint speeds exceeding ``soft_ratio * soft_joint_vel_limits`` (BeyondMimic-style)."""


@wp.func
def _joint_vel_out_of_limit_scaled(
    world: int,
    joint_vel: wp.array2d(dtype=float),
    soft_joint_vel_limits: wp.array2d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32),
    limit_scale: float,
) -> bool:
    outside = bool(False)
    for k in range(joint_ids.shape[0]):
        j = joint_ids[k]
        outside = outside or wp.abs(joint_vel[world, j]) > limit_scale * soft_joint_vel_limits[world, j]
    return outside


def _joint_vel_out_of_limit_scaled_torch(
    joint_vel: torch.Tensor,
    soft_joint_vel_limits: torch.Tensor,
    joint_ids: torch.Tensor,
    *,
    limit_scale: float = 1.0 / 0.9,
) -> torch.Tensor:
    j_ids = joint_ids.long()
    return (joint_vel.index_select(1, j_ids).abs() > limit_scale * soft_joint_vel_limits.index_select(1, j_ids)).any(
        dim=-1
    )


joint_vel_out_of_limit_scaled = Term(
    torch=_joint_vel_out_of_limit_scaled_torch,
    warp=_joint_vel_out_of_limit_scaled,
)
"""Terminate if any selected joint speed exceeds ``limit_scale * soft_joint_vel_limits`` (1.0/0.9 = URDF hard limit)."""


@wp.func
def _max_joint_vel_ratio(
    world: int,
    joint_vel: wp.array2d(dtype=float),
    soft_joint_vel_limits: wp.array2d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32),
) -> float:
    peak = float(0.0)
    for k in range(joint_ids.shape[0]):
        j = joint_ids[k]
        lim = wp.max(soft_joint_vel_limits[world, j], 1.0e-6)
        peak = wp.max(peak, wp.abs(joint_vel[world, j]) / lim)
    return peak


def _max_joint_vel_ratio_torch(
    joint_vel: torch.Tensor,
    soft_joint_vel_limits: torch.Tensor,
    joint_ids: torch.Tensor,
) -> torch.Tensor:
    j_ids = joint_ids.long()
    lim = soft_joint_vel_limits.index_select(1, j_ids).clamp(min=1.0e-6)
    return (joint_vel.index_select(1, j_ids).abs() / lim).amax(dim=-1)


max_joint_vel_ratio = Term(torch=_max_joint_vel_ratio_torch, warp=_max_joint_vel_ratio)
"""Instantaneous maximum ``|qd| / soft_joint_vel_limit`` across ``joint_ids``."""


@wp.func
def _episode_max(world: int, value: wp.array(dtype=float), peak: wp.array(dtype=float)) -> float:
    p = wp.max(peak[world], value[world])
    peak[world] = p
    return p


def _episode_max_torch(value: torch.Tensor, peak: torch.Tensor) -> torch.Tensor:
    torch.maximum(peak, value, out=peak)
    return peak


episode_max = Term(torch=_episode_max_torch, warp=_episode_max, state={"peak": State()})
"""Running maximum of ``value`` over the current episode."""


# ---------------------------------------------------------------------------
# Consistent-frame velocity errors, episode RMSE, and survival-gated success
# ---------------------------------------------------------------------------


@wp.func
def _lin_vel_xy_yaw_error(
    world: int,
    command: wp.array2d(dtype=float),
    root_link_pose_w: wp.array(dtype=wp.transformf),
    root_com_vel_w: wp.array(dtype=wp.spatial_vectorf),
) -> float:
    quat = yaw_quat_wp(wp.transform_get_rotation(root_link_pose_w[world]))
    vel = wp.quat_rotate_inv(quat, wp.spatial_top(root_com_vel_w[world]))
    ex = command[world, 0] - vel[0]
    ey = command[world, 1] - vel[1]
    return wp.sqrt(ex * ex + ey * ey)


def _lin_vel_xy_yaw_error_torch(
    command: torch.Tensor,
    root_link_pose_w: torch.Tensor,
    root_com_vel_w: torch.Tensor,
) -> torch.Tensor:
    quat = math_utils.yaw_quat(root_link_pose_w[:, 3:7])
    vel = math_utils.quat_apply_inverse(quat, root_com_vel_w[:, :3])
    return (command[:, :2] - vel[:, :2]).norm(dim=-1)


lin_vel_xy_yaw_error = Term(torch=_lin_vel_xy_yaw_error_torch, warp=_lin_vel_xy_yaw_error)
"""Planar linear velocity tracking error norm [m/s] in the gravity-aligned root yaw frame."""


@wp.func
def _ang_vel_z_world_error(
    world: int,
    command: wp.array2d(dtype=float),
    root_com_vel_w: wp.array(dtype=wp.spatial_vectorf),
) -> float:
    return wp.abs(command[world, 2] - wp.spatial_bottom(root_com_vel_w[world])[2])


ang_vel_z_world_error = Term(
    torch=lambda command, root_com_vel_w: (command[:, 2] - root_com_vel_w[:, 5]).abs(),
    warp=_ang_vel_z_world_error,
)
"""Yaw angular velocity tracking error [rad/s] around the world vertical axis."""


@wp.func
def _episode_rms(
    world: int,
    value: wp.array(dtype=float),
    sum_sq: wp.array(dtype=float),
    count: wp.array(dtype=float),
) -> float:
    v = value[world]
    sum_sq[world] = sum_sq[world] + v * v
    count[world] = count[world] + 1.0
    return wp.sqrt(sum_sq[world] / count[world])


def _episode_rms_torch(value: torch.Tensor, sum_sq: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    sum_sq.add_(value * value)
    count.add_(1.0)
    return (sum_sq / count).sqrt()


episode_rms = Term(torch=_episode_rms_torch, warp=_episode_rms, state={"sum_sq": State(), "count": State()})
"""Running RMS (RMSE when fed an error quantity) over the current episode."""


@wp.func
def _success_survived(
    world: int,
    first: wp.array(dtype=float),
    second: wp.array(dtype=float),
    time_out: wp.array(dtype=wp.bool),
    first_max: float,
    second_max: float,
) -> float:
    ok = time_out[world] and first[world] < first_max and second[world] < second_max
    return wp.where(ok, 1.0, 0.0)


def _success_survived_torch(
    first: torch.Tensor,
    second: torch.Tensor,
    time_out: torch.Tensor,
    *,
    first_max: float,
    second_max: float,
) -> torch.Tensor:
    return (time_out & (first < first_max) & (second < second_max)).float()


success_survived = Term(torch=_success_survived_torch, warp=_success_survived)
"""1.0 iff the episode reached timeout (did not fall) AND both metrics are below their thresholds."""


# ---------------------------------------------------------------------------
# randomize_uniform_friction (one uniform friction sample per env across all robot shapes)
# ---------------------------------------------------------------------------


def _randomize_uniform_friction(
    mask: torch.Tensor,
    rng: torch.Tensor,
    asset: Any,
    body_ids: torch.Tensor,
    *,
    cache: dict[str, Any],
    friction_range: tuple[float, float],
    restitution_range: tuple[float, float],
    num_buckets: int | None = None,
) -> None:
    writer = cache["writer"]
    low_f, high_f = friction_range
    if num_buckets is None:
        f_one = uniform(rng, low_f, high_f, (1,), offset=0)
    else:
        bucket = (uniform(rng, 0.0, 1.0, (1,), offset=0) * num_buckets).floor().clamp(max=num_buckets - 1)
        f_one = low_f + (high_f - low_f) * (bucket + 0.5) / num_buckets
    friction = f_one.expand(-1, writer.num_shapes).contiguous()

    low_r, high_r = restitution_range
    if num_buckets is None:
        r_one = uniform(rng, low_r, high_r, (1,), offset=1)
    else:
        bucket_r = (uniform(rng, 0.0, 1.0, (1,), offset=1) * num_buckets).floor().clamp(max=num_buckets - 1)
        r_one = low_r + (high_r - low_r) * (bucket_r + 0.5) / num_buckets
    restitution = r_one.expand(-1, writer.num_shapes).contiguous()

    writer.write_mask(friction, restitution, mask)


randomize_uniform_friction = Term(
    torch=_randomize_uniform_friction,
    init=_init_rigid_body_material,
    random=True,
)
"""Draw one friction and restitution value per world and apply uniformly to every selected collision shape."""


# ---------------------------------------------------------------------------
# energy_l1
# ---------------------------------------------------------------------------


@wp.func
def _energy_l1(
    world: int,
    joint_vel: wp.array2d(dtype=float),
    applied_effort: wp.array2d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32),
) -> float:
    total = float(0.0)
    for k in range(joint_ids.shape[0]):
        j = joint_ids[k]
        total += wp.abs(joint_vel[world, j] * applied_effort[world, j])
    return total


def _energy_l1_torch(
    joint_vel: torch.Tensor,
    applied_effort: torch.Tensor,
    joint_ids: torch.Tensor,
) -> torch.Tensor:
    j_ids = joint_ids.long()
    return (joint_vel.index_select(1, j_ids) * applied_effort.index_select(1, j_ids)).abs().sum(dim=-1)


energy_l1 = Term(torch=_energy_l1_torch, warp=_energy_l1)
"""Mechanical power penalty `sum(|joint_vel * applied_effort|)` across `joint_ids`."""


# ---------------------------------------------------------------------------
# illegal_ground_contact (isolates ground hits from self-collision brushes)
# ---------------------------------------------------------------------------


@wp.func
def _illegal_ground_contact(
    world: int,
    normal_force_matrix_w: wp.array3d(dtype=wp.vec3f),
    body_ids: wp.array(dtype=wp.int32),
    filter_index: int,
    threshold: float,
) -> bool:
    hit = bool(False)
    for k in range(body_ids.shape[0]):
        if wp.length(normal_force_matrix_w[world, body_ids[k], filter_index]) > threshold:
            hit = True
    return hit


def _illegal_ground_contact_torch(
    normal_force_matrix_w: torch.Tensor,
    body_ids: torch.Tensor,
    *,
    filter_index: int = 0,
    threshold: float = 1.0,
) -> torch.Tensor:
    forces = normal_force_matrix_w.index_select(1, body_ids.long())[:, :, filter_index]
    return (forces.norm(dim=-1) > threshold).any(dim=-1)


illegal_ground_contact = Term(torch=_illegal_ground_contact_torch, warp=_illegal_ground_contact)
"""Terminate if any selected body contacts the filtered ground shape above ``threshold`` [N]."""
