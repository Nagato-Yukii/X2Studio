"""Shared dual Warp + Torch MDP2 atomic terms for X2Studio locomotion tasks."""

from __future__ import annotations

from typing import Any

import torch
import warp as wp

from isaaclab.utils import math as math_utils
from isaaclab.utils.warp.math import yaw_quat as yaw_quat_wp
from isaaclab_experimental.mdp2.eager import TermContext
from isaaclab_experimental.mdp2.mdp.events import _init_rigid_body_material
from isaaclab_experimental.mdp2.mdp.rewards import _align_foot_contacts, contact_mask_torch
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


@wp.func
def _is_cmd_active(command: wp.array2d(dtype=float), world: int, lin_thresh: float, ang_thresh: float) -> bool:
    vx = command[world, 0]
    vy = command[world, 1]
    wz = command[world, 2]
    return wp.sqrt(vx * vx + vy * vy) > lin_thresh or wp.abs(wz) > ang_thresh


# ---------------------------------------------------------------------------
# action_delay_command (per-episode integer delay in {min_delay_steps..max_delay_steps})
# ---------------------------------------------------------------------------


@wp.func
def _action_delay_command(
    world: int,
    command: wp.array2d(dtype=float),
    min_delay_steps: int,
    max_delay_steps: int,
    rng: wp.int32,
):
    span = float(max_delay_steps - min_delay_steps + 1)
    u = wp.randf(wp.rand_init(rng, 0), 0.0, span)
    d = min_delay_steps + wp.min(int(wp.floor(u)), max_delay_steps - min_delay_steps)
    command[world, 0] = float(d)


def _action_delay_command_torch(
    mask: torch.Tensor,
    command: torch.Tensor,
    rng: torch.Tensor,
    *,
    min_delay_steps: int,
    max_delay_steps: int,
) -> None:
    span = float(max_delay_steps - min_delay_steps + 1)
    u = uniform(rng, 0.0, span, offset=0)
    sampled = min_delay_steps + torch.floor(u).clamp(max=max_delay_steps - min_delay_steps)
    command.copy_(torch.where(mask[:, None], sampled[:, None], command))


action_delay_command = Term(
    torch=_action_delay_command_torch,
    warp=_action_delay_command,
    shape=("worlds", 1),
    random=True,
)
"""Sample one integer control-step delay per episode in ``[min_delay_steps, max_delay_steps]``."""


# ---------------------------------------------------------------------------
# standing_env_command (per-episode dedicated standing env flag)
# ---------------------------------------------------------------------------


@wp.func
def _standing_env_command(
    world: int,
    command: wp.array2d(dtype=float),
    rel_standing_envs: float,
    rng: wp.int32,
):
    standing = wp.randf(wp.rand_init(rng, 0)) < rel_standing_envs
    command[world, 0] = wp.where(standing, 1.0, 0.0)


def _standing_env_command_torch(
    mask: torch.Tensor,
    command: torch.Tensor,
    rng: torch.Tensor,
    *,
    rel_standing_envs: float,
) -> None:
    u = uniform(rng, 0.0, 1.0, offset=0)
    flag = (u < rel_standing_envs).float()[:, None]
    command.copy_(torch.where(mask[:, None], flag, command))


standing_env_command = Term(
    torch=_standing_env_command_torch,
    warp=_standing_env_command,
    shape=("worlds", 1),
    random=True,
)
"""Sample once per episode whether an env is a dedicated standing env (1.0) or walking env (0.0)."""


# ---------------------------------------------------------------------------
# delayed_joint_position_action (0, 20, 40, 60 ms at 50 Hz = 0..3 control steps)
# ---------------------------------------------------------------------------


def _init_delayed_action(ctx: TermContext, *, scale_map: dict[str, float], **params: Any) -> None:
    asset = ctx.entity("joint_ids")
    joint_ids = ctx.inputs["joint_ids"].long().tolist()
    names = list(asset.joint_names)
    scales = [float(scale_map[names[j]]) for j in joint_ids]
    ctx.state["scales"].copy_(torch.tensor(scales, dtype=torch.float32, device=ctx.state["scales"].device))


@wp.func
def _reset_delayed_action(world: int, history: wp.array3d(dtype=float)):
    slots = history.shape[1]
    n_j = history.shape[2]
    for s in range(slots):
        for k in range(n_j):
            history[world, s, k] = 0.0


def _reset_delayed_action_torch(mask: torch.Tensor, history: torch.Tensor) -> None:
    history.copy_(torch.where(mask[:, None, None], torch.zeros_like(history), history))


@wp.func
def _compute_delayed_action(
    world: int,
    action: wp.array2d(dtype=float),
    joint_pos_target: wp.array2d(dtype=float),
    default_joint_pos: wp.array2d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32),
    delay_cmd: wp.array2d(dtype=float),
    history: wp.array3d(dtype=float),
    scales: wp.array(dtype=float),
):
    slots = history.shape[1]
    n_j = joint_ids.shape[0]
    d = int(delay_cmd[world, 0])
    if d < 0:
        d = 0
    if d >= slots:
        d = slots - 1

    # Shift delay line: slot 3 <- 2 <- 1 <- 0 <- current action.
    for k in range(n_j):
        for s in range(slots - 1, 0, -1):
            history[world, s, k] = history[world, s - 1, k]
        history[world, 0, k] = action[world, k]
        j = joint_ids[k]
        joint_pos_target[world, j] = default_joint_pos[world, j] + scales[k] * history[world, d, k]


def _compute_delayed_action_torch(
    action: torch.Tensor,
    joint_pos_target: torch.Tensor,
    default_joint_pos: torch.Tensor,
    joint_ids: torch.Tensor,
    delay_cmd: torch.Tensor,
    history: torch.Tensor,
    scales: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> None:
    if mask is None:
        history[:, 1:, :].copy_(history[:, :-1, :].clone())
        history[:, 0, :].copy_(action)
    else:
        shifted = torch.cat([action[:, None, :], history[:, :-1, :]], dim=1)
        history.copy_(torch.where(mask[:, None, None], shifted, history))

    idx = delay_cmd[:, 0].long().clamp(0, history.shape[1] - 1)
    world_ids = torch.arange(action.shape[0], device=action.device)
    delayed = history[world_ids, idx, :]
    j_ids = joint_ids.long()
    target = default_joint_pos[:, j_ids] + delayed * scales[None, :]
    if mask is not None:
        target = torch.where(mask[:, None], target, joint_pos_target[:, j_ids])
    joint_pos_target[:, j_ids] = target


delayed_joint_position_action = Term(
    torch=Implementation(compute=_compute_delayed_action_torch, reset=_reset_delayed_action_torch),
    warp=Implementation(compute=_compute_delayed_action, reset=_reset_delayed_action),
    shape=("worlds", "joint_ids"),
    init=_init_delayed_action,
    state={
        # 4 slots cover 0, 1, 2, 3 control steps = {0, 20, 40, 60} ms at 50 Hz.
        "history": State(shape=("worlds", 4, "joint_ids"), initial=0.0),
        "scales": State(shape=("joint_ids",), persistent=True),
    },
    random=False,
)
"""Per-joint scaled position action with delay line driven by ``action_delay_command``."""


# ---------------------------------------------------------------------------
# curriculum_velocity_command (2-stage interpolation + dedicated standing env + deadzone)
# ---------------------------------------------------------------------------


@wp.func
def _curriculum_velocity_command(
    world: int,
    command: wp.array2d(dtype=float),
    progress: wp.array(dtype=float),
    standing_env: wp.array2d(dtype=float),
    stage1_lin_vel_x: wp.vec2f,
    stage2_lin_vel_x: wp.vec2f,
    stage1_lin_vel_y: wp.vec2f,
    stage2_lin_vel_y: wp.vec2f,
    stage1_ang_vel_z: wp.vec2f,
    stage2_ang_vel_z: wp.vec2f,
    deadzone: float,
    rng: wp.int32,
):
    p = wp.clamp(progress[world], 0.0, 1.0)
    vx_lo = stage1_lin_vel_x[0] + (stage2_lin_vel_x[0] - stage1_lin_vel_x[0]) * p
    vx_hi = stage1_lin_vel_x[1] + (stage2_lin_vel_x[1] - stage1_lin_vel_x[1]) * p
    vy_lo = stage1_lin_vel_y[0] + (stage2_lin_vel_y[0] - stage1_lin_vel_y[0]) * p
    vy_hi = stage1_lin_vel_y[1] + (stage2_lin_vel_y[1] - stage1_lin_vel_y[1]) * p
    wz_lo = stage1_ang_vel_z[0] + (stage2_ang_vel_z[0] - stage1_ang_vel_z[0]) * p
    wz_hi = stage1_ang_vel_z[1] + (stage2_ang_vel_z[1] - stage1_ang_vel_z[1]) * p

    is_standing = standing_env[world, 0] > 0.5
    vx = wp.randf(wp.rand_init(rng, 0), vx_lo, vx_hi)
    vy = wp.randf(wp.rand_init(rng, 1), vy_lo, vy_hi)
    wz = wp.randf(wp.rand_init(rng, 2), wz_lo, wz_hi)

    if is_standing or (wp.sqrt(vx * vx + vy * vy) < deadzone and wp.abs(wz) < deadzone):
        command[world, 0] = 0.0
        command[world, 1] = 0.0
        command[world, 2] = 0.0
    else:
        command[world, 0] = vx
        command[world, 1] = vy
        command[world, 2] = wz


def _curriculum_velocity_command_torch(
    mask: torch.Tensor,
    command: torch.Tensor,
    progress: torch.Tensor,
    standing_env: torch.Tensor,
    rng: torch.Tensor,
    *,
    stage1_lin_vel_x: tuple[float, float],
    stage2_lin_vel_x: tuple[float, float],
    stage1_lin_vel_y: tuple[float, float],
    stage2_lin_vel_y: tuple[float, float],
    stage1_ang_vel_z: tuple[float, float],
    stage2_ang_vel_z: tuple[float, float],
    deadzone: float = 0.05,
) -> None:
    p = progress.clamp(0.0, 1.0)
    u0 = uniform(rng, 0.0, 1.0, offset=0)
    u1 = uniform(rng, 0.0, 1.0, offset=1)
    u2 = uniform(rng, 0.0, 1.0, offset=2)

    vx_lo = stage1_lin_vel_x[0] + (stage2_lin_vel_x[0] - stage1_lin_vel_x[0]) * p
    vx_hi = stage1_lin_vel_x[1] + (stage2_lin_vel_x[1] - stage1_lin_vel_x[1]) * p
    vy_lo = stage1_lin_vel_y[0] + (stage2_lin_vel_y[0] - stage1_lin_vel_y[0]) * p
    vy_hi = stage1_lin_vel_y[1] + (stage2_lin_vel_y[1] - stage1_lin_vel_y[1]) * p
    wz_lo = stage1_ang_vel_z[0] + (stage2_ang_vel_z[0] - stage1_ang_vel_z[0]) * p
    wz_hi = stage1_ang_vel_z[1] + (stage2_ang_vel_z[1] - stage1_ang_vel_z[1]) * p

    vx = vx_lo + (vx_hi - vx_lo) * u0
    vy = vy_lo + (vy_hi - vy_lo) * u1
    wz = wz_lo + (wz_hi - wz_lo) * u2
    vel = torch.stack([vx, vy, wz], dim=-1)

    is_standing = standing_env[:, 0] > 0.5
    small = (vel[:, :2].norm(dim=-1) < deadzone) & (vel[:, 2].abs() < deadzone)
    vel = torch.where((is_standing | small)[:, None], torch.zeros_like(vel), vel)
    command.copy_(torch.where(mask[:, None], vel, command))


curriculum_velocity_command = Term(
    torch=_curriculum_velocity_command_torch,
    warp=_curriculum_velocity_command,
    shape=("worlds", 3),
    random=True,
)
"""2-stage curriculum base velocity command honoring per-episode ``standing_env`` and deadzone."""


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
# soft_landing (peak touchdown normal-force excess over full control-step history)
# ---------------------------------------------------------------------------


@wp.func
def _soft_landing(
    world: int,
    net_normal_forces_w_history: wp.array3d(dtype=wp.vec3f),
    current_contact_time: wp.array2d(dtype=float),
    last_air_time: wp.array2d(dtype=float),
    body_ids: wp.array(dtype=wp.int32),
    aligned_sensor_ids: wp.array(dtype=float),
    step_dt: float,
    force_threshold: float,
    min_air_time: float,
    impact_force_ref: float,
) -> float:
    total = float(0.0)
    history_len = net_normal_forces_w_history.shape[1]
    for k in range(body_ids.shape[0]):
        s = int(aligned_sensor_ids[k])
        ct = current_contact_time[world, s]
        first_contact = ct > 0.0 and ct <= step_dt + 1.0e-4 and last_air_time[world, s] > min_air_time
        if first_contact:
            peak_f = float(0.0)
            for t in range(history_len):
                peak_f = wp.max(peak_f, wp.length(net_normal_forces_w_history[world, t, s]))
            if peak_f > force_threshold and peak_f > impact_force_ref:
                total += wp.min((peak_f - impact_force_ref) / impact_force_ref, 5.0)
    return total


def _soft_landing_torch(
    net_normal_forces_w_history: torch.Tensor,
    current_contact_time: torch.Tensor,
    last_air_time: torch.Tensor,
    body_ids: torch.Tensor,
    aligned_sensor_ids: torch.Tensor,
    *,
    step_dt: float,
    force_threshold: float = 1.0,
    min_air_time: float = 0.02,
    impact_force_ref: float = 350.0,
) -> torch.Tensor:
    s_ids = aligned_sensor_ids.long()
    ct = current_contact_time.index_select(1, s_ids)
    lat = last_air_time.index_select(1, s_ids)
    first_contact = (ct > 0.0) & (ct <= step_dt + 1.0e-4) & (lat > min_air_time)
    peak_f = net_normal_forces_w_history.index_select(2, s_ids).norm(dim=-1).amax(dim=1)
    excess = ((peak_f - impact_force_ref) / impact_force_ref).clamp(min=0.0, max=5.0)
    active = first_contact & (peak_f > force_threshold)
    return (excess * active).sum(dim=1)


def _align_foot_contacts_with_params(ctx: TermContext, **params: Any) -> None:
    _align_foot_contacts(ctx)


soft_landing = Term(
    torch=_soft_landing_torch,
    warp=_soft_landing,
    init=_align_foot_contacts_with_params,
    state={"aligned_sensor_ids": State(("body_ids",), initial=float("nan"), persistent=True)},
)
"""Penalize excessive peak touchdown normal force across the full control-step contact history."""


# ---------------------------------------------------------------------------
# feet_air_time_omni_biped
# ---------------------------------------------------------------------------


@wp.func
def _feet_air_time_omni_biped(
    world: int,
    current_air_time: wp.array2d(dtype=float),
    current_contact_time: wp.array2d(dtype=float),
    command: wp.array2d(dtype=float),
    body_ids: wp.array(dtype=wp.int32),
    threshold: float,
    overstay_scale: float,
    lin_threshold: float,
    ang_threshold: float,
) -> float:
    if not _is_cmd_active(command, world, lin_threshold, ang_threshold):
        return 0.0

    contacts = int(0)
    min_duration = threshold
    overstay = float(0.0)
    for k in range(body_ids.shape[0]):
        body = body_ids[k]
        air_time = current_air_time[world, body]
        contact_time = current_contact_time[world, body]
        in_contact = contact_time > 0.0
        contacts += int(in_contact)
        min_duration = wp.min(min_duration, wp.where(in_contact, contact_time, air_time))
        overstay += wp.max(air_time - threshold, 0.0)
    reward = wp.where(contacts == 1, min_duration, 0.0)
    return reward - wp.max(overstay_scale, 0.0) * overstay


def _feet_air_time_omni_biped_torch(
    current_air_time: torch.Tensor,
    current_contact_time: torch.Tensor,
    command: torch.Tensor,
    body_ids: torch.Tensor,
    *,
    threshold: float,
    overstay_scale: float,
    lin_threshold: float = 0.05,
    ang_threshold: float = 0.05,
) -> torch.Tensor:
    b_ids = body_ids.long()
    air_time = current_air_time.index_select(1, b_ids)
    contact_time = current_contact_time.index_select(1, b_ids)
    in_contact = contact_time > 0.0
    mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = in_contact.sum(dim=1) == 1
    reward = torch.where(single_stance, mode_time.amin(dim=1), 0.0).clamp(max=threshold)
    reward -= max(overstay_scale, 0.0) * (air_time - threshold).clamp(min=0.0).sum(dim=1)
    active = (command[:, :2].norm(dim=1) > lin_threshold) | (command[:, 2].abs() > ang_threshold)
    return reward * active


feet_air_time_omni_biped = Term(
    torch=_feet_air_time_omni_biped_torch,
    warp=_feet_air_time_omni_biped,
)
"""Reward single-stance alternating stepping for both planar motion AND in-place yaw turning."""


# ---------------------------------------------------------------------------
# feet_clearance_swing (non-contact masked, exact 12-sphere sole height, std^2)
# ---------------------------------------------------------------------------


@wp.func
def _feet_clearance_swing(
    world: int,
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    body_com_vel_w: wp.array2d(dtype=wp.spatial_vectorf),
    net_normal_forces_w_history: wp.array3d(dtype=wp.vec3f),
    command: wp.array2d(dtype=float),
    body_ids: wp.array(dtype=wp.int32),
    aligned_sensor_ids: wp.array(dtype=float),
    target_clearance: float,
    std: float,
    tanh_mult: float,
    force_threshold: float,
    lin_threshold: float,
    ang_threshold: float,
) -> float:
    if not _is_cmd_active(command, world, lin_threshold, ang_threshold):
        return 0.0

    inv_var = 1.0 / (std * std)
    history_len = net_normal_forces_w_history.shape[1]
    reward = float(0.0)
    for k in range(body_ids.shape[0]):
        s = int(aligned_sensor_ids[k])
        touching = bool(False)
        for t in range(history_len):
            touching = touching or wp.length(net_normal_forces_w_history[world, t, s]) > force_threshold
        if not touching:
            b = body_ids[k]
            h = _foot_min_clearance_wp(body_link_pose_w[world, b])
            vel = wp.spatial_top(body_com_vel_w[world, b])
            v_xy = wp.sqrt(vel[0] * vel[0] + vel[1] * vel[1])
            dz = h - target_clearance
            reward += wp.tanh(tanh_mult * v_xy) * wp.exp(-(dz * dz) * inv_var)
    return reward


def _feet_clearance_swing_torch(
    body_link_pose_w: torch.Tensor,
    body_com_vel_w: torch.Tensor,
    net_normal_forces_w_history: torch.Tensor,
    command: torch.Tensor,
    body_ids: torch.Tensor,
    aligned_sensor_ids: torch.Tensor,
    *,
    target_clearance: float,
    std: float,
    tanh_mult: float,
    force_threshold: float = 1.0,
    lin_threshold: float = 0.05,
    ang_threshold: float = 0.05,
) -> torch.Tensor:
    b_ids = body_ids.long()
    s_ids = aligned_sensor_ids.long()
    swing = ~contact_mask_torch(net_normal_forces_w_history, s_ids, force_threshold)
    h = _foot_min_clearance_torch(body_link_pose_w.index_select(1, b_ids))
    v_xy = body_com_vel_w.index_select(1, b_ids)[..., :2].norm(dim=-1)
    per_foot = torch.tanh(tanh_mult * v_xy) * torch.exp(-((h - target_clearance) ** 2) / (std * std))
    active = (command[:, :2].norm(dim=1) > lin_threshold) | (command[:, 2].abs() > ang_threshold)
    return (per_foot * swing).sum(dim=1) * active


feet_clearance_swing = Term(
    torch=_feet_clearance_swing_torch,
    warp=_feet_clearance_swing,
    init=_align_foot_contacts_with_params,
    state={"aligned_sensor_ids": State(("body_ids",), initial=float("nan"), persistent=True)},
)
"""Reward exact 12-sphere foot-sole clearance during non-contact swing; strictly 0 when stationary or in stance."""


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
# feet_contact_without_cmd
# ---------------------------------------------------------------------------


@wp.func
def _feet_contact_without_cmd(
    world: int,
    net_normal_forces_w_history: wp.array3d(dtype=wp.vec3f),
    command: wp.array2d(dtype=float),
    body_ids: wp.array(dtype=wp.int32),
    force_threshold: float,
    lin_threshold: float,
    ang_threshold: float,
) -> float:
    if _is_cmd_active(command, world, lin_threshold, ang_threshold):
        return 0.0
    contacts = int(0)
    for k in range(body_ids.shape[0]):
        f = net_normal_forces_w_history[world, 0, body_ids[k]]
        if wp.length(f) > force_threshold:
            contacts += 1
    return wp.where(contacts == body_ids.shape[0], 1.0, 0.0)


def _feet_contact_without_cmd_torch(
    net_normal_forces_w_history: torch.Tensor,
    command: torch.Tensor,
    body_ids: torch.Tensor,
    *,
    force_threshold: float = 1.0,
    lin_threshold: float = 0.05,
    ang_threshold: float = 0.05,
) -> torch.Tensor:
    touching = contact_mask_torch(net_normal_forces_w_history[:, :1], body_ids.long(), force_threshold)
    all_planted = (touching.sum(dim=-1) == body_ids.numel()).float()
    idle = (command[:, :2].norm(dim=1) <= lin_threshold) & (command[:, 2].abs() <= ang_threshold)
    return all_planted * idle


feet_contact_without_cmd = Term(
    torch=_feet_contact_without_cmd_torch,
    warp=_feet_contact_without_cmd,
)
"""Reward having both feet planted on the ground when the velocity command is zero."""


# ---------------------------------------------------------------------------
# stand_still_joint_deviation_l1
# ---------------------------------------------------------------------------


@wp.func
def _stand_still_joint_deviation_l1(
    world: int,
    joint_pos: wp.array2d(dtype=float),
    default_joint_pos: wp.array2d(dtype=float),
    command: wp.array2d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32),
    lin_threshold: float,
    ang_threshold: float,
) -> float:
    if _is_cmd_active(command, world, lin_threshold, ang_threshold):
        return 0.0
    total = float(0.0)
    for k in range(joint_ids.shape[0]):
        j = joint_ids[k]
        total += wp.abs(joint_pos[world, j] - default_joint_pos[world, j])
    return total


def _stand_still_joint_deviation_l1_torch(
    joint_pos: torch.Tensor,
    default_joint_pos: torch.Tensor,
    command: torch.Tensor,
    joint_ids: torch.Tensor,
    *,
    lin_threshold: float = 0.05,
    ang_threshold: float = 0.05,
) -> torch.Tensor:
    j_ids = joint_ids.long()
    dev = (joint_pos.index_select(1, j_ids) - default_joint_pos.index_select(1, j_ids)).abs().sum(dim=-1)
    idle = (command[:, :2].norm(dim=1) <= lin_threshold) & (command[:, 2].abs() <= ang_threshold)
    return dev * idle


stand_still_joint_deviation_l1 = Term(
    torch=_stand_still_joint_deviation_l1_torch,
    warp=_stand_still_joint_deviation_l1,
)
"""Penalize L1 joint deviation from the default posture when the velocity command is zero."""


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
