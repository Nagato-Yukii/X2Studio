"""Dual-backend observations and rewards specific to X2 Ultra DreamWaQ (G1DWAQ_Lab ae6bd92)."""

import torch
import warp as wp

from isaaclab.terrains import TerrainImporter
from isaaclab.utils.math import quat_apply_inverse
from isaaclab.utils.warp import convert_to_warp_mesh
from isaaclab.utils.warp.math import yaw_quat
from isaaclab_experimental.mdp2 import State, Term, TermContext
from isaaclab_experimental.mdp2.mdp.rewards import contact_count, contact_mask_torch
from isaaclab_experimental.mdp2.rng import uniform

from .terms import _foot_min_clearance_torch, _foot_min_clearance_wp, _init_feet_clearance


class DreamWaQTerrainImporter(TerrainImporter):
    """Build the scan BVH once from the exact mesh imported for collision."""

    def import_mesh(self, name, mesh):
        super().import_mesh(name, mesh)
        self.scan_mesh = convert_to_warp_mesh(mesh.vertices, mesh.faces, self.device)


def _init_delay(ctx: TermContext, min_delay: int, max_delay: int):
    if type(min_delay) is not int or type(max_delay) is not int or not 0 <= min_delay <= max_delay <= 2:
        raise ValueError("Action delays must be integers satisfying 0 <= min_delay <= max_delay <= 2.")


@wp.func
def _action_delay(world: int, command: wp.array2d(dtype=float), rng: wp.int32, min_delay: int, max_delay: int):
    sample = wp.randf(wp.rand_init(rng, 0))
    command[world, 0] = float(min_delay) + wp.floor(sample * float(max_delay - min_delay + 1))


def _action_delay_torch(mask, command, rng, min_delay, max_delay):
    sample = uniform(rng, 0.0, 1.0)
    delay = min_delay + (sample * (max_delay - min_delay + 1)).floor()
    command[:, 0].copy_(torch.where(mask, delay, command[:, 0]))


action_delay = Term(
    torch=_action_delay_torch, warp=_action_delay, init=_init_delay, shape=("worlds", 1), random=True,
)


def _init_joint_scales(ctx: TermContext, action_scales):
    names = ctx.scene_data.schema.entities[ctx.selectors["joint_ids"].entity].names["joints"]
    scales = ctx.state["scales"]
    scales.copy_(scales.new_tensor([action_scales[names[j]] for j in ctx.inputs["joint_ids"].tolist()]))


@wp.func
def _delayed_joint_pos(
    world: int, action: wp.array2d(dtype=float), delay: wp.array2d(dtype=float), buf: wp.array3d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32), scales: wp.array(dtype=float),
    default_joint_pos: wp.array2d(dtype=float), joint_pos_target: wp.array2d(dtype=float),
):
    d = int(delay[world, 0])
    for k in range(joint_ids.shape[0]):
        j = joint_ids[k]
        value = wp.where(d == 0, action[world, k], wp.where(d == 1, buf[world, 0, k], buf[world, 1, k]))
        joint_pos_target[world, j] = default_joint_pos[world, j] + scales[k] * value
        buf[world, 1, k] = buf[world, 0, k]
        buf[world, 0, k] = action[world, k]


def _delayed_joint_pos_torch(action, delay, buf, joint_ids, scales, default_joint_pos, joint_pos_target, mask):
    value = torch.where(delay == 0, action, torch.where(delay == 1, buf[:, 0], buf[:, 1]))
    target = default_joint_pos[:, joint_ids] + scales * value
    history = torch.stack((action, buf[:, 0]), dim=1)
    if mask is not None:
        target = torch.where(mask[:, None], target, joint_pos_target[:, joint_ids])
        history = torch.where(mask[:, None, None], history, buf)
    joint_pos_target[:, joint_ids] = target
    buf.copy_(history)


# Only the target is delayed. MDP2 keeps the raw policy output in last_action.
delayed_joint_pos = Term(
    torch=_delayed_joint_pos_torch, warp=_delayed_joint_pos, init=_init_joint_scales, shape=("worlds", "joint_ids"),
    state={"buf": State(("worlds", 2, "joint_ids")), "scales": State(("joint_ids",), persistent=True)},
)


def _init_scan(ctx: TermContext):
    ctx.cache["mesh"] = ctx.scene_data.scene.terrain.scan_mesh


@wp.kernel
def _scan_kernel(
    mesh: wp.uint64, poses: wp.array2d(dtype=wp.transformf), ids: wp.array(dtype=wp.int32),
    out: wp.array2d(dtype=float),
):
    world, ray = wp.tid()
    torso = poses[world, ids[0]]
    yaw = yaw_quat(wp.transform_get_rotation(torso))
    # GridPatternCfg ordering="xy": x varies fastest. Cast from 20 m above the torso.
    xy = wp.vec3f(float(ray % 17 - 8) * 0.1, float(ray // 17 - 5) * 0.1, 0.0)
    origin = wp.transform_get_translation(torso) + wp.quat_rotate(yaw, xy) + wp.vec3f(0.0, 0.0, 20.0)
    hit = wp.mesh_query_ray(mesh, origin, wp.vec3f(0.0, 0.0, -1.0), 1.0e6)
    out[world, ray] = wp.where(hit.result, hit.t - 20.0 - 0.5, -100.0)


def _scan_warp(body_link_pose_w, body_ids, cache, out):
    wp.launch(_scan_kernel, dim=out.shape, inputs=[cache["mesh"].id, body_link_pose_w, body_ids],
              outputs=[out], device=out.device)


def _scan_torch(body_link_pose_w, body_ids, cache):
    out = body_link_pose_w.new_empty((body_link_pose_w.shape[0], 187))
    _scan_warp(wp.from_torch(body_link_pose_w, dtype=wp.transformf), wp.from_torch(body_ids), cache, wp.from_torch(out))
    return out


height_scan = Term(torch=_scan_torch, warp=_scan_warp, init=_init_scan, shape=("worlds", 187))


@wp.func
def _leg_phase(steps: int, step_dt: float, leg: int) -> float:
    phase = (float(steps) * step_dt % 0.8) / 0.8
    return (phase + 0.5 * float(leg)) % 1.0


def _leg_phase_torch(steps, step_dt):
    phase = (steps.float() * step_dt % 0.8) / 0.8
    return torch.stack((phase, (phase + 0.5) % 1.0), dim=1)


@wp.func
def _gait_phase(world: int, index: int, episode_length: wp.array(dtype=wp.int32), step_dt: float) -> float:
    angle = 2.0 * wp.pi * _leg_phase(episode_length[world], step_dt, index % 2)
    return wp.where(index < 2, wp.sin(angle), wp.cos(angle))


def _gait_phase_torch(episode_length, *, step_dt):
    angle = 2.0 * torch.pi * _leg_phase_torch(episode_length, step_dt)
    return torch.cat((angle.sin(), angle.cos()), dim=1)


gait_phase = Term(torch=_gait_phase_torch, warp=_gait_phase, shape=("worlds", 4))


@wp.func
def _feet_state(
    world: int, index: int, root_link_pose_w: wp.array(dtype=wp.transformf),
    root_com_vel_w: wp.array(dtype=wp.spatial_vectorf), body_link_pose_w: wp.array2d(dtype=wp.transformf),
    body_com_vel_w: wp.array2d(dtype=wp.spatial_vectorf), history: wp.array3d(dtype=wp.vec3f),
    left_body: wp.array(dtype=wp.int32), right_body: wp.array(dtype=wp.int32),
    left_sensor: wp.array(dtype=wp.int32), right_sensor: wp.array(dtype=wp.int32),
) -> float:
    root = root_link_pose_w[world]
    if index == 20:
        return wp.transform_get_translation(root)[2]
    if index < 2:
        sid = wp.where(index == 0, left_sensor[0], right_sensor[0])
        for t in range(history.shape[1]):
            if wp.length(history[world, t, sid]) > 0.5:
                return 1.0
        return 0.0
    left = (index - 2) % 6 < 3
    axis = (index - 2) % 3
    if index >= 14:
        sensor = wp.where(left, left_sensor[0], right_sensor[0])
        return 0.01 * history[world, 0, sensor][axis]
    body = wp.where(left, left_body[0], right_body[0])
    delta = wp.transform_get_translation(body_link_pose_w[world, body]) - wp.transform_get_translation(root)
    if index >= 8:
        delta = wp.spatial_top(body_com_vel_w[world, body]) - wp.spatial_top(root_com_vel_w[world])
    return wp.quat_rotate_inv(wp.transform_get_rotation(root), delta)[axis]


def _feet_state_torch(
    root_link_pose_w, root_com_vel_w, body_link_pose_w, body_com_vel_w, history,
    left_body, right_body, left_sensor, right_sensor,
):
    bodies = torch.cat((left_body, right_body))
    forces = history.index_select(2, torch.cat((left_sensor, right_sensor)))
    contact = forces.norm(dim=-1).amax(dim=1) > 0.5
    q = root_link_pose_w[:, None, 3:]
    pos = quat_apply_inverse(q, body_link_pose_w[:, bodies, :3] - root_link_pose_w[:, None, :3])
    vel = quat_apply_inverse(q, body_com_vel_w[:, bodies, :3] - root_com_vel_w[:, None, :3])
    force = 0.01 * forces[:, 0].flatten(1)
    return torch.cat((contact, pos.flatten(1), vel.flatten(1), force, root_link_pose_w[:, 2:3]), dim=1)


feet_state = Term(torch=_feet_state_torch, warp=_feet_state, shape=("worlds", 21))


@wp.func
def _torso_contact(world: int, forces: wp.array3d(dtype=float), threshold: float) -> bool:
    for t in range(forces.shape[1]):
        if forces[world, t, 0] > threshold:
            return True
    return False


torso_contact = Term(torch=lambda forces, threshold: (forces[:, :, 0] > threshold).any(1), warp=_torso_contact)


@wp.func
def _energy(
    world: int, joint_vel: wp.array2d(dtype=float), applied_effort: wp.array2d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32),
) -> float:
    total = float(0.0)
    for k in range(joint_ids.shape[0]):
        j = joint_ids[k]
        power = joint_vel[world, j] * applied_effort[world, j]
        total += power * power
    return wp.sqrt(total)


energy = Term(
    torch=lambda joint_vel, applied_effort, joint_ids: (joint_vel[:, joint_ids] * applied_effort[:, joint_ids]).norm(dim=1),
    warp=_energy,
)


@wp.func
def _dof_pos_limits(
    world: int, joint_pos: wp.array2d(dtype=float), soft_joint_pos_limits: wp.array2d(dtype=wp.vec2f),
    joint_ids: wp.array(dtype=wp.int32),
) -> float:
    # The reference applies its own soft_ratio to the asset's soft limits.
    total = float(0.0)
    for k in range(joint_ids.shape[0]):
        j = joint_ids[k]
        limits = soft_joint_pos_limits[world, j]
        q = joint_pos[world, j]
        total += wp.max(0.9 * limits[0] - q, 0.0) + wp.max(q - 0.9 * limits[1], 0.0)
    return total


def _dof_pos_limits_torch(joint_pos, soft_joint_pos_limits, joint_ids):
    lo, hi = (0.9 * soft_joint_pos_limits[:, joint_ids]).unbind(-1)
    q = joint_pos[:, joint_ids]
    return ((lo - q).clamp_min(0.0) + (q - hi).clamp_min(0.0)).sum(-1)


dof_pos_limits = Term(torch=_dof_pos_limits_torch, warp=_dof_pos_limits)


@wp.func
def _fly(world: int, history: wp.array3d(dtype=wp.vec3f), sensor_ids: wp.array(dtype=wp.int32)) -> float:
    return float(contact_count(world, history, sensor_ids, 1.0) == 0)


fly = Term(torch=lambda history, sensor_ids: (~contact_mask_torch(history, sensor_ids, 1.0).any(-1)).float(), warp=_fly)


@wp.func
def _gait_active(
    world: int, command: wp.array2d(dtype=float), root_com_vel_w: wp.array(dtype=wp.spatial_vectorf),
) -> bool:
    # Step immediately on command, or to recover from a push at zero command.
    v = wp.spatial_top(root_com_vel_w[world])
    wz = wp.spatial_bottom(root_com_vel_w[world])[2]
    return (wp.length(wp.vec2f(command[world, 0], command[world, 1])) >= 0.05 or wp.abs(command[world, 2]) >= 0.05
            or wp.length(wp.vec2f(v[0], v[1])) >= 0.3 or wp.abs(wz) >= 0.3)


def _gait_active_torch(command, root_com_vel_w):
    return ((command[:, :2].norm(dim=1) >= 0.05) | (command[:, 2].abs() >= 0.05)
            | (root_com_vel_w[:, :2].norm(dim=1) >= 0.3) | (root_com_vel_w[:, 5].abs() >= 0.3))


@wp.func
def _feet_air_time(
    world: int, current_air_time: wp.array2d(dtype=float), current_contact_time: wp.array2d(dtype=float),
    command: wp.array2d(dtype=float), root_com_vel_w: wp.array(dtype=wp.spatial_vectorf),
    sensor_ids: wp.array(dtype=wp.int32),
) -> float:
    if not _gait_active(world, command, root_com_vel_w):
        return 0.0
    contacts = int(0)
    duration = float(0.4)
    for i in range(2):
        j = sensor_ids[i]
        t = current_contact_time[world, j]
        contacts += int(t > 0.0)
        duration = wp.min(duration, wp.where(t > 0.0, t, current_air_time[world, j]))
    return wp.where(contacts == 1, duration, 0.0)


def _feet_air_time_torch(current_air_time, current_contact_time, command, root_com_vel_w, sensor_ids):
    t = current_contact_time[:, sensor_ids]
    contact = t > 0.0
    duration = torch.where(contact, t, current_air_time[:, sensor_ids]).amin(1).clamp_max(0.4)
    moving = _gait_active_torch(command, root_com_vel_w)
    return torch.where((contact.sum(1) == 1) & moving, duration, 0.0)


feet_air_time = Term(torch=_feet_air_time_torch, warp=_feet_air_time)


@wp.func
def _feet_force(world: int, history: wp.array3d(dtype=wp.vec3f), sensor_ids: wp.array(dtype=wp.int32)) -> float:
    # Peak simultaneous two-foot Fz norm over the control step. Cap only the excess above 500 N at 10 kN.
    peak = float(0.0)
    for t in range(history.shape[1]):
        fz = wp.vec2f(history[world, t, sensor_ids[0]][2], history[world, t, sensor_ids[1]][2])
        peak = wp.max(peak, wp.length(fz))
    return wp.clamp(peak - 500.0, 0.0, 10000.0)


def _feet_force_torch(history, sensor_ids):
    peak = history[:, :, sensor_ids, 2].norm(dim=-1).amax(dim=1)
    return (peak - 500.0).clamp(0.0, 10000.0)


feet_force = Term(torch=_feet_force_torch, warp=_feet_force)


@wp.func
def _feet_too_near(
    world: int, body_link_pose_w: wp.array2d(dtype=wp.transformf), body_ids: wp.array(dtype=wp.int32),
) -> float:
    a = wp.transform_get_translation(body_link_pose_w[world, body_ids[0]])
    b = wp.transform_get_translation(body_link_pose_w[world, body_ids[1]])
    return wp.max(0.2 - wp.length(a - b), 0.0)


def _feet_too_near_torch(body_link_pose_w, body_ids):
    a, b = body_link_pose_w[:, body_ids, :3].unbind(1)
    return (0.2 - (a - b).norm(dim=1)).clamp_min(0.0)


feet_too_near = Term(torch=_feet_too_near_torch, warp=_feet_too_near)


@wp.func
def _feet_stumble(world: int, history: wp.array3d(dtype=wp.vec3f), sensor_ids: wp.array(dtype=wp.int32)) -> float:
    for i in range(2):
        f = history[world, 0, sensor_ids[i]]
        if wp.length(wp.vec2f(f[0], f[1])) > 5.0 * wp.abs(f[2]):
            return 1.0
    return 0.0


def _feet_stumble_torch(history, sensor_ids):
    f = history[:, 0, sensor_ids]
    return (f[..., :2].norm(dim=-1) > 5.0 * f[..., 2].abs()).any(1).float()


feet_stumble = Term(torch=_feet_stumble_torch, warp=_feet_stumble)


@wp.func
def _alive(world: int, episode_length: wp.array(dtype=wp.int32)) -> float:
    return 1.0


alive = Term(torch=lambda episode_length: torch.ones_like(episode_length, dtype=torch.float32), warp=_alive)


@wp.func
def _idle(world: int, command: wp.array2d(dtype=float), root_com_vel_w: wp.array(dtype=wp.spatial_vectorf)) -> float:
    cmd = wp.length(wp.vec2f(command[world, 0], command[world, 1]))
    v = wp.spatial_top(root_com_vel_w[world])
    return float(cmd > 0.2 and wp.length(wp.vec2f(v[0], v[1])) < 0.1)


def _idle_torch(command, root_com_vel_w):
    return ((command[:, :2].norm(dim=1) > 0.2) & (root_com_vel_w[:, :2].norm(dim=1) < 0.1)).float()


idle_when_commanded = Term(torch=_idle_torch, warp=_idle)


@wp.func
def _gait_phase_contact(
    world: int, history: wp.array3d(dtype=wp.vec3f), episode_length: wp.array(dtype=wp.int32),
    left_sensor: wp.array(dtype=wp.int32), right_sensor: wp.array(dtype=wp.int32),
    command: wp.array2d(dtype=float), root_com_vel_w: wp.array(dtype=wp.spatial_vectorf),
    step_dt: float, stance_threshold: float,
) -> float:
    left = history[world, 0, left_sensor[0]][2] > 1.0
    right = history[world, 0, right_sensor[0]][2] > 1.0
    if not _gait_active(world, command, root_com_vel_w):
        return float(left) + float(right)
    steps = episode_length[world]
    return (float(left == (_leg_phase(steps, step_dt, 0) < stance_threshold))
            + float(right == (_leg_phase(steps, step_dt, 1) < stance_threshold)))


def _gait_phase_contact_torch(
    history, episode_length, left_sensor, right_sensor, command, root_com_vel_w, *, step_dt, stance_threshold,
):
    contact = history[:, 0, torch.cat((left_sensor, right_sensor)), 2] > 1.0
    moving = _gait_active_torch(command, root_com_vel_w)
    stance = (_leg_phase_torch(episode_length, step_dt) < stance_threshold) | ~moving[:, None]
    return (contact == stance).float().sum(-1)


gait_phase_contact = Term(torch=_gait_phase_contact_torch, warp=_gait_phase_contact)


@wp.func
def _ground_z(mesh: wp.uint64, pose: wp.transformf) -> float:
    origin = wp.transform_get_translation(pose) + wp.vec3f(0.0, 0.0, 20.0)
    hit = wp.mesh_query_ray(mesh, origin, wp.vec3f(0.0, 0.0, -1.0), 1.0e6)
    return wp.where(hit.result, origin[2] - hit.t, wp.inf)


@wp.kernel
def _swing_kernel(
    mesh: wp.uint64, history: wp.array3d(dtype=wp.vec3f), body_link_pose_w: wp.array2d(dtype=wp.transformf),
    body_ids: wp.array(dtype=wp.int32), aligned_sensor_ids: wp.array(dtype=float), target_height: float,
    out: wp.array(dtype=float),
):
    world = wp.tid()
    total = float(0.0)
    for i in range(2):
        if wp.length(history[world, 0, int(aligned_sensor_ids[i])]) <= 1.0:
            pose = body_link_pose_w[world, body_ids[i]]
            ground = _ground_z(mesh, pose)
            if wp.isfinite(ground):
                err = _foot_min_clearance_wp(pose) - ground - target_height
                total += err * err
    out[world] = total


def _feet_swing_height(history, body_link_pose_w, body_ids, aligned_sensor_ids, cache, out, *, target_height):
    inputs = [cache["mesh"].id, history, body_link_pose_w, body_ids, aligned_sensor_ids, target_height]
    wp.launch(_swing_kernel, dim=out.shape, inputs=inputs, outputs=[out], device=out.device)


@wp.kernel
def _ground_kernel(mesh: wp.uint64, poses: wp.array2d(dtype=wp.transformf), out: wp.array2d(dtype=float)):
    world, foot = wp.tid()
    out[world, foot] = _ground_z(mesh, poses[world, foot])


def _feet_swing_height_torch(history, body_link_pose_w, body_ids, aligned_sensor_ids, cache, *, target_height):
    airborne = history[:, 0, aligned_sensor_ids.long()].norm(dim=-1) <= 1.0
    poses = body_link_pose_w.index_select(1, body_ids.long())
    sole = _foot_min_clearance_torch(poses)
    ground = torch.empty_like(sole)
    stream = wp.stream_from_torch(poses.device) if poses.is_cuda else None
    wp.launch(_ground_kernel, dim=ground.shape, inputs=[cache["mesh"].id, wp.from_torch(poses, dtype=wp.transformf)],
              outputs=[wp.from_torch(ground)], device=cache["mesh"].device, stream=stream)
    return torch.where(airborne & ground.isfinite(), (sole - ground - target_height).square(), 0.0).sum(-1)


def _init_swing(ctx: TermContext, **params):
    _init_feet_clearance(ctx)
    _init_scan(ctx)


feet_swing_height = Term(
    torch=_feet_swing_height_torch, warp=_feet_swing_height, init=_init_swing,
    state={"aligned_sensor_ids": State(("body_ids",), initial=float("nan"), persistent=True)},
)
