"""Sagittal left-right symmetry augmentation for X2 Ultra 23-DoF `X2-Flat-Omni-v0` (MDP2).

Compatible with Isaac Lab v3.1.0 `RslRlSymmetryCfg` for both PPO and native FlashSAC.
Note: `mdp2.Entity.joints(*patterns)` always selects joints in *entity order*
(`env.scene["robot"].joint_names`), so the mirror permutation is built dynamically
from the robot's actual entity order (never assumed to match MuJoCo order).
"""

from __future__ import annotations

from typing import Any

import torch
from tensordict import TensorDict

from x2studio_rl.assets import POLICY_JOINT_NAMES

# Term-stacked observation layouts (history_length = 5, oldest-first within each term).
# policy (78 * 5 = 390):
#   base_ang_vel(3x5), projected_gravity(3x5), velocity_commands(3x5),
#   joint_pos_rel(23x5), joint_vel_rel(23x5), last_action(23x5)
# critic (83 * 5 = 415):
#   base_lin_vel(3x5), <policy layout (78x5)>, feet_height(2x5)
_HISTORY_LEN = 5
_VECTOR_MIRRORS: dict[str, tuple[float, float, float]] = {
    "base_lin_vel": (1.0, -1.0, 1.0),
    "base_ang_vel": (-1.0, 1.0, -1.0),
    "projected_gravity": (1.0, -1.0, 1.0),
    "velocity_commands": (1.0, -1.0, -1.0),
}
_POLICY_LAYOUT: tuple[tuple[str, int], ...] = (
    ("base_ang_vel", 3),
    ("projected_gravity", 3),
    ("velocity_commands", 3),
    ("joint_pos_rel", 23),
    ("joint_vel_rel", 23),
    ("last_action", 23),
)
_CRITIC_LAYOUT: tuple[tuple[str, int], ...] = (("base_lin_vel", 3),) + _POLICY_LAYOUT + (("feet_height", 2),)
_GROUP_LAYOUTS: dict[str, tuple[tuple[str, int], ...]] = {
    "policy": _POLICY_LAYOUT,
    "critic": _CRITIC_LAYOUT,
}

# Pitch/knee/elbow joints keep sign across sagittal reflection; roll/yaw joints flip sign.
_PITCH_TOKENS = ("_pitch_", "knee", "elbow")
_FLIP_TOKENS = ("_roll_", "_yaw_")
_EXPLICIT_SIGNS: dict[str, float] = {
    "waist_yaw_joint": -1.0,
    "waist_pitch_joint": 1.0,
    "waist_roll_joint": -1.0,
}

_FACTOR_CACHE: dict[tuple[str, torch.device, int], torch.Tensor] = {}


def _counterpart(name: str) -> str:
    if name.startswith("left_"):
        return "right_" + name[len("left_") :]
    if name.startswith("right_"):
        return "left_" + name[len("right_") :]
    return name


def _sign_from_name(name: str) -> float:
    if name in _EXPLICIT_SIGNS:
        return _EXPLICIT_SIGNS[name]
    if any(tok in name for tok in _PITCH_TOKENS):
        return 1.0
    if any(tok in name for tok in _FLIP_TOKENS):
        return -1.0
    raise ValueError(f"Cannot infer sagittal mirror sign for joint {name!r}")


def _get_policy_mirror_map(env: Any, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(perm, sign)` tensors in exact MDP2 entity-order 23-DoF policy joint layout."""
    cache = getattr(env, "_x2_flat_omni_23dof_mirror_map", None)
    if cache is not None and cache[0].device == device:
        return cache

    robot = env.scene["robot"]
    env_names = list(robot.joint_names)
    policy_set = set(POLICY_JOINT_NAMES)
    # Match SubsetSelector ordering: matching elements in entity order.
    selected_ids = [i for i, n in enumerate(env_names) if n in policy_set]
    selected_names = [env_names[i] for i in selected_ids]
    if len(selected_names) != len(POLICY_JOINT_NAMES):
        missing = sorted(policy_set - set(selected_names))
        raise ValueError(f"Robot is missing expected policy joints: {missing}")

    perm_list = [selected_names.index(_counterpart(n)) for n in selected_names]
    sign_list = [_sign_from_name(n) for n in selected_names]
    perm = torch.tensor(perm_list, dtype=torch.long, device=device)
    sign = torch.tensor(sign_list, dtype=torch.float32, device=device)

    if not torch.equal(perm[perm], torch.arange(len(selected_names), device=device)):
        raise RuntimeError("Policy joint mirror permutation is not an involution")

    # Verify default pose is mirror-symmetric across all 23 policy joints.
    default = robot.data.default_joint_pos
    default_t = (default.torch if hasattr(default, "torch") else default)[0]
    default_pol = default_t[selected_ids].to(device=device, dtype=torch.float32)
    mirrored_default = default_pol[perm] * sign
    if not torch.allclose(mirrored_default, default_pol, atol=1e-5):
        worst = int((mirrored_default - default_pol).abs().argmax())
        raise RuntimeError(
            f"Sagittal mirror changes default pose of {selected_names[worst]}: "
            f"{float(default_pol[worst]):+.4f} -> {float(mirrored_default[worst]):+.4f}"
        )

    # Validate feet body pair for Critic feet_height swap.
    foot_names = [n for n in robot.body_names if n.endswith("_ankle_roll_link")]
    if len(foot_names) != 2 or _counterpart(foot_names[0]) != foot_names[1]:
        raise RuntimeError(f"Expected mirror left/right ankle_roll_link pair, got {foot_names}")

    env._x2_flat_omni_23dof_mirror_map = (perm, sign)
    return perm, sign


def _mirror_joint_history(block: torch.Tensor, perm: torch.Tensor, sign: torch.Tensor) -> torch.Tensor:
    """Mirror a term-stacked joint history block shaped `(B, H * D)` -> `(B, H * D)`."""
    n_joints = perm.numel()
    frames = block.shape[1] // n_joints
    reshaped = block.reshape(block.shape[0] * frames, n_joints)
    return (reshaped[:, perm] * sign).reshape(block.shape)


def _mirror_feet_pair_history(block: torch.Tensor) -> torch.Tensor:
    """Swap left/right foot scalars across a term-stacked history block shaped `(B, H * 2)`."""
    reshaped = block.reshape(block.shape[0] * _HISTORY_LEN, 2)
    return reshaped.flip(dims=[1]).reshape(block.shape)


def _mirror_group(
    group: str,
    obs: torch.Tensor,
    perm: torch.Tensor,
    sign: torch.Tensor,
) -> torch.Tensor:
    if group not in _GROUP_LAYOUTS:
        raise ValueError(f"Unsupported observation group {group!r} for X2-Flat-Omni symmetry")

    layout = _GROUP_LAYOUTS[group]
    expected_dim = sum(dim for _, dim in layout) * _HISTORY_LEN
    if obs.shape[1] != expected_dim:
        raise ValueError(
            f"{group}: expected {expected_dim} features ({_HISTORY_LEN} frames), got {obs.shape[1]}"
        )

    out = obs.clone()
    offset = 0
    for name, dim in layout:
        size = dim * _HISTORY_LEN
        block = obs[:, offset : offset + size]
        if name in _VECTOR_MIRRORS:
            key = (name, obs.device, size)
            if key not in _FACTOR_CACHE:
                _FACTOR_CACHE[key] = torch.tensor(
                    _VECTOR_MIRRORS[name], dtype=obs.dtype, device=obs.device
                ).repeat(_HISTORY_LEN)
            out[:, offset : offset + size] = block * _FACTOR_CACHE[key]
        elif name == "feet_height":
            out[:, offset : offset + size] = _mirror_feet_pair_history(block)
        else:
            out[:, offset : offset + size] = _mirror_joint_history(block, perm, sign.to(obs.dtype))
        offset += size
    return out


@torch.no_grad()
def compute_symmetric_states(
    env: Any,
    obs: TensorDict | None = None,
    actions: torch.Tensor | None = None,
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """Append sagittally reflected samples to an observation and/or action batch."""
    unwrapped = env.unwrapped if hasattr(env, "unwrapped") else env

    device: torch.device | None = None
    if obs is not None:
        first_key = next(iter(obs.keys()))
        device = obs[first_key].device
    elif actions is not None:
        device = actions.device
    else:
        return None, None

    perm, sign = _get_policy_mirror_map(unwrapped, device)

    if obs is not None:
        batch = obs.batch_size[0]
        obs_aug = obs.repeat(2)
        for group in obs.keys():
            obs_aug[group][:batch] = obs[group]
            obs_aug[group][batch:] = _mirror_group(group, obs[group], perm, sign)
    else:
        obs_aug = None

    if actions is not None:
        mirrored = actions[:, perm] * sign.to(actions.dtype)
        actions_aug = torch.cat([actions, mirrored], dim=0)
    else:
        actions_aug = None

    return obs_aug, actions_aug
