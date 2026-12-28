"""Sagittal reflection of X2-Duet term-major observations and lower-body residuals."""

from __future__ import annotations

from typing import Any

import torch
from tensordict import TensorDict

from x2studio_rl.assets import (
    DUET_OBS_JOINT_NAMES,
    DUET_RL_JOINT_NAMES,
    DUET_UPPER_JOINT_NAMES,
)

from .symmetry import _counterpart, _sign_from_name

# Each output column reads (source column, multiplier) within its own term.
_Rule = tuple[tuple[int, float], ...]
_POLAR = ((0, 1.0), (1, -1.0), (2, 1.0))
_AXIAL = ((0, -1.0), (1, 1.0), (2, -1.0))
_COMMAND = ((0, 1.0), (1, -1.0), (2, -1.0))
_HEIGHT = ((0, 1.0),)
_PHASE = ((0, -1.0), (1, -1.0))  # Advance sin and cos by half a gait period.
_FEET = ((1, 1.0), (0, 1.0))
_FORCES = ((3, 1.0), (4, -1.0), (5, 1.0), *_POLAR)


def _joint_rule(entity_names: list[str], subset: tuple[str, ...]) -> _Rule:
    names = [name for name in entity_names if name in subset]
    if len(names) != len(subset) or set(names) != set(subset):
        raise ValueError(f"Duet joint mismatch, expected {subset}, resolved {names}")
    return tuple((names.index(_counterpart(name)), _sign_from_name(name)) for name in names)


def _history(*terms: _Rule) -> _Rule:
    columns = []
    for term in terms:
        for _ in range(5):
            offset = len(columns)
            columns.extend((offset + index, sign) for index, sign in term)
    return tuple(columns)


def _build_maps(env: Any, device: torch.device) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    names = env.scene["robot"].joint_names
    joints = _joint_rule(names, DUET_OBS_JOINT_NAMES)
    action = _joint_rule(names, DUET_RL_JOINT_NAMES)
    upper = _joint_rule(names, DUET_UPPER_JOINT_NAMES)
    policy = (_AXIAL, _POLAR, _COMMAND, _HEIGHT, _PHASE, joints, joints, action)
    rules = {
        "policy": _history(*policy),
        "critic": _history(_POLAR, *policy, _FEET, _FEET, _FEET, _FORCES, upper),
        "actions": action,
    }
    maps = {}
    for group, rule in rules.items():
        if any(rule[source] != (i, sign) for i, (source, sign) in enumerate(rule)):
            raise ValueError(f"Duet {group} mirror is not an involution")
        indices, signs = zip(*rule)
        maps[group] = torch.tensor(indices, device=device), torch.tensor(signs, device=device)
    return maps


@torch.no_grad()
def compute_symmetric_states(
    env: Any, obs: TensorDict | None = None, actions: torch.Tensor | None = None
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """Return original and mirrored batches concatenated in RSL-RL order."""
    if obs is None and actions is None:
        return None, None
    env = getattr(env, "unwrapped", env)
    device = actions.device if actions is not None else obs[next(iter(obs.keys()))].device
    maps = getattr(env, "_duet_mirror_maps", None)
    if maps is None or maps["actions"][0].device != device:
        with torch.inference_mode(False):
            maps = env._duet_mirror_maps = _build_maps(env, device)

    def append_mirror(group: str, values: torch.Tensor) -> torch.Tensor:
        indices, signs = maps[group]
        if values.ndim != 2 or values.shape[1] != indices.numel():
            raise ValueError(f"Expected [batch, {indices.numel()}] for {group}, got {values.shape}")
        mirrored = values.index_select(1, indices) * signs.to(values.dtype)
        return torch.cat((values, mirrored), dim=0)

    obs_aug = None
    if obs is not None:
        obs_aug = TensorDict({k: append_mirror(k, v) for k, v in obs.items()}, batch_size=[2 * obs.batch_size[0]])
    actions_aug = append_mirror("actions", actions) if actions is not None else None
    return obs_aug, actions_aug


def check_symmetry(env: Any, obs: TensorDict, actions: torch.Tensor) -> dict[str, float]:
    """Measure the maximum round-trip error per group on a rollout batch."""
    n = obs.batch_size[0]
    mirrored_obs, mirrored_actions = compute_symmetric_states(env, obs, actions)
    restored_obs, restored_actions = compute_symmetric_states(env, mirrored_obs[n:], mirrored_actions[n:])
    errors = {k: (restored_obs[k][n:] - obs[k]).abs().max().item() for k, _ in obs.items()}
    errors["actions"] = (restored_actions[n:] - actions).abs().max().item()
    return errors
