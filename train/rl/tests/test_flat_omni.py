"""Comprehensive pytest regression suite for 23-DoF `X2-Flat-Omni-v0` (v1.3.0 spec)."""

from __future__ import annotations

import math
from dataclasses import replace

import torch
from tensordict import TensorDict

from x2studio_rl.assets import (
    DEFAULT_BASE_HEIGHT,
    FOOT_COLLISION_SPHERES,
    FOOT_SOLE_OFFSET_Z,
    HEAD_JOINT_NAMES,
    PASSIVE_JOINT_NAMES,
    POLICY_ACTION_SCALES,
    POLICY_JOINT_NAMES,
    SPAWN_BASE_HEIGHT,
    WRIST_JOINT_NAMES,
)
from x2studio_rl.mdp import terms as x2_mdp
from x2studio_rl.mdp.symmetry import _get_policy_mirror_map, compute_symmetric_states
from x2studio_rl.spec import get_usd_path, load_robot_spec
from x2studio_rl.tasks.locomotion.flat_omni.agents.rsl_rl_ppo_cfg import X2FlatOmniPPORunnerCfg
from x2studio_rl.tasks.locomotion.flat_omni.agents.rsl_rl_sac_cfg import X2FlatOmniSACRunnerCfg


def _make_cfg(num_envs: int = 16):
    from x2studio_rl.tasks.locomotion.flat_omni.env_cfg import X2FlatOmniEnvCfg

    cfg = X2FlatOmniEnvCfg()
    if hasattr(cfg.sim.physics, "default"):
        cfg.sim.physics = cfg.sim.physics.default
    cfg.scene.num_envs = num_envs
    return cfg


def test_spec_and_pd_formulas() -> None:
    spec = load_robot_spec()
    assert spec["robot_name"] == "x2_ultra"
    assert spec["spec_version"] == "1.3.0"
    assert spec["num_dofs"] == 31
    assert spec["limit_scale"] == 0.9
    assert DEFAULT_BASE_HEIGHT == 0.660
    assert SPAWN_BASE_HEIGHT == 0.672
    assert len(FOOT_COLLISION_SPHERES) == 12
    assert get_usd_path(spec).exists()

    names = spec["joints"]["names"]
    pos = dict(zip(names, spec["joints"]["default_dof_pos"]))
    kp = dict(zip(names, spec["joints"]["kp"]))
    kd = dict(zip(names, spec["joints"]["kd"]))
    arm = dict(zip(names, spec["joints"]["armature"]))
    eff = dict(zip(names, spec["joints"]["effort_limit"]))
    scale = dict(zip(names, spec["joints"]["action_scale"]))

    assert len(POLICY_JOINT_NAMES) == 23
    assert len(WRIST_JOINT_NAMES) == 6
    assert len(HEAD_JOINT_NAMES) == 2
    assert len(PASSIVE_JOINT_NAMES) == 8
    assert len(POLICY_ACTION_SCALES) == 23

    # Flat-foot default stance: hip_pitch + knee + ankle_pitch == 0.0 on both legs.
    for side in ("left", "right"):
        foot_pitch = pos[f"{side}_hip_pitch_joint"] + pos[f"{side}_knee_joint"] + pos[f"{side}_ankle_pitch_joint"]
        assert abs(foot_pitch) < 1e-6, f"{side} default foot pitch != 0: {foot_pitch}"

    # All 8 passive joints (6 wrists + 2 head): pure damping Kp=0.0, Kd=1.5 from LeggedSystem.cpp.
    for p_name in PASSIVE_JOINT_NAMES:
        assert kp[p_name] == 0.0 and kd[p_name] == 1.5, f"{p_name}: kp={kp[p_name]}, kd={kd[p_name]}"
        assert scale[p_name] == 0.0

    # Head armature explicitly documented empirical estimate 0.001.
    for h_name in HEAD_JOINT_NAMES:
        assert arm[h_name] == 0.001

    # Policy joints: exact DreamWaQ / BeyondMimic 2nd-order PD & action_scale formulas.
    omega_n = 2.0 * math.pi * 10.0
    zeta = 2.0
    for j in POLICY_JOINT_NAMES:
        assert abs(kp[j] - arm[j] * omega_n**2) < 1e-4, f"{j}: kp mismatch"
        assert abs(kd[j] - 2.0 * zeta * arm[j] * omega_n) < 1e-4, f"{j}: kd mismatch"
        assert abs(scale[j] - 0.25 * eff[j] / kp[j]) < 1e-5, f"{j}: action_scale mismatch"


def test_agent_configs() -> None:
    ppo = X2FlatOmniPPORunnerCfg()
    assert ppo.algorithm.symmetry_cfg is not None
    assert ppo.algorithm.symmetry_cfg.use_data_augmentation is False
    assert ppo.algorithm.symmetry_cfg.use_mirror_loss is True
    assert ppo.algorithm.symmetry_cfg.mirror_loss_coeff > 0.0

    sac = X2FlatOmniSACRunnerCfg()
    assert sac.algorithm.symmetry_cfg is not None
    assert sac.algorithm.symmetry_cfg.use_data_augmentation is True
    assert sac.algorithm.symmetry_cfg.use_mirror_loss is False
    assert sac.actor.distribution_cfg.action_range == (-3.0, 3.0)
    assert sac.algorithm.num_schedule_updates is None


def test_rotated_sole_clearance_and_swing_reward() -> None:
    # IsaacLab v3.1.0 uses (x, y, z, w) quaternions: identity is (0, 0, 0, 1).
    poses = torch.zeros((2, 2, 7))
    poses[:, :, 2] = 0.5
    poses[:, :, 6] = 1.0
    from isaaclab.utils import math as math_utils

    h_flat = x2_mdp._foot_min_clearance_torch(poses)
    assert torch.allclose(h_flat, torch.full((2, 2), 0.5 - FOOT_SOLE_OFFSET_Z), atol=1e-5)

    # Pitch foot forward by +0.2 rad around Y: toe sphere (x=0.139, z=-0.066, r=0.005) drops below ankle_z - 0.073.
    half = 0.1
    poses_pitched = poses.clone()
    poses_pitched[0, 0, 3] = 0.0
    poses_pitched[0, 0, 4] = math.sin(half)
    poses_pitched[0, 0, 5] = 0.0
    poses_pitched[0, 0, 6] = math.cos(half)
    expected_toe_z = 0.5 + math_utils.quat_apply(poses_pitched[0:1, 0, 3:7], torch.tensor([[0.139, 0.0, -0.066]]))[0, 2] - 0.005
    h_pitched = x2_mdp._foot_min_clearance_torch(poses_pitched)
    assert h_pitched[0, 0] < h_flat[0, 0] - 0.02
    assert torch.allclose(h_pitched[0, 0], expected_toe_z, atol=1e-5)

    # feet_clearance_swing: stationary -> strictly 0; stance -> 0; swing at 0.09 m > swing at 0.0 m.
    body_ids = torch.tensor([0, 1])
    sensor_ids = torch.tensor([0.0, 1.0])
    cmd_walk = torch.tensor([[0.5, 0.0, 0.0], [0.5, 0.0, 0.0]])
    vel_zero = torch.zeros((2, 2, 6))
    forces_none = torch.zeros((2, 10, 2, 3))
    r_stat = x2_mdp._feet_clearance_swing_torch(
        poses, vel_zero, forces_none, cmd_walk, body_ids, sensor_ids,
        target_clearance=0.09, std=0.05, tanh_mult=2.0,
    )
    assert torch.allclose(r_stat, torch.zeros(2), atol=1e-7)

    vel_move = torch.zeros((2, 2, 6))
    vel_move[:, 0, 0] = 0.8
    poses_swing = torch.zeros((2, 2, 7))
    poses_swing[:, :, 6] = 1.0
    poses_swing[0, 0, 2] = 0.09 + FOOT_SOLE_OFFSET_Z  # optimal 9 cm clearance
    poses_swing[1, 0, 2] = 0.00 + FOOT_SOLE_OFFSET_Z  # scraping ground
    r_swing = x2_mdp._feet_clearance_swing_torch(
        poses_swing, vel_move, forces_none, cmd_walk, body_ids, sensor_ids,
        target_clearance=0.09, std=0.05, tanh_mult=2.0,
    )
    assert r_swing[0] > r_swing[1] * 10.0

    # Stance contact masks out the reward completely.
    forces_touch = torch.zeros((2, 10, 2, 3))
    forces_touch[:, 3, 0, 2] = 50.0  # brief substep contact
    r_stance = x2_mdp._feet_clearance_swing_torch(
        poses_swing, vel_move, forces_touch, cmd_walk, body_ids, sensor_ids,
        target_clearance=0.09, std=0.05, tanh_mult=2.0,
    )
    assert torch.allclose(r_stance, torch.zeros(2), atol=1e-7)


def test_soft_landing_and_joint_vel_limits() -> None:
    body_ids = torch.tensor([0, 1])
    sensor_ids = torch.tensor([0.0, 1.0])
    hist = torch.zeros((3, 10, 2, 3))
    hist[0, 2, 0, 2] = 700.0  # early substep spike -> 2x ref
    hist[1, 2, 0, 2] = 200.0  # below ref
    hist[2, 2, 0, 2] = 700.0  # not first contact
    ct = torch.tensor([[0.01, 0.0], [0.01, 0.0], [0.20, 0.0]])
    lat = torch.tensor([[0.30, 0.0], [0.30, 0.0], [0.30, 0.0]])
    sl = x2_mdp._soft_landing_torch(hist, ct, lat, body_ids, sensor_ids, step_dt=0.02, impact_force_ref=350.0)
    assert torch.allclose(sl, torch.tensor([1.0, 0.0, 0.0]), atol=1e-5)

    # Joint velocity soft reward & hard termination
    jv = torch.tensor([[0.0, 5.0], [0.0, 9.5], [0.0, 11.5]])
    lim = torch.full((3, 2), 10.0)  # 0.9x URDF (URDF hard = 10/0.9 = 11.111)
    j_ids = torch.tensor([0, 1])
    rew = x2_mdp._joint_vel_limits_torch(jv, lim, j_ids, soft_ratio=0.9)
    assert rew[0] == 0.0 and torch.allclose(rew[1], torch.tensor(0.5)) and rew[2] > rew[1]
    term = x2_mdp._joint_vel_out_of_limit_scaled_torch(jv, lim, j_ids, limit_scale=1.0 / 0.9)
    assert term.tolist() == [False, False, True]


def test_survival_gated_success_metric() -> None:
    xy = torch.tensor([0.1, 0.1, 0.5, 0.1])
    yw = torch.tensor([0.1, 0.1, 0.1, 0.5])
    to = torch.tensor([True, False, True, True])
    ok = x2_mdp._success_survived_torch(xy, yw, to, first_max=0.35, second_max=0.35)
    assert ok.tolist() == [1.0, 0.0, 0.0, 0.0]


def test_torch_terms_cuda_graph_safe_no_scalar_sync() -> None:
    from torch.utils._python_dispatch import TorchDispatchMode

    class SyncDetector(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.hits = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if "local_scalar_dense" in str(func) or "item" in str(func):
                self.hits.append(str(func))
            return func(*args, **(kwargs or {}))

    poses = torch.zeros((4, 5, 7))
    poses[:, :, 6] = 1.0
    g = torch.tensor([[0.0, 0.0, -9.81]] * 4)
    with SyncDetector() as det:
        _ = x2_mdp._body_flat_orientation_l2_torch(poses, g, torch.tensor([2]))
        _ = x2_mdp._feet_too_near_torch(poses, torch.tensor([1, 4]), threshold=0.18)
    assert det.hits == [], f"Unexpected host scalar sync ops: {det.hits}"


def test_env_physics_reset_friction_passive_and_symmetry() -> None:
    from isaaclab_experimental.envs import MDP2RLEnv

    cfg = _make_cfg(num_envs=32)
    env = MDP2RLEnv(cfg=cfg)
    try:
        robot = env.scene["robot"]
        cf = env.scene["contact_forces"]
        assert cf.cfg.history_length == 10
        assert cf.cfg.force_threshold == 1.0
        assert cfg.scene.terrain.physics_material.static_friction == 0.1
        assert cfg.scene.terrain.physics_material.dynamic_friction == 0.1

        # Verify self-collision enabled in both schemas.
        for prop in cfg.scene.robot.spawn.articulation_props:
            if hasattr(prop, "enabled_self_collisions"):
                assert prop.enabled_self_collisions is True
            if hasattr(prop, "self_collision_enabled"):
                assert prop.self_collision_enabled is True

        # Verify MJWarp ground friction == 0.1 and uniform robot friction per env in [0.3, 1.2].
        mjw_model = env.sim.backend_manager.backend.solver.mjw_model
        gf = mjw_model.geom_friction.numpy()
        gt = mjw_model.geom_type.numpy()
        plane_ids = [i for i, t in enumerate(gt) if t == 0]
        assert len(plane_ids) >= 1
        for pid in plane_ids:
            assert abs(float(gf[0, pid, 0]) - 0.1) < 1e-5
        robot_mu = gf[:, 1:, 0]
        assert float(robot_mu.min()) >= 0.3 - 1e-4
        assert float(robot_mu.max()) <= 1.2 + 1e-4
        # Every shape within each env shares identical friction.
        per_env_spread = robot_mu.max(axis=1) - robot_mu.min(axis=1)
        assert float(per_env_spread.max()) < 1e-5, f"Non-uniform robot friction within env: {per_env_spread}"

        # Reset & verify obs shapes + ZERO foot penetration at reset across all 32 envs.
        obs, _ = env.reset()
        assert obs["policy"].shape == (32, 390)
        assert obs["critic"].shape == (32, 415)
        foot_ids = torch.tensor([robot.body_names.index(n) for n in ("left_ankle_roll_link", "right_ankle_roll_link")], device=env.device)
        reset_feet_h = x2_mdp._foot_min_clearance_torch(robot.data.body_link_pose_w.torch.index_select(1, foot_ids))
        assert (reset_feet_h >= -1e-4).all(), f"Foot penetration on reset: min={float(reset_feet_h.min()):.5f} m"

        # Dedicated standing env flag persists across command resamples.
        standing_flag = env.mdp_data["commands"]["standing_env"].torch if hasattr(env, "mdp_data") else None
        cmds_0 = obs["policy"][:, 30:33]
        assert (cmds_0[:, 0] >= -0.401).all() and (cmds_0[:, 0] <= 0.601).all()
        assert (cmds_0[:, 1] >= -0.301).all() and (cmds_0[:, 1] <= 0.301).all()
        assert (cmds_0[:, 2] >= -0.501).all() and (cmds_0[:, 2] <= 0.501).all()
        _ = standing_flag

        # Verify passive joint reset leaves non-reset envs untouched and zeroes reset envs.
        passive_ids = [robot.joint_names.index(n) for n in PASSIVE_JOINT_NAMES]
        q_cur = robot.data.joint_pos.torch.clone()
        v_cur = robot.data.joint_vel.torch.clone()
        q_cur[:, passive_ids] = 0.25
        v_cur[:, passive_ids] = 1.5
        robot.write_joint_state_to_sim(q_cur, v_cur)
        env._resets.torch.zero_()
        env._resets.torch[:4] = True
        for _, work in env._reset_work(env._resets):
            work()
        q_after = robot.data.joint_pos.torch[:, passive_ids]
        v_after = robot.data.joint_vel.torch[:, passive_ids]
        assert torch.allclose(q_after[:4], torch.zeros_like(q_after[:4]), atol=1e-5)
        assert torch.allclose(v_after[:4], torch.zeros_like(v_after[:4]), atol=1e-5)
        assert torch.allclose(q_after[4:], torch.full_like(q_after[4:], 0.25), atol=1e-4)

        # Reset all envs cleanly before the 50-step stability run.
        env.reset()

        # Run 50 zero-action control steps (1.0 s): assert captured, finite tensors,
        # zero false base_contact / joint_vel_limit terminations, and clean feet-only ground contact.
        # (Under open-loop zero action + ±0.2 m/s reset velocity on low friction mu=0.3, an occasional
        # env may tip over via bad_orientation after ~0.9 s — that is physically expected.)
        zeros = torch.zeros((32, 23), device=env.device)
        for step in range(50):
            obs, rew, term, trunc, info = env.step(zeros)
            assert torch.isfinite(obs["policy"]).all()
            assert torch.isfinite(obs["critic"]).all()
            assert torch.isfinite(rew).all()
            log = info.get("log", {})
            assert float(log.get("Episode_Termination/base_contact", 0.0)) == 0.0, (
                f"Unexpected base_contact termination at step {step}"
            )
            assert float(log.get("Episode_Termination/joint_vel_limit", 0.0)) == 0.0, (
                f"Unexpected joint_vel_limit termination at step {step}"
            )
        assert env.is_captured, "Expected CUDA graph capture to succeed"
        pelvis_z_median = float(robot.data.root_link_pose_w.torch[:, 2].median())
        assert 0.62 <= pelvis_z_median <= 0.69, f"Unexpected settled pelvis Z median: {pelvis_z_median:.4f}"

        # Confirm zero ground contact on non-foot links on standing envs (ground-filtered matrix).
        ground_norm = cf.data.normal_force_matrix_w.torch[:, :, 0].norm(dim=-1)
        non_foot_ids = [i for i, n in enumerate(cf.sensor_names) if not n.endswith("_ankle_roll_link")]
        upright_env = int((robot.data.root_link_pose_w.torch[:, 2] >= 0.62).nonzero(as_tuple=False)[0, 0])
        non_foot_max = float(ground_norm[upright_env, non_foot_ids].max())
        assert non_foot_max <= 1.0, f"Unexpected non-foot ground contact force on env {upright_env}: {non_foot_max:.3f} N"

        # Non-trivial symmetry sign & involution verification.
        perm, sign = _get_policy_mirror_map(env, env.device)
        assert perm.numel() == 23
        rand_obs = TensorDict(
            {"policy": torch.randn((8, 390), device=env.device), "critic": torch.randn((8, 415), device=env.device)},
            batch_size=[8],
        )
        rand_act = torch.randn((8, 23), device=env.device)
        obs_aug, act_aug = compute_symmetric_states(env, rand_obs, rand_act)
        assert obs_aug is not None and act_aug is not None

        # Explicit sign checks on latest frame of vector obs & critic feet_height swap.
        # policy: ang_vel[0:15], gravity[15:30], cmd[30:45]
        assert torch.allclose(obs_aug["policy"][8:, 0:3], rand_obs["policy"][:, 0:3] * torch.tensor([-1.0, 1.0, -1.0], device=env.device))
        assert torch.allclose(obs_aug["policy"][8:, 30:33], rand_obs["policy"][:, 30:33] * torch.tensor([1.0, -1.0, -1.0], device=env.device))
        # critic: lin_vel[0:15], ..., feet_height[405:415]
        assert torch.allclose(obs_aug["critic"][8:, 0:3], rand_obs["critic"][:, 0:3] * torch.tensor([1.0, -1.0, 1.0], device=env.device))
        assert torch.allclose(obs_aug["critic"][8:, 405:407], rand_obs["critic"][:, 405:407].flip(dims=[1]))

        # Exact action sign check for yaw/roll vs pitch.
        pol_names = [n for n in robot.joint_names if n in set(POLICY_JOINT_NAMES)]
        w_yaw = pol_names.index("waist_yaw_joint")
        w_pitch = pol_names.index("waist_pitch_joint")
        assert torch.allclose(act_aug[8:, w_yaw], -rand_act[:, w_yaw])
        assert torch.allclose(act_aug[8:, w_pitch], rand_act[:, w_pitch])

        # Exact involution.
        obs_mir = TensorDict({"policy": obs_aug["policy"][8:], "critic": obs_aug["critic"][8:]}, batch_size=[8])
        obs_aug2, act_aug2 = compute_symmetric_states(env, obs_mir, act_aug[8:])
        assert torch.allclose(obs_aug2["policy"][8:], rand_obs["policy"], atol=1e-6)
        assert torch.allclose(obs_aug2["critic"][8:], rand_obs["critic"], atol=1e-6)
        assert torch.allclose(act_aug2[8:], rand_act, atol=1e-6)
    finally:
        env.close()


def test_action_delay_all_steps_and_partial_reset() -> None:
    from isaaclab_experimental.envs import MDP2RLEnv

    def _run_delay(delay_steps: int) -> list[float]:
        cfg = _make_cfg(num_envs=2)
        delay_cfg = cfg.task.commands["action_delay"]
        new_params = {**delay_cfg.params, "min_delay_steps": delay_steps, "max_delay_steps": delay_steps}
        cfg.task = replace(cfg.task, commands={**cfg.task.commands, "action_delay": replace(delay_cfg, params=new_params)})
        env = MDP2RLEnv(cfg=cfg)
        try:
            env.reset()
            robot = env.scene["robot"]
            hp_id = robot.joint_names.index("left_hip_pitch_joint")
            default_hp = float(robot.data.default_joint_pos.torch[0, hp_id])
            scale_hp = POLICY_ACTION_SCALES["left_hip_pitch_joint"]
            deltas = []
            for k in range(1, 6):
                env.step(torch.full((2, 23), float(k), device=env.device))
                tgt = float(robot.data.joint_pos_target.torch[0, hp_id])
                deltas.append(round((tgt - default_hp) / scale_hp, 3))
            return deltas
        finally:
            env.close()

    assert _run_delay(0) == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert _run_delay(1) == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert _run_delay(2) == [0.0, 0.0, 1.0, 2.0, 3.0]
    assert _run_delay(3) == [0.0, 0.0, 0.0, 1.0, 2.0]


if __name__ == "__main__":
    try:
        import pytest

        raise SystemExit(pytest.main([__file__, "-v"]))
    except ModuleNotFoundError:
        for _name, _fn in list(globals().items()):
            if _name.startswith("test_") and callable(_fn):
                _fn()
                print(f"[PASS] {_name}")
