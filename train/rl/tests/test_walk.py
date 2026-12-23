"""Comprehensive verification suite for AgiBot X2 Ultra `X2-Walk-v0` (MDP2 + MultiTaskAuxPPO)."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import torch
import warp as wp
from tensordict import TensorDict

from isaaclab.utils import math as math_utils
from isaaclab.utils.warp import ProxyArray
from isaaclab_experimental import mdp2
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.models import MLPModel
from rsl_rl.runners import OnPolicyRunner
from rsl_rl.storage import RolloutStorage

import x2studio_rl.tasks  # noqa: F401
from x2studio_rl.algo import AuxVelActorModel, DualTaskCriticModel, MultiTaskAuxPPO
from x2studio_rl.assets import (
    DEFAULT_BASE_HEIGHT,
    FOOT_COLLISION_SPHERES,
    HEAD_JOINT_NAMES,
    PASSIVE_JOINT_NAMES,
    POLICY_ACTION_SCALES,
    POLICY_JOINT_NAMES,
    SPAWN_BASE_HEIGHT,
    WRIST_JOINT_NAMES,
)
from x2studio_rl.mdp import hand_guide as hg_mdp
from x2studio_rl.mdp.symmetry import compute_symmetric_states
from x2studio_rl.spec import get_usd_path, load_robot_spec
from x2studio_rl.tasks.locomotion.walk.agents.rsl_rl_ppo_cfg import X2WalkPPORunnerCfg
from x2studio_rl.tasks.locomotion.walk.env_cfg import X2WalkEnvCfg


def _make_cfg(num_envs: int = 32) -> X2WalkEnvCfg:
    cfg = X2WalkEnvCfg()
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

    # All 8 passive joints (6 wrists + 2 head): pure damping Kp=0.0, Kd=1.5.
    for p_name in PASSIVE_JOINT_NAMES:
        assert kp[p_name] == 0.0 and kd[p_name] == 1.5
        assert scale[p_name] == 0.0

    # Policy joints: exact 2nd-order armature PD & action_scale formulas.
    omega_n = 2.0 * math.pi * 10.0
    zeta = 2.0
    for j in POLICY_JOINT_NAMES:
        assert abs(kp[j] - arm[j] * omega_n**2) < 1e-4
        assert abs(kd[j] - 2.0 * zeta * arm[j] * omega_n) < 1e-4
        assert abs(scale[j] - 0.25 * eff[j] / kp[j]) < 1e-5


def test_admittance_physics_and_symmetry() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    yaws = torch.tensor([0.0, 0.7, -1.2, 2.3, -0.4], device=device)
    zeros = torch.zeros_like(yaws)
    q_yaw = math_utils.quat_from_euler_xyz(zeros, zeros, yaws)
    root_pos = torch.tensor(
        [[0.0, 0.0, 0.66], [1.0, -2.0, 0.66], [-1.5, 0.5, 0.66], [0.2, 0.3, 0.66], [0.0, 0.0, 0.66]],
        device=device,
    )
    root_pose = torch.cat((root_pos, q_yaw), dim=-1)

    r_l_yaw = torch.tensor([[0.25, 0.25, 0.15]] * 5, device=device)
    r_r_yaw = torch.tensor([[0.25, -0.25, 0.15]] * 5, device=device)
    left_pos_w = root_pos + math_utils.quat_apply(q_yaw, r_l_yaw)
    right_pos_w = root_pos + math_utils.quat_apply(q_yaw, r_r_yaw)

    cur_force = torch.tensor(
        [
            [5.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [20.0, 0.0, 2.0, 0.0, 0.0, 0.0],
            [0.0, 20.0, 0.0, 0.0, 0.0, 0.0],
            [-10.0, 0.0, 0.0, 10.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        device=device,
    )
    hand_mask = torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]], device=device)
    v_eff = hg_mdp.compute_hand_admittance_torch(cur_force, hand_mask, root_pose, left_pos_w, right_pos_w)

    torch.testing.assert_close(v_eff[0], torch.zeros(3, device=device), atol=1e-6, rtol=0.0)
    torch.testing.assert_close(v_eff[1], torch.tensor([0.448, 0.0, 0.0], device=device), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(v_eff[2], torch.tensor([0.0, 0.4, 0.456], device=device), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(v_eff[3], torch.tensor([0.0, 0.0, 0.456], device=device), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(v_eff[4], torch.zeros(3, device=device), atol=1e-6, rtol=0.0)

    # Exact sagittal mirror check: swap L<->R, negate y -> [vx, -vy, -wz]
    mirrored_force = torch.stack(
        (cur_force[:, 3], -cur_force[:, 4], cur_force[:, 5], cur_force[:, 0], -cur_force[:, 1], cur_force[:, 2]),
        dim=-1,
    )
    mirrored_mask = hand_mask.flip(dims=[1])
    mirrored_r_l = torch.stack((r_r_yaw[:, 0], -r_r_yaw[:, 1], r_r_yaw[:, 2]), dim=-1)
    mirrored_r_r = torch.stack((r_l_yaw[:, 0], -r_l_yaw[:, 1], r_l_yaw[:, 2]), dim=-1)
    v_eff_mir = hg_mdp.compute_hand_admittance_torch(
        mirrored_force,
        mirrored_mask,
        root_pose,
        root_pos + math_utils.quat_apply(q_yaw, mirrored_r_l),
        root_pos + math_utils.quat_apply(q_yaw, mirrored_r_r),
    )
    torch.testing.assert_close(v_eff_mir, v_eff * torch.tensor([1.0, -1.0, -1.0], device=device), atol=1e-5, rtol=1e-5)


def test_hand_mode_transition_ramps_no_discontinuity() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root_pose = torch.tensor([[0.0, 0.0, 0.66, 0.0, 0.0, 0.0, 1.0]], device=device)
    left_pos = torch.tensor([[0.25, 0.25, 0.81]], device=device)
    right_pos = torch.tensor([[0.25, -0.25, 0.81]], device=device)

    # Single-hand -> both-hands forward transitions produce strictly zero spurious yaw at every ramp step.
    for f_mag, side in ((30.0, "left"), (35.0, "left"), (30.0, "right")):
        if side == "left":
            start_m, target_m = torch.tensor([[1.0, 0.0]], device=device), torch.tensor([[1.0, 1.0]], device=device)
            start_f = torch.tensor([[f_mag, 0.0, 0.0, 0.0, 0.0, 0.0]], device=device)
        else:
            start_m, target_m = torch.tensor([[0.0, 1.0]], device=device), torch.tensor([[1.0, 1.0]], device=device)
            start_f = torch.tensor([[0.0, 0.0, 0.0, f_mag, 0.0, 0.0]], device=device)
        target_f = torch.tensor([[0.5 * f_mag, 0.0, 0.0, 0.5 * f_mag, 0.0, 0.0]], device=device)
        for step in range(13):
            alpha = step / 12.0
            v_eff = hg_mdp.compute_hand_admittance_torch(
                start_f + alpha * (target_f - start_f),
                start_m + alpha * (target_m - start_m),
                root_pose,
                left_pos,
                right_pos,
            )
            assert abs(float(v_eff[0, 2].item())) < 1e-6

    # Left -> Right handoff interpolates arm compliance continuously.
    j_pos = torch.tensor([[1.0, 0.0]], device=device)
    j_def = torch.zeros_like(j_pos)
    l_id = torch.tensor([0], dtype=torch.long, device=device)
    r_id = torch.tensor([1], dtype=torch.long, device=device)
    prev_pen = 0.0
    for step in range(1, 13):
        alpha = step / 12.0
        hp = torch.zeros((1, 11), device=device)
        hp[0, 0], hp[0, 1] = 1.0 - alpha, alpha
        pen = float(hg_mdp._joint_deviation_l1_arm_compliant_torch(j_pos, j_def, l_id, r_id, hp, pulled_scale=0.0)[0])
        assert abs(pen - alpha) < 1e-6 and pen - prev_pen <= (1.0 / 12.0) + 1e-5
        prev_pen = pen

    # Release -> Both differential steering ramps monotonically to +0.456 rad/s.
    start_m, target_m = torch.tensor([[0.0, 0.0]], device=device), torch.tensor([[1.0, 1.0]], device=device)
    start_f = torch.zeros((1, 6), device=device)
    target_f = torch.tensor([[-10.0, 0.0, 0.0, 10.0, 0.0, 0.0]], device=device)
    prev_wz = 0.0
    for step in range(1, 13):
        alpha = step / 12.0
        wz = float(
            hg_mdp.compute_hand_admittance_torch(
                start_f + alpha * (target_f - start_f),
                start_m + alpha * (target_m - start_m),
                root_pose,
                left_pos,
                right_pos,
            )[0, 2]
        )
        assert wz >= prev_wz - 1e-6
        prev_wz = wz
    assert abs(prev_wz - 0.456) < 1e-4


def test_warp_torch_term_parity() -> None:
    num_worlds = 32
    torch.manual_seed(7)

    base_vel_in = torch.randn(num_worlds, 3)
    hand_pull_in = torch.randn(num_worlds, 11)
    hand_pull_in[:, 0] = (torch.rand(num_worlds) > 0.5).float()
    hand_pull_in[:, 1] = (torch.rand(num_worlds) > 0.5).float()
    joint_pos_in = torch.randn(num_worlds, 8)
    default_joint_pos_in = torch.randn(num_worlds, 8)
    init_root_vel = torch.randn(num_worlds, 6)

    schema = mdp2.SceneSchema(
        num_worlds,
        0.02,
        {
            "robot": mdp2.EntitySchema(
                {
                    "joints": (
                        "left_shoulder_pitch_joint",
                        "left_shoulder_roll_joint",
                        "left_shoulder_yaw_joint",
                        "left_elbow_joint",
                        "right_shoulder_pitch_joint",
                        "right_shoulder_roll_joint",
                        "right_shoulder_yaw_joint",
                        "right_elbow_joint",
                    ),
                    "vel3": ("vx", "vy", "wz"),
                    "hp11": tuple(f"c{i}" for i in range(11)),
                },
                {
                    "base_vel": mdp2.FieldSchema(("vel3",), wp.float32),
                    "hand_pull": mdp2.FieldSchema(("hp11",), wp.float32),
                    "joint_pos": mdp2.FieldSchema(("joints",), wp.float32),
                    "default_joint_pos": mdp2.FieldSchema(("joints",), wp.float32),
                    "root_com_vel_w": mdp2.FieldSchema(dtype=wp.spatial_vectorf, writable=True),
                },
            )
        },
    )
    rob = mdp2.Entity("robot")
    left_sel = rob.joints("left_.*")
    right_sel = rob.joints("right_.*")
    waist_sel = rob.joints("left_shoulder_roll_joint", "left_elbow_joint", "right_shoulder_roll_joint")

    results = {}
    for backend in ("warp", "torch"):
        builder = mdp2.MDPBuilder(schema)
        builder.add_command(
            "task_split",
            mdp2.Command(hg_mdp.task_split_command, resampling_time_range=(1e9, 1e9), params={"rel_pull_envs": 0.30}),
        )
        builder.add_command(
            "standing_env",
            mdp2.Command(
                hg_mdp.cmd_walk_standing_env_command,
                inputs={"task_id": mdp2.commands.task_split},
                resampling_time_range=(1e9, 1e9),
                params={"rel_standing_envs": 0.10},
            ),
        )
        builder.add_quantity(
            "actor_vel",
            mdp2.Quantity(
                hg_mdp.masked_actor_velocity_command,
                inputs={"base_velocity": rob.base_vel, "task_id": mdp2.commands.task_split},
            ),
        )
        builder.add_quantity(
            "eff_vel",
            mdp2.Quantity(
                hg_mdp.effective_target_velocity,
                inputs={"base_velocity": rob.base_vel, "hand_pull": rob.hand_pull, "task_id": mdp2.commands.task_split},
            ),
        )
        builder.add_quantity(
            "meta",
            mdp2.Quantity(
                hg_mdp.task_meta_obs,
                inputs={"task_id": mdp2.commands.task_split, "base_velocity": rob.base_vel, "hand_pull": rob.hand_pull},
            ),
        )
        builder.add_quantity(
            "priv",
            mdp2.Quantity(
                hg_mdp.hand_pull_priv_obs,
                inputs={"hand_pull": rob.hand_pull, "task_id": mdp2.commands.task_split},
                params={"force_scale": 35.0},
            ),
        )
        builder.add_quantity(
            "arm_dev",
            mdp2.Quantity(
                hg_mdp.joint_deviation_l1_arm_compliant,
                inputs={
                    "joint_pos": rob.joint_pos,
                    "default_joint_pos": rob.default_joint_pos,
                    "left_joint_ids": left_sel,
                    "right_joint_ids": right_sel,
                    "hand_pull": rob.hand_pull,
                },
                params={"pulled_scale": 0.0},
            ),
        )
        builder.add_quantity(
            "waist_dev",
            mdp2.Quantity(
                hg_mdp.joint_deviation_l1_pull_scaled,
                inputs={
                    "joint_pos": rob.joint_pos,
                    "default_joint_pos": rob.default_joint_pos,
                    "joint_ids": waist_sel,
                    "hand_pull": rob.hand_pull,
                },
                params={"active_pull_scale": 0.3},
            ),
        )
        builder.add_event(
            "push_cmd",
            mdp2.Event(
                hg_mdp.push_by_setting_velocity_cmd_only,
                inputs={"task_id": mdp2.commands.task_split},
                outputs={"root_com_vel_w": rob.root_com_vel_w},
                mode=mdp2.EventMode.INTERVAL,
                interval_range_s=(0.02, 0.02),
                params={"velocity_range": ((-0.5, 0.5), (-0.5, 0.5), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0))},
            ),
        )
        compiled = builder.finalize(device="cpu", backend=backend, diagnostics=True)

        root_vel_buf = ProxyArray(wp.zeros((num_worlds,), dtype=wp.spatial_vectorf, device="cpu"))
        root_vel_buf.torch.copy_(init_root_vel)
        field_map = {
            "base_vel": ProxyArray(wp.from_torch(base_vel_in.clone())),
            "hand_pull": ProxyArray(wp.from_torch(hand_pull_in.clone())),
            "joint_pos": ProxyArray(wp.from_torch(joint_pos_in.clone())),
            "default_joint_pos": ProxyArray(wp.from_torch(default_joint_pos_in.clone())),
            "root_com_vel_w": root_vel_buf,
        }
        scene = SimpleNamespace(schema=schema, data=lambda _e, f, fm=field_map: fm[f], entity=lambda _n: None)
        state = compiled.state(scene)
        mdp2.startup(compiled, state)
        trans = compiled.transition()
        mdp2.reset(compiled, state, ProxyArray(wp.from_torch(torch.ones(num_worlds, dtype=torch.bool))))
        mdp2.evaluate(compiled, state, trans)
        mdp2.evaluate(compiled, state, trans)

        ts = state.arrays[mdp2.commands.task_split].torch[:, 0]
        assert int((ts < 0.5).sum()) == 22 and int((ts > 0.5).sum()) == 10
        torch.testing.assert_close(root_vel_buf.torch[ts > 0.5], init_root_vel[ts > 0.5], atol=0.0, rtol=0.0)
        assert float((root_vel_buf.torch[ts < 0.5] - init_root_vel[ts < 0.5]).abs().max()) > 1e-3

        results[backend] = {
            "task_split": ts.clone(),
            "standing_env": state.arrays[mdp2.commands.standing_env].torch.clone(),
            "actor_vel": state.arrays[mdp2.quantities.actor_vel].torch.clone(),
            "eff_vel": state.arrays[mdp2.quantities.eff_vel].torch.clone(),
            "meta": state.arrays[mdp2.quantities.meta].torch.clone(),
            "priv": state.arrays[mdp2.quantities.priv].torch.clone(),
            "arm_dev": state.arrays[mdp2.quantities.arm_dev].torch.clone(),
            "waist_dev": state.arrays[mdp2.quantities.waist_dev].torch.clone(),
            "root_vel": root_vel_buf.torch.clone(),
        }

    for key in results["warp"]:
        torch.testing.assert_close(results["warp"][key], results["torch"][key], atol=1e-5, rtol=1e-5)


def test_dual_critic_isolation_aux_loss_joint_adv_and_warm_start() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    num_envs, num_steps = 16, 4
    obs_groups = {
        "actor": ["policy"],
        "critic": ["critic"],
        "critic_pull": ["critic", "hand_pull_priv"],
        "task_meta": ["task_meta"],
    }

    def _rand_obs(n: int) -> TensorDict:
        task_id = torch.zeros(n, 1, device=device)
        task_id[n // 2 :] = 1.0
        return TensorDict(
            {
                "policy": torch.randn(n, 390, device=device),
                "critic": torch.randn(n, 415, device=device),
                "hand_pull_priv": torch.randn(n, 11, device=device),
                "task_meta": torch.cat((task_id, torch.randn(n, 3, device=device)), dim=-1),
            },
            batch_size=[n],
        )

    obs0 = _rand_obs(num_envs)
    actor = AuxVelActorModel(
        obs=obs0,
        obs_groups=obs_groups,
        obs_set="actor",
        output_dim=23,
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.55},
        aux_vel_dim=3,
    ).to(device)
    critic = DualTaskCriticModel(
        obs=obs0,
        obs_groups=obs_groups,
        obs_set="critic",
        output_dim=1,
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        pull_obs_set="critic_pull",
        task_meta_group="task_meta",
    ).to(device)

    # 1. Zero cross-task critic gradient leakage
    critic.zero_grad()
    critic(obs0)[: num_envs // 2].pow(2).mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in critic.critic_cmd.parameters())
    assert all(p.grad is None or p.grad.abs().sum().item() == 0 for p in critic.critic_pull.parameters())

    critic.zero_grad()
    critic(obs0)[num_envs // 2 :].pow(2).mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in critic.critic_pull.parameters())
    assert all(p.grad is None or p.grad.abs().sum().item() == 0 for p in critic.critic_cmd.parameters())

    # 2. Independent EmpiricalNormalization per task critic
    pull_mean_before = critic.critic_pull.obs_normalizer._mean.clone()
    cmd_only = _rand_obs(8)
    cmd_only["task_meta"][:, 0] = 0.0
    critic.update_normalization(cmd_only)
    torch.testing.assert_close(critic.critic_pull.obs_normalizer._mean, pull_mean_before, atol=0.0, rtol=0.0)
    assert float(critic.critic_cmd.obs_normalizer.count.item()) == 8.0

    cmd_mean_before = critic.critic_cmd.obs_normalizer._mean.clone()
    pull_only = _rand_obs(6)
    pull_only["task_meta"][:, 0] = 1.0
    critic.update_normalization(pull_only)
    torch.testing.assert_close(critic.critic_cmd.obs_normalizer._mean, cmd_mean_before, atol=0.0, rtol=0.0)
    assert float(critic.critic_pull.obs_normalizer.count.item()) == 6.0

    # 3. AuxVelActorModel backprops into shared trunk, NOT into action output layer mlp[-1]
    actor.zero_grad()
    _ = actor(obs0, stochastic_output=False)
    assert actor.last_aux_vel is not None and actor.last_aux_vel.shape == (num_envs, 3)
    (actor.last_aux_vel - obs0["task_meta"][:, 1:4]).pow(2).mean().backward()
    assert actor.aux_vel_head.weight.grad is not None and actor.aux_vel_head.weight.grad.abs().sum().item() > 0
    assert actor.mlp[0].weight.grad is not None and actor.mlp[0].weight.grad.abs().sum().item() > 0
    assert actor.mlp[-1].weight.grad is None or actor.mlp[-1].weight.grad.abs().sum().item() == 0

    # 4. Cross-task joint advantage normalization
    storage = RolloutStorage("rl", num_envs, num_steps, obs0, [23], str(device))
    alg = MultiTaskAuxPPO(
        actor=actor,
        critic=critic,
        storage=storage,
        num_learning_epochs=2,
        num_mini_batches=2,
        aux_vel_loss_coef=0.5,
        warm_start_checkpoint=None,
        device=str(device),
    )
    for _ in range(num_steps):
        o = _rand_obs(num_envs)
        alg.act(o)
        rew = torch.cat((torch.full((num_envs // 2,), 5.0, device=device), torch.full((num_envs // 2,), -1.0, device=device)))
        alg.process_env_step(o, rew, torch.zeros(num_envs, device=device), {})
    alg.compute_returns(_rand_obs(num_envs))
    adv = storage.advantages
    assert abs(float(adv.mean().item())) < 1e-5 and abs(float(adv.std().item()) - 1.0) < 1e-4
    assert float(adv[:, : num_envs // 2].mean().item()) > 0.3 and float(adv[:, num_envs // 2 :].mean().item()) < -0.3

    loss_dict, stats_dict = alg.update()
    assert "aux_vel" in loss_dict and math.isfinite(loss_dict["aux_vel"])
    for key in ("AuxVel/mse_cmd", "AuxVel/mse_pull", "Critic/value_loss_cmd", "Critic/value_loss_pull"):
        assert key in stats_dict and math.isfinite(stats_dict[key])

    # 5. Synthetic single-critic checkpoint warm-start + JIT/ONNX wrapper parity (no external artifact required)
    ref_actor = MLPModel(
        obs=obs0,
        obs_groups={"actor": ["policy"]},
        obs_set="actor",
        output_dim=23,
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.8},
    ).to(device)
    ref_critic = MLPModel(
        obs=obs0,
        obs_groups={"critic": ["critic"]},
        obs_set="critic",
        output_dim=1,
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
    ).to(device)
    with tempfile.TemporaryDirectory() as tmpdir:
        pre_ckpt = Path(tmpdir) / "pretrained.pt"
        torch.save({"actor_state_dict": ref_actor.state_dict(), "critic_state_dict": ref_critic.state_dict()}, pre_ckpt)

        actor_ws = AuxVelActorModel(
            obs=obs0,
            obs_groups=obs_groups,
            obs_set="actor",
            output_dim=23,
            hidden_dims=[512, 256, 128],
            activation="elu",
            obs_normalization=True,
            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.55},
            aux_vel_dim=3,
        ).to(device)
        critic_ws = DualTaskCriticModel(
            obs=obs0,
            obs_groups=obs_groups,
            obs_set="critic",
            output_dim=1,
            hidden_dims=[512, 256, 128],
            activation="elu",
            obs_normalization=True,
            pull_obs_set="critic_pull",
            task_meta_group="task_meta",
        ).to(device)
        alg_ws = MultiTaskAuxPPO(
            actor=actor_ws,
            critic=critic_ws,
            storage=RolloutStorage("rl", num_envs, num_steps, obs0, [23], str(device)),
            warm_start_checkpoint=str(pre_ckpt),
            warm_start_init_std=0.55,
            device=str(device),
        )
        alg_ws.apply_warm_start()

        actor_ws.eval()
        ref_actor.eval()
        critic_ws.eval()
        ref_critic.eval()
        with torch.no_grad():
            torch.testing.assert_close(actor_ws(obs0), ref_actor(obs0), atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(actor_ws.distribution.std_param, torch.full((23,), 0.55, device=device), atol=1e-6, rtol=0.0)
            torch.testing.assert_close(critic_ws.critic_cmd(obs0), ref_critic(obs0), atol=1e-6, rtol=1e-6)


def test_live_walk_env_capture_forces_symmetry_and_runner() -> None:
    cfg = _make_cfg(num_envs=32)
    env = gym.make("X2-Walk-v0", cfg=cfg)
    try:
        base_env = env.unwrapped
        obs, _ = base_env.reset()

        # 1. Exact observation shapes & zero-leakage task split
        assert tuple(obs["policy"].shape) == (32, 390)
        assert tuple(obs["critic"].shape) == (32, 415)
        assert tuple(obs["hand_pull_priv"].shape) == (32, 11)
        assert tuple(obs["task_meta"].shape) == (32, 4)

        is_pull = obs["task_meta"][:, 0] > 0.5
        is_cmd = ~is_pull
        assert int(is_cmd.sum().item()) == 22 and int(is_pull.sum().item()) == 10
        torch.testing.assert_close(obs["policy"][is_pull, 30:45], torch.zeros(10, 15, device=base_env.device), atol=0.0, rtol=0.0)
        torch.testing.assert_close(obs["hand_pull_priv"][is_cmd], torch.zeros(22, 11, device=base_env.device), atol=0.0, rtol=0.0)

        # 2. Zero-delay per-joint action scaling & passive joint isolation
        robot = base_env.scene["robot"]
        j_names = list(robot.joint_names)
        policy_ids = [j_names.index(n) for n in POLICY_JOINT_NAMES]
        passive_ids = [j_names.index(n) for n in PASSIVE_JOINT_NAMES]
        defaults = robot.data.default_joint_pos.torch[0].clone()
        scales = torch.tensor([POLICY_ACTION_SCALES[n] for n in POLICY_JOINT_NAMES], device=base_env.device)
        base_env.step(torch.full((32, 23), 0.5, device=base_env.device))
        tgt = robot.data.joint_pos_target.torch[0]
        torch.testing.assert_close(tgt[policy_ids], defaults[policy_ids] + 0.5 * scales, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(tgt[passive_ids], defaults[passive_ids], rtol=1e-5, atol=1e-5)

        # 3. Sagittal symmetry involution across all 4 obs groups + actions
        td = TensorDict({k: v.clone() for k, v in obs.items()}, batch_size=[32])
        act = torch.randn(32, 23, device=base_env.device)
        obs_aug, act_aug = compute_symmetric_states(base_env, obs=td, actions=act)
        assert obs_aug is not None and act_aug is not None
        obs_mir = TensorDict({k: obs_aug[k][32:].clone() for k in obs_aug.keys()}, batch_size=[32])
        obs_aug2, act_aug2 = compute_symmetric_states(base_env, obs=obs_mir, actions=act_aug[32:])
        for k in td.keys():
            torch.testing.assert_close(obs_aug2[k][32:], td[k], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(act_aug2[32:], act, atol=1e-5, rtol=1e-5)

        # 4. CUDA Graph capture verification
        zero_act = torch.zeros(32, 23, device=base_env.device)
        for _ in range(20):
            obs, rew, _, _, _ = base_env.step(zero_act)
            assert torch.isfinite(rew).all()
            torch.testing.assert_close(obs["policy"][is_pull, 30:45], torch.zeros(10, 15, device=base_env.device), atol=0.0, rtol=0.0)
        assert base_env.is_captured, "MDP2RLEnv must remain CUDA-graph captured!"

        # 5. 15-step wrench/priv/meta alignment, wrist deflection, and partial-reset isolation
        base_env.reset()
        left_id = list(robot.body_names).index("left_wrist_roll_link")
        right_id = list(robot.body_names).index("right_wrist_roll_link")
        hp_target = base_env.state.arrays[mdp2.term_state("commands.hand_pull", "target_force")].torch
        hp_start = base_env.state.arrays[mdp2.term_state("commands.hand_pull", "start_force")].torch
        hp_cur = base_env.state.arrays[mdp2.term_state("commands.hand_pull", "cur_force")].torch
        hp_smask = base_env.state.arrays[mdp2.term_state("commands.hand_pull", "start_mask")].torch
        hp_tmask = base_env.state.arrays[mdp2.term_state("commands.hand_pull", "target_mask")].torch
        hp_cmask = base_env.state.arrays[mdp2.term_state("commands.hand_pull", "cur_mask")].torch
        hp_ramp = base_env.state.arrays[mdp2.term_state("commands.hand_pull", "ramp_step")].torch

        pull_a, pull_b = 22, 23
        pose_init = robot.data.root_link_pose_w.torch.clone()
        vel_init = robot.data.root_com_vel_w.torch.clone()
        jpos_init = robot.data.joint_pos.torch.clone()
        jvel_init = robot.data.joint_vel.torch.clone()
        pose_init[pull_b, 2:] = pose_init[pull_a, 2:]
        vel_init[pull_b] = vel_init[pull_a]
        jpos_init[pull_b] = jpos_init[pull_a]
        jvel_init[pull_b] = jvel_init[pull_a]
        env_b_ids = torch.tensor([pull_b], dtype=torch.long, device=base_env.device)
        robot.write_root_link_pose_to_sim_index(root_pose=pose_init[env_b_ids], env_ids=env_b_ids)
        robot.write_root_com_velocity_to_sim_index(root_velocity=vel_init[env_b_ids], env_ids=env_b_ids)
        robot.write_joint_position_to_sim_index(position=jpos_init[env_b_ids], env_ids=env_b_ids)
        robot.write_joint_velocity_to_sim_index(velocity=jvel_init[env_b_ids], env_ids=env_b_ids)

        hp_smask[pull_a] = 0.0
        hp_tmask[pull_a] = torch.tensor([1.0, 0.0], device=base_env.device)
        hp_cmask[pull_a] = 0.0
        hp_start[pull_a] = 0.0
        hp_target[pull_a] = torch.tensor([30.0, 0.0, 0.0, 0.0, 0.0, 0.0], device=base_env.device)
        hp_cur[pull_a] = 0.0
        hp_ramp[pull_a] = 0.0
        hp_smask[pull_b] = hp_tmask[pull_b] = hp_cmask[pull_b] = 0.0
        hp_start[pull_b] = hp_target[pull_b] = hp_cur[pull_b] = 0.0
        hp_ramp[pull_b] = 0.0

        def _rel_wrist_x(idx: int) -> float:
            rp = robot.data.root_link_pose_w.torch[idx : idx + 1]
            lp = robot.data.body_link_pose_w.torch[idx : idx + 1, left_id, 0:3]
            return float(math_utils.quat_apply_inverse(math_utils.yaw_quat(rp[:, 3:7]), lp - rp[:, 0:3])[0, 0])

        x_a0, x_b0 = _rel_wrist_x(pull_a), _rel_wrist_x(pull_b)
        for step_idx in range(1, 16):
            obs, _, _, _, _ = base_env.step(zero_act)
            assert abs(float(hp_ramp[pull_a].item()) - min(float(step_idx), 12.0)) < 1e-5
            torch.testing.assert_close(obs["hand_pull_priv"][is_pull, 2:8] * 35.0, hp_cur[is_pull], atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(obs["task_meta"][is_pull, 1:4], obs["hand_pull_priv"][is_pull, 8:11], atol=1e-5, rtol=1e-5)
            q_y_all = math_utils.yaw_quat(robot.data.root_link_pose_w.torch[:, 3:7])
            comp_f = wp.to_torch(robot.permanent_wrench_composer.global_force_at_com_w)
            torch.testing.assert_close(comp_f[:, left_id, :], math_utils.quat_apply(q_y_all, hp_cur[:, 0:3]), atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(comp_f[:, right_id, :], math_utils.quat_apply(q_y_all, hp_cur[:, 3:6]), atol=1e-4, rtol=1e-4)
        assert (_rel_wrist_x(pull_a) - x_a0) - (_rel_wrist_x(pull_b) - x_b0) > 0.025

        # Partial reset isolation
        hp_ramp[pull_b] = 4.0
        drop_pose = robot.data.root_link_pose_w.torch.clone()
        drop_pose[pull_a, 2] = 0.20
        env_a_ids = torch.tensor([pull_a], dtype=torch.long, device=base_env.device)
        robot.write_root_link_pose_to_sim_index(root_pose=drop_pose[env_a_ids], env_ids=env_a_ids)
        _, _, term_p, _, _ = base_env.step(zero_act)
        assert bool(term_p[pull_a].item()) and not bool(term_p[pull_b].item())
        assert abs(float(hp_ramp[pull_b].item()) - 5.0) < 1e-5

        # 6. 2-iter OnPolicyRunner.learn + JIT/ONNX parity + decoupled save/reload round-trip
        runner_cfg = X2WalkPPORunnerCfg()
        runner_cfg.num_steps_per_env = 8
        runner_cfg.max_iterations = 2
        runner_cfg.algorithm.num_learning_epochs = 2
        runner_cfg.algorithm.num_mini_batches = 2
        runner_cfg.algorithm.aux_vel_warmup_iters = 0

        vec_env = RslRlVecEnvWrapper(env, clip_actions=runner_cfg.clip_actions)
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = OnPolicyRunner(vec_env, runner_cfg.to_dict(), log_dir=tmpdir, device=str(base_env.device))
            aux_w_before = runner.alg._raw_actor.aux_vel_head.weight.detach().clone()
            runner.learn(num_learning_iterations=2, init_at_random_ep_len=False)
            assert float((runner.alg._raw_actor.aux_vel_head.weight.detach() - aux_w_before).abs().max()) > 1e-6

            ckpt_path = Path(tmpdir) / "walk_ckpt.pt"
            runner.save(str(ckpt_path))
            export_dir = Path(tmpdir) / "export"
            runner.export_policy_to_jit(str(export_dir), filename="policy.pt")
            runner.export_policy_to_onnx(str(export_dir), filename="policy.onnx")

            test_obs = vec_env.get_observations()
            runner.alg.eval_mode()
            with torch.no_grad():
                eager_act = runner.alg._raw_actor(test_obs[:1]).cpu()
                jit_loaded = torch.jit.load(str(export_dir / "policy.pt"))
                torch.testing.assert_close(jit_loaded(test_obs["policy"][:1].cpu()), eager_act, atol=1e-5, rtol=1e-5)

            import onnx
            from onnx.reference import ReferenceEvaluator

            onnx_m = onnx.load(str(export_dir / "policy.onnx"))
            onnx.checker.check_model(onnx_m)
            ort_out = ReferenceEvaluator(onnx_m).run(None, {"obs": test_obs["policy"][:1].cpu().numpy()})[0]
            torch.testing.assert_close(torch.from_numpy(ort_out), eager_act, atol=1e-4, rtol=1e-4)

            # Decoupled playback & resume with nonexistent warm_start_checkpoint
            play_cfg = X2WalkPPORunnerCfg()
            play_cfg.num_steps_per_env = 8
            play_cfg.algorithm.warm_start_checkpoint = "/nonexistent/pretrained.pt"
            play_runner = OnPolicyRunner(vec_env, play_cfg.to_dict(), log_dir=None, device=str(base_env.device))
            play_runner.load(str(ckpt_path))
            with torch.no_grad():
                torch.testing.assert_close(play_runner.get_inference_policy(device=str(base_env.device))(test_obs[:1]).cpu(), eager_act, atol=1e-6, rtol=1e-6)
                torch.testing.assert_close(play_runner.alg._raw_critic(test_obs), runner.alg._raw_critic(test_obs), atol=1e-6, rtol=1e-6)

            resume_cfg = X2WalkPPORunnerCfg()
            resume_cfg.num_steps_per_env = 8
            resume_cfg.resume = True
            resume_cfg.algorithm.num_learning_epochs = 2
            resume_cfg.algorithm.num_mini_batches = 2
            resume_cfg.algorithm.warm_start_checkpoint = "/nonexistent/pretrained.pt"
            resume_runner = OnPolicyRunner(vec_env, resume_cfg.to_dict(), log_dir=tmpdir, device=str(base_env.device))
            resume_runner.load(str(ckpt_path))
            assert resume_runner.alg._update_step == 2
            resume_runner.learn(num_learning_iterations=1, init_at_random_ep_len=False)
            assert resume_runner.alg._update_step == 3
    finally:
        env.close()


if __name__ == "__main__":
    try:
        import pytest

        raise SystemExit(pytest.main([__file__, "-v"]))
    except ModuleNotFoundError:
        for _name, _fn in list(globals().items()):
            if _name.startswith("test_") and callable(_fn):
                _fn()
                print(f"[PASS] {_name}")
