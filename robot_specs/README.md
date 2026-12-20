# `robot_specs/`

Single source of truth for X2 Ultra hardware parameters shared by training (`train/`) and future deployment (`deploy/`).

## Files

- `x2_ultra_spec.yaml` (`v1.3.0`):
  - 31-DoF joint names (MuJoCo/ROS 2 hardware order) & strictly mirror-symmetric, flat-footed `default_dof_pos` (`hip_pitch=-0.25, knee=+0.45, ankle_pitch=-0.20` ⇒ foot sole parallel to ground, `R22 = 1.0`).
  - `default_base_height: 0.660` (reward target, exact URDF FK `0.659291 m`), `spawn_base_height: 0.672` (guarantees 0% ground penetration across `0.85..1.15` reset joint scales), `foot_sole_offset_z: 0.073`, and exact 12-sphere `foot_collision_spheres` coordinates from URDF.
  - Real reflected rotor inertias (`armature`) from AgiBot engineers: PF96 (`0.03375056`), PF74 (`0.00851497`), PF59 (`0.00324350`), HAND (`0.02040200`). **HEAD (`0.00100000`) was not provided by AgiBot and is an empirical estimate.**
  - `effort_limit` & `velocity_limit`: **0.9×** official URDF/manual values (`limit_scale: 0.9`).
  - DreamWaQ / BeyondMimic 2nd-order PD model ($f_n = 10\text{ Hz}, \zeta = 2.0$): $K_p = I_{\text{arm}} \omega_n^2$, $K_d = 2\zeta I_{\text{arm}} \omega_n$, and per-joint `action_scale = 0.25 * effort_limit_0.9 / Kp` for the 23 policy joints.
  - Non-policy joints (8 DoFs: 6 wrists + 2 head): pure damping (`Kp = 0.0, Kd = 1.5`), using the damping/safe-default state from `x2ultraDeploy/deploy/legged_system/src/LeggedSystem.cpp#L733-L734`. Note that existing `DreamWaqState.cpp#L478` later overwrites all 31 joints with active YAML PD for its 31-DoF policy; future `X2Studio/deploy/` must explicitly command `Kp = 0.0, Kd = 1.5` for these 8 passive joints and consume a versioned 23-DoF policy manifest (exact entity joint order, defaults, per-joint PD & `action_scale`, and term-major obs layout).
  - Joint-order permutation tables, `rgbd_head_front` extrinsics, and `assets.usd_path`.
- `assets/x2_ultra/` (~33 MB): Multi-physics USD converted from `/home/suzumiyaharuhi/Desktop/X2_URDF-v1.3.0/x2_ultra_simple_collision.urdf` via Isaac Lab `v3.1.0` `scripts/tools/convert_urdf.py --merge_joints --joint_stiffness 0.0 --joint_damping 0.0` (contains `physics.usda`, `physx.usda`, and `mujoco.usda` payloads).

> **Note:** Track `assets/x2_ultra/` via Git LFS (or regenerate with `convert_urdf.py`) before pushing to GitHub if you want to keep raw git history small.
