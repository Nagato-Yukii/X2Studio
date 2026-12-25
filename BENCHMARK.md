# X2Studio Benchmark Log

Verified training and MuJoCo Sim2Sim evaluation metrics for promoted policies on `main`.

## Promoted Policy: `X2-Walk-v0` (`models/walk/policy.onnx`)

- **Backend**: Isaac Lab `v3.1.0` (`MDP2RLEnv` + `newton_mjwarp`, `env.is_captured = True`)
- **Algorithm**: `MultiTaskAuxPPO` (`AuxVelActorModel` 390->23 + `DualTaskCriticModel` 415/426 + sagittal mirror loss `0.2`, `num_envs = 8194`, **single-stage from scratch `8000` iterations**, `4h38m` on RTX 5070 Ti; standalone inline-weights ONNX `opset 17`, `SHA-256: 5398237d741054257ef5fdfbd639da64b1c6d0f8bb12c8e00e38d12e0c263110`, max diff vs PyTorch `2.86e-6`)
- **Training Convergence (`iter 7999`, single-stage from scratch)**:
  - `Mean reward`: `50.48` | `Mean episode length`: `997.8 / 1000`
  - `vel_xy_rmse`: `0.1357 m/s` | `vel_yaw_rmse`: `0.1852 rad/s`
  - `success_rate`: `98.55%` | `time_out`: `98.56%` | `bad_orientation`: `0.18%` | `max_joint_vel_ratio`: `0.809`
  - `AuxVel/mse_cmd`: `0.00110` (`RMSE 0.033`) | `AuxVel/mse_pull`: `0.00772` (`RMSE 0.088`)

### MuJoCo Sim2Sim Summary (`policy.onnx` — `[1, 390] -> [1, 23]`, zero force sensor / zero task ID)

| Benchmark | Result | Notes |
| :--- | :--- | :--- |
| `STAND_INIT` (`cmd = [0, 0, 0]`) | `99.6%` both-feet planted, max lift `0.21 cm`, yaw drift `+0.37 deg` | Zero in-place marching |
| Omnidirectional walk (`vx=0.6 / 0.8 / -0.6 / vy=0.3 / diag`) | `0.59 / 0.79 / -0.58 / 0.25 / (0.58, 0.20, 0.47)` | 0 falls, roll RMS `1.13 - 1.96 deg`, double-support `26 - 35%`, swing clearance `4.8 - 6.2 cm`, median touchdown force `248 - 418 N` (`vx=0.6`: `332 N`) |
| In-place turn sweep (`wz = +0.20 / +0.40 / ±0.50 / +0.80`) | `+0.17 / +0.38 / +0.49 & -0.48 / +0.76 rad/s` | Symmetric `±110 deg` in 3 s at `±0.50`, XY drift `1.1 - 4.9 cm`, roll RMS `1.0 - 1.3 deg` |
| `Walk -> Stop` (nominal, 4 axes) | `0.60 - 1.36 s` settle, max roll `1.0 - 3.2 deg` | Smooth soft deceleration, 0 falls |
| `Walk -> Stop` (stress: `f=1.0 Nm, d=40 ms`) | `0.56 - 1.68 s` settle, max roll `2.3 - 3.3 deg` | 0 falls under friction + 40 ms delay |
| Lateral push (`dvy = +0.5 m/s`, stand / walk) | Recovers in `0.22 s` (`2.4 deg`) / `0.44 s` (`4.7 deg`) | 0 falls |
| Light touch (`5 - 18 N` left wrist, `cmd=0`) | `vx = 0.00 m/s`, `100%` planted | Firm `14 N` deadband (onset `~21-22 N`), no false trigger |
| Straight / back hand pull (`+28/+30/+40 N`, `-28 N`, both `+30 N`) | `vx = +0.27/+0.29/+0.45`, `-0.24`, `+0.27 m/s`, release `0.38 - 0.64 s` | Straight-pull yaw drift `<= 0.5 deg` at `30-40 N`, `100%` planted on release |
| Diagonal heading-aligning pull (`+20, ±20 N` L/R; `+25, +14 N`) | `wz = +0.475 / -0.439 / +0.367 rad/s` (`+98.6 / -92.3 / +74.8 deg`) | Natural forward walk + heading turn, release `0.56 - 0.62 s` (`100%` planted) |
| Lateral (`±25 N`) & two-hand steer (`±15 N` CCW/CW) | `vy = ±0.16 / ±0.15` + `wz = ±0.29 / ±0.31`; steer `+44.9 / -60.0 deg` | Compliant arm/waist, `100%` planted on release |
| Diagonal pull stress (`+20, +20 N`, `f=1.0 Nm, d=40 ms`) | `v = (+0.23, +0.15, +0.43)`, `+86.9 deg` turn, release `0.94 s` | 0 falls, `100%` planted on release |
