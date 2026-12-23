# X2Studio Benchmark Log

Verified training and MuJoCo Sim2Sim evaluation metrics for promoted policies on `main`.

## Promoted Policy: `X2-Walk-v0` (`models/walk/policy.onnx`)

- **Backend**: Isaac Lab `v3.1.0` (`MDP2RLEnv` + `newton_mjwarp`, `env.is_captured = True`)
- **Algorithm**: `MultiTaskAuxPPO` (`AuxVelActorModel` 390->23 + `DualTaskCriticModel` 415/426 + sagittal mirror loss `0.2`, `num_envs = 8194`, `6000` iterations warm-started from a converged omnidirectional walk checkpoint; `policy.onnx` exported as standalone inline-weights ONNX `opset 17`, `SHA-256: 1fae64f25dfeb0d82ef361af063a3e3bf3d28d3e0ae41b51a1b9df1f68a8e8f4`)
- **Training Convergence (`iter 5999`)**:
  - `Mean reward`: `45.16`
  - `vel_xy_rmse`: `0.1547 m/s` | `vel_yaw_rmse`: `0.2359 rad/s`
  - `success_rate`: `98.5%` | `time_out`: `98.6%` | `bad_orientation`: `0.10%`
  - `AuxVel/mse_cmd`: `0.00143` (`RMSE 0.038`) | `AuxVel/mse_pull`: `0.01074` (`RMSE 0.104`)

### MuJoCo Sim2Sim Summary (`policy.onnx` — `[1, 390] -> [1, 23]`, zero force sensor / zero task ID)

| Benchmark | Result | Notes |
| :--- | :--- | :--- |
| `STAND_INIT` (`cmd = [0, 0, 0]`) | `99.6%` both-feet planted, max lift `0.21 cm`, yaw drift `-0.23 deg` | Zero in-place marching |
| Omnidirectional walk (`vx=0.8 / -0.6 / vy=0.4 / diag`) | `0.782 / -0.595 / 0.378 / (0.596, 0.270, 0.481)` | 0 falls, roll `<= 5.2 deg` |
| In-place turn (`wz = 0.50`) | `+0.457 rad/s`, XY drift `3.9 cm` | Active for `\|wz\| >= 0.40 rad/s` |
| `Walk -> Stop` (nominal, 4 axes) | `0.68 - 0.82 s` settle, `0.0%` late lift | 1-2 protective steps then planted |
| `Walk -> Stop` (stress: `f=1.0 Nm, d=40 ms`) | `0.82 - 2.50 s` settle, `100%` planted in `[3..5s]` | 0 falls under friction + 40 ms delay |
| Lateral push (`dvy = +0.5 m/s`, stand / walk) | Recovers in `0.20 s` (1 step) / `0.44 s` (`6.3 deg`) | 0 falls |
| Light touch (`+5 N` / `+8 N` left wrist, `cmd=0`) | `vx = 0.01 - 0.03 m/s`, `100%` planted | Clean deadzone, no false trigger |
| Hand pull (`+20 N` L/R fwd, `-20 N` back, `±20 N` lat) | `vx = +0.40/+0.42/-0.41`, `vy = +0.31/-0.25`, release settle `0.62 - 1.08 s` | Straight-pull yaw drift `< 1 deg`, `100%` planted on release |
| Hand pull diagonal (`+15, +18 N` left wrist, `cmd=0`) | `v = (+0.34, +0.30, +0.07)`, `+15.3 deg` turn, release `0.72 s` | Smooth coupled translation + yaw |
| Hand pull stress (`+20 N` fwd, `f=1.0 Nm, d=40 ms`) | `vx = +0.439 m/s`, yaw `+0.8 deg`, release `1.08 s` | Robust to Sim2Real friction + delay |
