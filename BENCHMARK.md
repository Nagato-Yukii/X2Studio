# X2Studio Benchmark Log

Track per-task experiments (e.g. PPO vs native RSL-RL SAC, `MDP2RLEnv` vs `ManagerBasedRLEnv`) and record which variant is promoted to `main`.

| Task | Variant | Env / Backend | Algorithm | Vel Tracking RMSE | Torque Smoothness | Survival / Push Recovery | Sim2Sim | Promoted | Notes |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `flat_omni` | TBD | `MDP2RLEnv` / `newton_mjwarp` | PPO / SAC | - | - | - | - | - | Pending initial migration |
| `stairs` | TBD | TBD / `newton_mjwarp` | PPO / SAC | - | - | - | - | - | Pending initial migration |
| `decoupled_wbc` | TBD | TBD / `newton_mjwarp` | PPO / SAC | - | - | - | - | - | Pending initial migration |
