# X2-Duet-v0

## Simulation and control

Flat plane, Newton MJWarp implicitfast at 500 Hz, policy at 50 Hz. Ground friction
0.1 lets per-world robot friction 0.3–1.4 determine contact. Episodes end at 20 s,
60° pelvis tilt, root below 0.25 m or base contact (joint velocity stays soft-penalized).

Use the Ultra YAML PD and 90% limits. In resolved entity order the 13 policy
targets are default plus scaled residuals on legs and waist yaw. The separate
`duet_upper_body` profile activates wrists (10 Hz, damping ratio 2) and head yaw (8 / 0.5). Drive both
7-axis arms, waist pitch/roll and head yaw with 17 acceleration- and speed-limited
trapezoidal references (ramping 0.8→2.5 rad/s, 3→10 rad/s²), clipped to X2 safe workspace
intersected with soft limits (shoulder pitch [-2.0, 0.8], elbow [-1.80, -0.25], waist roll ±0.35).
Waist pitch uses the intersection with ±0.785 rad, about ±0.283 rad. The simulated head
pitch servo (6 / 0.4) holds a zero target outside both joint sets. Startup
randomizes upper gains 0.7–1.3×, each hand payload 0.0–1.0 kg and CoM
±25 mm per axis, torso mass −1.0 to +2.0 kg and CoM ±40/40/30 mm.

For play or evaluation, call `x2studio_rl.mdp.duet_commands.set_external_target(env.unwrapped, target)`
with absolute angles shaped [17] or [N, 17] in the robot's joint order filtered
by `DUET_UPPER_JOINT_NAMES`. Limits and walking roll suppression stay active.
Pass `None` to resume the sampled goals.

## Commands and curricula

Velocity commands resample every 3–8 s. Ramp standing probability 20→30% and
heading-frame x/y (m/s) and world yaw (rad/s) ranges from half scale to [-0.8,1.0] / ±0.35 / ±1.0 over 6000 updates
with a 0.08 per-axis deadzone and 0.10 norm snap-to-zero.
Norm ≤0.1 selects standing and permits waist roll. Otherwise return roll smoothly
to zero. Standing height floor 0.58→0.40 m over 6000 updates, ceiling 0.65 m.
Walking uses independent 0.50–0.60 m. Nominal ceiling fraction 50→15%.
Upper motion amplitude ramps 15→100% over 7000 updates (clean episodes 40→10%). Sample every 1.5–3.5 s
with 20% stationary probability per arm and 25% holds.
Planar pushes every 4–7 s ramp from 10% to 100% of ±0.5 m/s per axis over
5000 updates and relatch the idle XY anchor. One update spans 24 policy steps. All curricula support `init_progress` for full-distribution fine-tuning.

## Observation and reward contract

Both groups concatenate five samples per term. Policy 85×5 = 425 features
in order, starting with local pelvis angular velocity ×0.2, projected gravity, velocity command (3),
height (1), 0.64 s gait sin/cos (2, zero at rest), relative position and
velocity ×0.05 (30 each, no dummy), previous action (13). Uniform noise before
scaling on angular velocity, gravity, position and velocity (±0.2/0.05/0.01/1.5).
Critic 117×5 = 585 prepends local linear velocity ×2, uses clean policy terms
and appends foot heights, air times, contacts (2 each), world signed log1p forces
(6), trajectory velocities (17).

| Reward family | Terms |
| --- | --- |
| Tracking | XY velocity, yaw rate, pelvis height above lowest sole (0.073 m offset) |
| Stability | Crouch-relaxed pelvis tilt (-2.5), pelvis XY angular speed, posture by mode, idle motion, 25 mm anchor deadband, idle feet, double-support CoM ellipse |
| Gait | Contact phase, air time, 65 mm clearance, slide, spacing, peak two-foot force norm (420 N) and soft landing (310 N, 60 ms) |
| Regularization | Action first/second differences, velocity, acceleration, torque, energy, position/velocity limits, lower-body/torso ground contact, termination (-200) |

## Optimization and acceptance

PPO 4096×24, 20000 updates, save every 500, normalized ELU 512/256/128,
mirror loss 0.5 with half-period gait shift, no augmentation. Entropy 0.01
through 4000 updates then linear to 0.004 at 6000. Accept after registration,
captured CUDA reset and finite rollout, command bounds and roll transition,
mirror involution error below 1e-5, 256×5 smoke checkpoint and clean diff.
