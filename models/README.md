# `models/`

Curated, winning policy bundles promoted after training & verification.

## Recommended Bundle Layout

```text
models/<task>/<variant>_<date>/
├── model.onnx         # Exported inference graph
├── deploy_cfg.yaml    # Obs/action scales, joint names, Kp/Kd, history length, spec_version
└── metadata.yaml      # Git commit, IsaacLab version (v3.1.0), algorithm (PPO/SAC), metrics
```

Raw training checkpoints (`*.pt`, `*.pth`, `*.ckpt`) are ignored by `.gitignore` and should stay in local `logs/` / `outputs/`. Consider Git LFS or GitHub Releases if ONNX bundles grow large.
