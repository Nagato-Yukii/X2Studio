# `models/`

Curated, winning standalone ONNX policy bundles promoted after training and Sim2Sim verification.

## Bundle Layout

```text
models/<task>/
├── policy.onnx           # Standalone inline-weights ONNX graph (opset 17, no .data sidecar)
└── deploy_manifest.yaml  # Exact obs/action layout, Newton entity joint order, PD gains, scales, SHA-256
```

Raw training checkpoints (`*.pt`, `*.pth`, `*.ckpt`) are excluded by `.gitignore` and kept in local `logs/` / `outputs/`.
