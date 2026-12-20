"""Robot specification loader and integrity validator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
ROBOT_SPECS_DIR = REPO_ROOT / "robot_specs"
DEFAULT_SPEC_PATH = ROBOT_SPECS_DIR / "x2_ultra_spec.yaml"


def _validate_bijection(name: str, indices: list[int], n: int) -> None:
    if len(indices) != n or set(indices) != set(range(n)):
        raise ValueError(f"{name} must be a permutation of 0..{n - 1}, got length {len(indices)}")


def validate_robot_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """Validate required fields, array lengths, and index permutations."""
    num_dofs = int(spec["num_dofs"])
    joints = spec["joints"]
    names = list(joints["names"])

    if len(names) != num_dofs:
        raise ValueError(f"Expected {num_dofs} joint names, got {len(names)}")
    if len(set(names)) != num_dofs:
        raise ValueError("Duplicate joint names detected in spec")

    for key in ("default_dof_pos", "armature", "kp", "kd", "effort_limit", "velocity_limit", "action_scale"):
        values = joints[key]
        if len(values) != num_dofs:
            raise ValueError(f"joints.{key} length {len(values)} != num_dofs {num_dofs}")

    m2i = list(joints["mujoco_to_isaac_idx"])
    i2m = list(joints["isaac_to_mujoco_idx"])
    j2a = list(joints["joint_to_actuator_idx"])
    _validate_bijection("mujoco_to_isaac_idx", m2i, num_dofs)
    _validate_bijection("isaac_to_mujoco_idx", i2m, num_dofs)
    _validate_bijection("joint_to_actuator_idx", j2a, num_dofs)

    for i in range(num_dofs):
        if i2m[m2i[i]] != i or m2i[i2m[i]] != i:
            raise ValueError(
                f"mujoco_to_isaac_idx and isaac_to_mujoco_idx are not exact inverses at index {i}"
            )

    for key in ("foot_sole_offset_z", "default_base_height", "spawn_base_height"):
        if key not in spec:
            raise ValueError(f"Missing required top-level spec field: {key}")

    spheres = spec.get("foot_collision_spheres", [])
    if len(spheres) == 0 or any(len(s) != 4 for s in spheres):
        raise ValueError("foot_collision_spheres must be a non-empty list of [cx, cy, cz, radius] entries")

    return spec


def get_usd_path(spec: dict[str, Any] | None = None) -> Path:
    """Resolve the absolute path to the converted USD asset declared in the spec."""
    data = load_robot_spec() if spec is None else spec
    rel_or_abs = Path(data["assets"]["usd_path"])
    usd_path = rel_or_abs if rel_or_abs.is_absolute() else REPO_ROOT / rel_or_abs
    if not usd_path.exists():
        raise FileNotFoundError(f"Robot USD asset not found: {usd_path}")
    return usd_path


def load_robot_spec(path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate an X2 robot specification YAML file."""
    spec_path = Path(path) if path is not None else DEFAULT_SPEC_PATH
    with spec_path.open("r", encoding="utf-8") as f:
        spec = yaml.safe_load(f)
    return validate_robot_spec(spec)
