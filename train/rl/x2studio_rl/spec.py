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

    if "foot_sole_ref_xy" in spec:
        ref_xy = spec["foot_sole_ref_xy"]
        if len(ref_xy) != 2:
            raise ValueError(f"foot_sole_ref_xy must have 2 entries [x, y], got {ref_xy!r}")

    if "foot_flat_sole_sphere_count" in spec:
        flat_count = int(spec["foot_flat_sole_sphere_count"])
        if flat_count <= 0 or flat_count > len(spheres):
            raise ValueError(
                f"foot_flat_sole_sphere_count={flat_count} out of range [1, {len(spheres)}]"
            )

    profiles = spec.get("actuator_profiles", {})
    if profiles:
        name_set = set(names)
        for profile_name, profile_cfg in profiles.items():
            joint_overrides = profile_cfg.get("joints", {})
            if not joint_overrides:
                raise ValueError(f"actuator_profiles.{profile_name} must define a non-empty 'joints' mapping")
            for joint_name, gains in joint_overrides.items():
                if joint_name not in name_set:
                    raise ValueError(
                        f"actuator_profiles.{profile_name} references unknown joint {joint_name!r}"
                    )
                for gain_key in ("kp", "kd"):
                    if gain_key not in gains or float(gains[gain_key]) < 0.0:
                        raise ValueError(
                            f"actuator_profiles.{profile_name}.joints.{joint_name} requires non-negative {gain_key!r}"
                        )

    return spec


def get_actuator_profile(profile_name: str, spec: dict[str, Any] | None = None) -> dict[str, dict[str, float]]:
    """Return ``{joint_name: {'kp': float, 'kd': float}}`` for a named additive actuator profile."""
    data = load_robot_spec() if spec is None else spec
    profiles = data.get("actuator_profiles", {})
    if profile_name not in profiles:
        raise KeyError(f"Unknown actuator profile {profile_name!r}; available: {sorted(profiles)}")
    return {
        joint_name: {"kp": float(gains["kp"]), "kd": float(gains["kd"])}
        for joint_name, gains in profiles[profile_name]["joints"].items()
    }


def get_sensor_spec(sensor_name: str, spec: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return the dictionary specification for a named robot sensor from the YAML."""
    data = load_robot_spec() if spec is None else spec
    sensors = data.get("sensors", {})
    if sensor_name not in sensors:
        raise KeyError(f"Unknown sensor {sensor_name!r}; available: {sorted(sensors)}")
    return dict(sensors[sensor_name])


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
