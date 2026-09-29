"""Canonicalize pose sequences: strip translation/yaw, retarget bone lengths."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from motionid.skeleton import (
    LEFT_HIP,
    LEFT_SHOULDER,
    RIGHT_HIP,
    RIGHT_SHOULDER,
    Skeleton,
    sequence_bone_lengths,
)


@dataclass(frozen=True)
class CanonicalizeConfig:
    n_joints: int = 22
    align_yaw: bool = True
    retarget_bones: bool = True
    eps: float = 1e-8


def _yaw_from_hips_and_shoulders(frame: np.ndarray, eps: float) -> float:
    """Angle of facing direction from +Z, using hip and shoulder lines."""
    hip = frame[RIGHT_HIP] - frame[LEFT_HIP]
    shoulder = frame[RIGHT_SHOULDER] - frame[LEFT_SHOULDER]
    lateral = 0.5 * (hip + shoulder)
    lateral[1] = 0.0
    # In T-pose, left→right is +X; left→right × +Y = +Z (forward).
    forward = np.array([-lateral[2], 0.0, lateral[0]], dtype=np.float64)
    norm = float(np.linalg.norm(forward))
    if norm < eps:
        return 0.0
    return float(np.arctan2(forward[0], forward[2]))


def _rotate_y(joints: np.ndarray, angle: float) -> np.ndarray:
    """Rotate (J, 3) or (T, J, 3) around Y by -angle so facing becomes +Z."""
    c = np.cos(angle)
    s = np.sin(angle)
    x = joints[..., 0]
    y = joints[..., 1]
    z = joints[..., 2]
    # R_y(-α): x' = x c - z s, z' = x s + z c
    out = np.empty_like(joints, dtype=np.float64)
    out[..., 0] = x * c - z * s
    out[..., 1] = y
    out[..., 2] = x * s + z * c
    return out


def strip_root_and_yaw(joints: np.ndarray, *, align_yaw: bool = True, eps: float = 1e-8) -> np.ndarray:
    """Remove pelvis translation and (optionally) per-frame yaw.

    joints: (T, J, 3)
    """
    joints = np.asarray(joints, dtype=np.float64)
    if joints.ndim != 3 or joints.shape[-1] != 3:
        raise ValueError(f"expected (T, J, 3), got {joints.shape}")
    centered = joints - joints[:, 0:1, :]
    if not align_yaw:
        return centered
    aligned = np.empty_like(centered)
    for t in range(centered.shape[0]):
        yaw = _yaw_from_hips_and_shoulders(centered[t], eps)
        aligned[t] = _rotate_y(centered[t], yaw)
    return aligned


def retarget_bone_lengths(
    joints: np.ndarray,
    skeleton: Skeleton,
    *,
    eps: float = 1e-8,
) -> np.ndarray:
    """Keep bone directions, replace lengths with the canonical skeleton.

    joints: (T, J, 3)
    """
    joints = np.asarray(joints, dtype=np.float64)
    t_count, n_joints, _ = joints.shape
    if n_joints != skeleton.n_joints:
        raise ValueError(f"joint count {n_joints} != skeleton {skeleton.n_joints}")
    out = np.zeros_like(joints)
    out[:, 0] = joints[:, 0]
    parents = skeleton.parents
    target = skeleton.bone_lengths
    for j in range(1, n_joints):
        p = parents[j]
        vec = joints[:, j] - joints[:, p]
        norms = np.linalg.norm(vec, axis=-1, keepdims=True)
        direction = vec / np.clip(norms, eps, None)
        out[:, j] = out[:, p] + direction * target[j]
    return out


def canonicalize(joints: np.ndarray, config: CanonicalizeConfig | None = None) -> np.ndarray:
    """Full Stage-1 pose path: origin, facing, canonical bone lengths."""
    config = config or CanonicalizeConfig()
    skeleton = Skeleton.smplx(config.n_joints)
    joints = np.asarray(joints, dtype=np.float64)
    if joints.shape[-2] != config.n_joints:
        raise ValueError(
            f"expected {config.n_joints} joints, got {joints.shape[-2]}. "
            "Use n_joints=55 for full SMPL-X including hands."
        )
    posed = strip_root_and_yaw(joints, align_yaw=config.align_yaw, eps=config.eps)
    if config.retarget_bones:
        posed = retarget_bone_lengths(posed, skeleton, eps=config.eps)
    return posed


def mean_bone_lengths(joints: np.ndarray, skeleton: Skeleton) -> np.ndarray:
    """Time-averaged bone lengths, root slot dropped. joints: (T, J, 3) or (N, T, J, 3)."""
    lengths = sequence_bone_lengths(joints, skeleton.parents)
    # drop root (always 0)
    lengths = lengths[..., 1:]
    if joints.ndim == 3:
        return lengths.mean(axis=0)
    if joints.ndim == 4:
        return lengths.mean(axis=1)
    raise ValueError(f"expected (T,J,3) or (N,T,J,3), got {joints.shape}")
