"""Fixed-length temporal windows with a motion-energy gate."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WindowConfig:
    window_frames: int = 90
    stride: int = 45
    min_energy: float = 5e-4
    fps: float = 30.0


def motion_energy(joints: np.ndarray) -> float:
    """Mean per-joint displacement between consecutive frames."""
    joints = np.asarray(joints, dtype=np.float64)
    if joints.shape[0] < 2:
        return 0.0
    delta = np.diff(joints, axis=0)
    return float(np.mean(np.linalg.norm(delta, axis=-1)))


def window_sequence(
    joints: np.ndarray,
    config: WindowConfig | None = None,
) -> np.ndarray:
    """Slice (T, J, 3) into (N, W, J, 3), dropping near-static windows."""
    config = config or WindowConfig()
    joints = np.asarray(joints, dtype=np.float64)
    t_count = joints.shape[0]
    w = config.window_frames
    if t_count < w:
        return np.zeros((0, w) + joints.shape[1:], dtype=np.float64)
    starts = range(0, t_count - w + 1, config.stride)
    kept: list[np.ndarray] = []
    for start in starts:
        clip = joints[start : start + w]
        if motion_energy(clip) >= config.min_energy:
            kept.append(clip)
    if not kept:
        return np.zeros((0, w) + joints.shape[1:], dtype=np.float64)
    return np.stack(kept, axis=0)
