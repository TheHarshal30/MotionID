"""Zhou et al. 6D rotations, matching EMAGE (`matrix[..., :2, :]`)."""

from __future__ import annotations

import numpy as np

from motionid.smplx_fk import axis_angle_to_matrix


def axis_angle_poses_to_6d(poses: np.ndarray) -> np.ndarray:
    """poses (T, 165) or (T, 55, 3) → (T, 330)."""
    poses = np.asarray(poses, dtype=np.float64)
    if poses.ndim == 2 and poses.shape[-1] == 165:
        poses = poses.reshape(poses.shape[0], 55, 3)
    if poses.ndim != 3 or poses.shape[-1] != 3:
        raise ValueError(f"expected (T, 55, 3) or (T, 165), got {poses.shape}")
    rot = axis_angle_to_matrix(poses)
    return np.asarray(rot[..., :2, :].reshape(poses.shape[0], -1), dtype=np.float32)
