"""SMPL-X poses + translation → joint positions (numpy, no PyTorch).

Uses the official 2020 template for rest joints (person betas), then rigid
forward kinematics. Body joints match `smplx.SMPLX` to ~1e-7; that is enough
to keep morphology in the raw joints so canonicalization can be probed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from motionid.skeleton import BODY_JOINT_COUNT, FULL_JOINT_COUNT, PARENTS

DEFAULT_SMPLX_NEUTRAL = Path(
    "/mnt/disk1/sai/GestureSyn/emage_evaltools/smplx_models/smplx/SMPLX_NEUTRAL_2020.npz"
)

_MODEL_CACHE: dict[str, "SmplxNeutral"] = {}


def axis_angle_to_matrix(aa: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Rodrigues: (..., 3) axis-angle → (..., 3, 3) rotation matrices."""
    aa = np.asarray(aa, dtype=np.float64)
    angle = np.linalg.norm(aa, axis=-1, keepdims=True)
    axis = aa / np.clip(angle, eps, None)
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    zeros = np.zeros_like(x)
    skew = np.stack(
        [zeros, -z, y, z, zeros, -x, -y, x, zeros],
        axis=-1,
    ).reshape(aa.shape[:-1] + (3, 3))
    ident = np.eye(3, dtype=np.float64)
    ang = angle[..., None]
    rot = ident + np.sin(ang) * skew + (1.0 - np.cos(ang)) * (skew @ skew)
    rot[angle[..., 0] < eps] = ident
    return rot


def forward_kinematics(
    poses: np.ndarray,
    trans: np.ndarray,
    rest_joints: np.ndarray,
    parents: tuple[int, ...] | np.ndarray = PARENTS,
) -> np.ndarray:
    """Rigid FK. poses (T, J, 3) or (T, J*3), trans (T, 3), rest (J, 3) → (T, J, 3)."""
    poses = np.asarray(poses, dtype=np.float64)
    trans = np.asarray(trans, dtype=np.float64)
    rest_joints = np.asarray(rest_joints, dtype=np.float64)
    if poses.ndim == 2:
        if poses.shape[1] % 3 != 0:
            raise ValueError(f"poses last dim must be 3J, got {poses.shape}")
        n_joints = poses.shape[1] // 3
        poses = poses.reshape(poses.shape[0], n_joints, 3)
    if poses.ndim != 3 or poses.shape[-1] != 3:
        raise ValueError(f"expected poses (T, J, 3), got {poses.shape}")
    n_frames, n_joints, _ = poses.shape
    if rest_joints.shape != (n_joints, 3):
        raise ValueError(f"rest_joints {rest_joints.shape} != ({n_joints}, 3)")
    if trans.shape != (n_frames, 3):
        raise ValueError(f"trans {trans.shape} != ({n_frames}, 3)")

    rot = axis_angle_to_matrix(poses)
    transforms = np.zeros((n_frames, n_joints, 4, 4), dtype=np.float64)
    transforms[:] = np.eye(4)
    transforms[:, 0, :3, :3] = rot[:, 0]
    transforms[:, 0, :3, 3] = rest_joints[0] + trans
    for joint in range(1, n_joints):
        parent = int(parents[joint])
        rel = rest_joints[joint] - rest_joints[parent]
        local = np.zeros((n_frames, 4, 4), dtype=np.float64)
        local[:] = np.eye(4)
        local[:, :3, :3] = rot[:, joint]
        local[:, :3, 3] = rel
        transforms[:, joint] = transforms[:, parent] @ local
    return transforms[:, :, :3, 3]


@dataclass
class SmplxNeutral:
    v_template: np.ndarray
    shapedirs: np.ndarray
    j_regressor: np.ndarray
    parents: np.ndarray
    n_betas: int = 300

    def rest_joints(self, betas: np.ndarray) -> np.ndarray:
        """Shaped rest pose (55, 3). betas may be longer; extra entries ignored."""
        betas = np.asarray(betas, dtype=np.float64).reshape(-1)[: self.n_betas]
        if betas.shape[0] < self.n_betas:
            padded = np.zeros(self.n_betas, dtype=np.float64)
            padded[: betas.shape[0]] = betas
            betas = padded
        shaped = self.v_template + np.einsum("vcd,d->vc", self.shapedirs, betas)
        return self.j_regressor @ shaped

    def joints(
        self,
        poses: np.ndarray,
        trans: np.ndarray,
        betas: np.ndarray,
        *,
        n_joints: int = BODY_JOINT_COUNT,
    ) -> np.ndarray:
        if n_joints not in (BODY_JOINT_COUNT, FULL_JOINT_COUNT):
            raise ValueError(f"n_joints must be 22 or 55, got {n_joints}")
        rest = self.rest_joints(betas)
        posed = forward_kinematics(poses, trans, rest, self.parents)
        return posed[:, :n_joints]


def load_smplx_neutral(path: str | Path | None = None) -> SmplxNeutral:
    if path is None:
        path = os.environ.get("MOTIONID_SMPLX", DEFAULT_SMPLX_NEUTRAL)
    path = Path(path)
    key = str(path.resolve()) if path.exists() else str(path)
    cached = _MODEL_CACHE.get(key)
    if cached is not None:
        return cached
    if not path.is_file():
        raise FileNotFoundError(
            f"SMPL-X 2020 npz not found at {path}. Pass --smplx or set MOTIONID_SMPLX."
        )
    blob = np.load(path, allow_pickle=True)
    parents = blob["kintree_table"][0].astype(np.int64)
    parents[0] = -1
    n_betas = 300
    shapedirs = np.asarray(blob["shapedirs"][:, :, :n_betas], dtype=np.float64)
    model = SmplxNeutral(
        v_template=np.asarray(blob["v_template"], dtype=np.float64),
        shapedirs=shapedirs,
        j_regressor=np.asarray(blob["J_regressor"], dtype=np.float64),
        parents=parents,
        n_betas=n_betas,
    )
    _MODEL_CACHE[key] = model
    return model
