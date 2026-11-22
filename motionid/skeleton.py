"""SMPL-X kinematic tree and a mean-body rest pose used as the canonical skeleton."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Official SMPL-X 55-joint names (body, face, hands).
JOINT_NAMES: tuple[str, ...] = (
    "pelvis",
    "left_hip",
    "right_hip",
    "spine1",
    "left_knee",
    "right_knee",
    "spine2",
    "left_ankle",
    "right_ankle",
    "spine3",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "jaw",
    "left_eye",
    "right_eye",
    "left_index1",
    "left_index2",
    "left_index3",
    "left_middle1",
    "left_middle2",
    "left_middle3",
    "left_pinky1",
    "left_pinky2",
    "left_pinky3",
    "left_ring1",
    "left_ring2",
    "left_ring3",
    "left_thumb1",
    "left_thumb2",
    "left_thumb3",
    "right_index1",
    "right_index2",
    "right_index3",
    "right_middle1",
    "right_middle2",
    "right_middle3",
    "right_pinky1",
    "right_pinky2",
    "right_pinky3",
    "right_ring1",
    "right_ring2",
    "right_ring3",
    "right_thumb1",
    "right_thumb2",
    "right_thumb3",
)

# Parent index for each joint; pelvis is the root.
PARENTS: tuple[int, ...] = (
    -1,
    0,
    0,
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    9,
    9,
    12,
    13,
    14,
    16,
    17,
    18,
    19,
    15,
    15,
    15,
    20,
    25,
    26,
    20,
    28,
    29,
    20,
    31,
    32,
    20,
    34,
    35,
    20,
    37,
    38,
    21,
    40,
    41,
    21,
    43,
    44,
    21,
    46,
    47,
    21,
    49,
    50,
    21,
    52,
    53,
)

BODY_JOINT_COUNT = 22
FULL_JOINT_COUNT = 55

LEFT_HIP = 1
RIGHT_HIP = 2
LEFT_SHOULDER = 16
RIGHT_SHOULDER = 17


def _tpose_rest() -> np.ndarray:
    """Approximate 1.70m T-pose joint positions in meters (Y-up, Z-forward)."""
    rest = np.zeros((FULL_JOINT_COUNT, 3), dtype=np.float64)
    rest[0] = (0.0, 0.95, 0.0)  # pelvis
    rest[1] = (-0.09, 0.90, 0.0)
    rest[2] = (0.09, 0.90, 0.0)
    rest[3] = (0.0, 1.05, 0.0)  # spine1
    rest[4] = (-0.09, 0.50, 0.0)
    rest[5] = (0.09, 0.50, 0.0)
    rest[6] = (0.0, 1.20, 0.0)  # spine2
    rest[7] = (-0.09, 0.10, 0.0)
    rest[8] = (0.09, 0.10, 0.0)
    rest[9] = (0.0, 1.32, 0.0)  # spine3
    rest[10] = (-0.09, 0.02, 0.10)
    rest[11] = (0.09, 0.02, 0.10)
    rest[12] = (0.0, 1.48, 0.0)  # neck
    rest[13] = (-0.07, 1.38, 0.0)
    rest[14] = (0.07, 1.38, 0.0)
    rest[15] = (0.0, 1.62, 0.0)  # head
    rest[16] = (-0.20, 1.40, 0.0)
    rest[17] = (0.20, 1.40, 0.0)
    rest[18] = (-0.48, 1.40, 0.0)
    rest[19] = (0.48, 1.40, 0.0)
    rest[20] = (-0.74, 1.40, 0.0)
    rest[21] = (0.74, 1.40, 0.0)
    rest[22] = (0.0, 1.56, 0.04)  # jaw
    rest[23] = (-0.03, 1.66, 0.06)
    rest[24] = (0.03, 1.66, 0.06)

    def _fingers(wrist: int, start: int, sign: float) -> None:
        chains = [
            (0.12, 0.00),  # index
            (0.13, 0.02),  # middle
            (0.10, -0.03),  # pinky
            (0.12, -0.015),  # ring
            (0.09, 0.04),  # thumb
        ]
        for i, (length, y_off) in enumerate(chains):
            j0 = start + 3 * i
            x = rest[wrist, 0]
            for k, frac in enumerate((0.40, 0.70, 1.00)):
                j = j0 + k
                rest[j] = (x + sign * length * frac, rest[wrist, 1] + y_off, rest[wrist, 2])

    _fingers(20, 25, -1.0)
    _fingers(21, 40, 1.0)
    return rest


CANONICAL_REST = _tpose_rest()


def bone_lengths_from_rest(rest: np.ndarray, n_joints: int | None = None) -> np.ndarray:
    n = n_joints or rest.shape[0]
    lengths = np.zeros(n, dtype=np.float64)
    for j in range(1, n):
        p = PARENTS[j]
        lengths[j] = float(np.linalg.norm(rest[j] - rest[p]))
    return lengths


CANONICAL_BONE_LENGTHS = bone_lengths_from_rest(CANONICAL_REST)


@dataclass(frozen=True)
class Skeleton:
    names: tuple[str, ...]
    parents: tuple[int, ...]
    rest: np.ndarray
    bone_lengths: np.ndarray

    @property
    def n_joints(self) -> int:
        return len(self.names)

    @classmethod
    def smplx(cls, n_joints: int = BODY_JOINT_COUNT) -> Skeleton:
        if n_joints not in (BODY_JOINT_COUNT, FULL_JOINT_COUNT):
            raise ValueError(
                f"n_joints must be {BODY_JOINT_COUNT} (body) or {FULL_JOINT_COUNT} (SMPL-X)"
            )
        return cls(
            names=JOINT_NAMES[:n_joints],
            parents=PARENTS[:n_joints],
            rest=CANONICAL_REST[:n_joints].copy(),
            bone_lengths=CANONICAL_BONE_LENGTHS[:n_joints].copy(),
        )


def sequence_bone_lengths(joints: np.ndarray, parents: tuple[int, ...] | np.ndarray) -> np.ndarray:
    """Per-frame bone lengths. joints: (..., J, 3) -> (..., J) with root length 0."""
    joints = np.asarray(joints, dtype=np.float64)
    n_joints = joints.shape[-2]
    lengths = np.zeros(joints.shape[:-1], dtype=np.float64)
    for j in range(1, n_joints):
        p = int(parents[j])
        lengths[..., j] = np.linalg.norm(joints[..., j, :] - joints[..., p, :], axis=-1)
    return lengths
