"""Synthetic multi-identity motion used until BEAT2 is on disk."""

from __future__ import annotations

import numpy as np

from motionid.skeleton import BODY_JOINT_COUNT, Skeleton


def _scale_rest(rest: np.ndarray, height: float, arm_scale: float, leg_scale: float) -> np.ndarray:
    """Non-uniform morphology: height plus independent arm/leg stretch."""
    scaled = rest.copy()
    scaled *= height / 1.70
    # Stretch arms along their rest offset from pelvis after height scale.
    arm_idx = list(range(16, 22))
    leg_idx = [1, 2, 4, 5, 7, 8, 10, 11]
    pelvis = scaled[0].copy()
    for j in arm_idx:
        scaled[j] = pelvis + (scaled[j] - pelvis) * arm_scale
    for j in leg_idx:
        scaled[j] = pelvis + (scaled[j] - pelvis) * leg_scale
    return scaled


def _apply_shared_motion(rest: np.ndarray, t: np.ndarray, content_id: int) -> np.ndarray:
    """Same kinematic choreography for every identity; content_id changes phase/pattern."""
    n_t = t.shape[0]
    joints = np.broadcast_to(rest, (n_t, rest.shape[0], 3)).copy()
    phase = 0.7 * content_id
    omega = 2.0 + 0.15 * (content_id % 5)
    swing = 0.12 * np.sin(omega * t + phase)
    bob = 0.03 * np.sin(2 * omega * t + phase)
    # Walk-like: opposite legs, opposite arms, plus a content-dependent arm gesture.
    joints[:, 4, 2] += swing
    joints[:, 5, 2] -= swing
    joints[:, 7, 2] += 1.2 * swing
    joints[:, 8, 2] -= 1.2 * swing
    joints[:, 18, 1] += 0.08 * np.sin(omega * t + phase + 0.4)
    joints[:, 19, 1] += 0.08 * np.sin(omega * t + phase + 1.1)
    joints[:, 20, 0] += -0.10 * np.sin(1.4 * omega * t + content_id)
    joints[:, 21, 0] += 0.10 * np.sin(1.4 * omega * t + content_id + 0.8)
    joints[:, :, 1] += bob[:, None]
    # Slow orbit so yaw stripping has something to remove.
    yaw = 0.35 * np.sin(0.25 * t + 0.2 * content_id)
    c, s = np.cos(yaw), np.sin(yaw)
    x, z = joints[:, :, 0].copy(), joints[:, :, 2].copy()
    joints[:, :, 0] = c[:, None] * x + s[:, None] * z
    joints[:, :, 2] = -s[:, None] * x + c[:, None] * z
    joints[:, :, 0] += 0.25 * np.sin(0.1 * t + content_id)[:, None]
    joints[:, :, 2] += 0.25 * np.cos(0.1 * t + content_id)[:, None]
    return joints


def synthesize_dataset(
    *,
    n_identities: int = 8,
    n_contents: int = 6,
    frames: int = 180,
    fps: float = 30.0,
    n_joints: int = BODY_JOINT_COUNT,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    skeleton = Skeleton.smplx(n_joints)
    t = np.arange(frames, dtype=np.float64) / fps
    clips: list[np.ndarray] = []
    speakers: list[int] = []
    contents: list[int] = []
    heights = np.linspace(1.50, 1.90, n_identities)
    arm_scales = rng.uniform(0.85, 1.20, size=n_identities)
    leg_scales = rng.uniform(0.88, 1.18, size=n_identities)
    for i in range(n_identities):
        rest = _scale_rest(skeleton.rest, float(heights[i]), float(arm_scales[i]), float(leg_scales[i]))
        rest = rest[:n_joints]
        for c in range(n_contents):
            clips.append(_apply_shared_motion(rest, t, c))
            speakers.append(i)
            contents.append(c)
    return {
        "joints": np.stack(clips, axis=0),
        "speaker_ids": np.asarray(speakers, dtype=np.int32),
        "content_ids": np.asarray(contents, dtype=np.int32),
        "fps": np.float32(fps),
    }
