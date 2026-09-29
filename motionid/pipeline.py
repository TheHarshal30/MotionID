"""End-to-end: pose sequences → canonical windows."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from motionid.canonicalize import CanonicalizeConfig, canonicalize
from motionid.windows import WindowConfig, window_sequence


@dataclass(frozen=True)
class PipelineConfig:
    canonicalize: CanonicalizeConfig = CanonicalizeConfig()
    windows: WindowConfig = WindowConfig()


def process_clip(joints: np.ndarray, config: PipelineConfig | None = None) -> np.ndarray:
    """Canonicalize one (T, J, 3) clip and return (N, W, J, 3) windows."""
    config = config or PipelineConfig()
    posed = canonicalize(joints, config.canonicalize)
    return window_sequence(posed, config.windows)


def process_clips(
    clips: np.ndarray,
    speaker_ids: np.ndarray,
    content_ids: np.ndarray,
    config: PipelineConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Process a batch of clips. clips: (B, T, J, 3)."""
    config = config or PipelineConfig()
    windows: list[np.ndarray] = []
    speakers: list[int] = []
    contents: list[int] = []
    for joints, spk, content in zip(clips, speaker_ids, content_ids):
        w = process_clip(joints, config)
        if w.shape[0] == 0:
            continue
        windows.append(w)
        speakers.extend([int(spk)] * w.shape[0])
        contents.extend([int(content)] * w.shape[0])
    if not windows:
        j = config.canonicalize.n_joints
        w = config.windows.window_frames
        return (
            np.zeros((0, w, j, 3), dtype=np.float64),
            np.zeros((0,), dtype=np.int32),
            np.zeros((0,), dtype=np.int32),
        )
    return np.concatenate(windows, axis=0), np.asarray(speakers, dtype=np.int32), np.asarray(
        contents, dtype=np.int32
    )
