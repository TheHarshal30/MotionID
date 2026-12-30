"""Load processed BEAT2 windows and sample same-speaker / different-clip pairs."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from motionid.beat2 import DEFAULT_PROCESSED
from motionid.io import load_windows


@dataclass
class ClipWindows:
    joints: np.ndarray  # (N, T, J, 3)
    speaker_id: int
    content_id: int
    stem: str
    split: str


@dataclass
class SplitIndex:
    clips: list[ClipWindows]
    by_speaker: dict[int, list[int]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.by_speaker:
            by_speaker: dict[int, list[int]] = {}
            for i, clip in enumerate(self.clips):
                by_speaker.setdefault(clip.speaker_id, []).append(i)
            self.by_speaker = by_speaker

    @property
    def pairable_speakers(self) -> list[int]:
        return sorted(spk for spk, idxs in self.by_speaker.items() if len(idxs) >= 2)

    @property
    def speaker_ids(self) -> np.ndarray:
        return np.asarray([c.speaker_id for c in self.clips], dtype=np.int32)

    @property
    def content_ids(self) -> np.ndarray:
        return np.asarray([c.content_id for c in self.clips], dtype=np.int32)


def load_split_index(processed_dir: str | Path, split: str) -> SplitIndex:
    processed_dir = Path(processed_dir)
    manifest = json.loads((processed_dir / "manifest.json").read_text())
    clips: list[ClipWindows] = []
    for rec in manifest["clips"]:
        if rec["split"] != split:
            continue
        data = load_windows(processed_dir / rec["relpath"])
        joints = np.asarray(data["joints"], dtype=np.float32)
        if joints.shape[0] == 0:
            continue
        clips.append(
            ClipWindows(
                joints=joints,
                speaker_id=int(rec["speaker_id"]),
                content_id=int(rec["content_id"]),
                stem=str(rec["stem"]),
                split=split,
            )
        )
    if not clips:
        raise FileNotFoundError(f"no windows for split={split} in {processed_dir}")
    return SplitIndex(clips=clips)


def sample_contrastive_batch(
    index: SplitIndex,
    *,
    n_speakers: int,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """One window pair per speaker: same person, different clip."""
    pairable = index.pairable_speakers
    if not pairable:
        raise ValueError("no speaker has two clips")
    n_speakers = min(int(n_speakers), len(pairable))
    speakers = rng.choice(pairable, size=n_speakers, replace=False)
    left: list[np.ndarray] = []
    right: list[np.ndarray] = []
    content_a: list[int] = []
    content_b: list[int] = []
    for spk in speakers:
        clip_ids = index.by_speaker[int(spk)]
        a_id, b_id = rng.choice(clip_ids, size=2, replace=False)
        clip_a = index.clips[int(a_id)]
        clip_b = index.clips[int(b_id)]
        wa = clip_a.joints[int(rng.integers(0, clip_a.joints.shape[0]))]
        wb = clip_b.joints[int(rng.integers(0, clip_b.joints.shape[0]))]
        left.append(wa)
        right.append(wb)
        content_a.append(clip_a.content_id)
        content_b.append(clip_b.content_id)
    return {
        "x_a": np.stack(left, axis=0),
        "x_b": np.stack(right, axis=0),
        "speaker_ids": np.asarray(speakers, dtype=np.int32),
        "content_a": np.asarray(content_a, dtype=np.int32),
        "content_b": np.asarray(content_b, dtype=np.int32),
    }


def default_processed_dir() -> Path:
    return DEFAULT_PROCESSED
