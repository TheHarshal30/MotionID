"""Same-speaker / different-clip positives for open-set verification."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np


def mine_clip_pairs(
    clip_indices: np.ndarray,
    speaker_ids: np.ndarray,
    content_ids: np.ndarray,
    *,
    neg_per_pos: int = 1,
    seed: int = 0,
    max_pos_per_speaker: int | None = None,
) -> dict[str, np.ndarray]:
    """Return index pairs into the clip arrays. Positives never share a content_id."""
    clip_indices = np.asarray(clip_indices, dtype=np.int32)
    speaker_ids = np.asarray(speaker_ids, dtype=np.int32)
    content_ids = np.asarray(content_ids, dtype=np.int32)
    if not (len(clip_indices) == len(speaker_ids) == len(content_ids)):
        raise ValueError("clip_indices, speaker_ids, content_ids must align")

    by_speaker: dict[int, list[int]] = defaultdict(list)
    for row, spk in enumerate(speaker_ids):
        by_speaker[int(spk)].append(int(row))

    rng = np.random.default_rng(seed)
    pos_a: list[int] = []
    pos_b: list[int] = []
    for spk, rows in sorted(by_speaker.items()):
        usable = [r for r in rows]
        if len(usable) < 2:
            continue
        candidates: list[tuple[int, int]] = []
        for i in range(len(usable)):
            for j in range(i + 1, len(usable)):
                ri, rj = usable[i], usable[j]
                if content_ids[ri] == content_ids[rj]:
                    continue
                candidates.append((ri, rj))
        if max_pos_per_speaker is not None and len(candidates) > max_pos_per_speaker:
            pick = rng.choice(len(candidates), size=max_pos_per_speaker, replace=False)
            candidates = [candidates[k] for k in pick]
        for a, b in candidates:
            pos_a.append(a)
            pos_b.append(b)

    n_pos = len(pos_a)
    speakers = list(by_speaker.keys())
    neg_a: list[int] = []
    neg_b: list[int] = []
    n_neg = n_pos * max(int(neg_per_pos), 0)
    attempts = 0
    max_attempts = max(n_neg * 40, 1)
    while len(neg_a) < n_neg and attempts < max_attempts:
        attempts += 1
        if len(speakers) < 2:
            break
        sa, sb = rng.choice(speakers, size=2, replace=False)
        ra = int(rng.choice(by_speaker[int(sa)]))
        rb = int(rng.choice(by_speaker[int(sb)]))
        neg_a.append(ra)
        neg_b.append(rb)

    idx_a = np.asarray(pos_a + neg_a, dtype=np.int32)
    idx_b = np.asarray(pos_b + neg_b, dtype=np.int32)
    labels = np.concatenate(
        [
            np.ones(n_pos, dtype=np.int32),
            np.zeros(len(neg_a), dtype=np.int32),
        ]
    )
    order = rng.permutation(len(idx_a)) if len(idx_a) else np.zeros((0,), dtype=np.int32)
    return {
        "idx_a": idx_a[order],
        "idx_b": idx_b[order],
        "label": labels[order],
        "clip_a": clip_indices[idx_a[order]] if len(idx_a) else np.zeros((0,), dtype=np.int32),
        "clip_b": clip_indices[idx_b[order]] if len(idx_b) else np.zeros((0,), dtype=np.int32),
        "speaker_a": speaker_ids[idx_a[order]] if len(idx_a) else np.zeros((0,), dtype=np.int32),
        "speaker_b": speaker_ids[idx_b[order]] if len(idx_b) else np.zeros((0,), dtype=np.int32),
    }


def pairs_from_manifest_split(clips: list[dict], split: str, **kwargs) -> dict[str, np.ndarray]:
    subset = [c for c in clips if c["split"] == split]
    if not subset:
        raise ValueError(f"no clips in split {split}")
    speaker_ids = np.asarray([c["speaker_id"] for c in subset], dtype=np.int32)
    content_ids = np.asarray([c["content_id"] for c in subset], dtype=np.int32)
    clip_indices = np.arange(len(subset), dtype=np.int32)
    packed = mine_clip_pairs(clip_indices, speaker_ids, content_ids, **kwargs)
    packed["stems_a"] = np.asarray([subset[i]["stem"] for i in packed["idx_a"]])
    packed["stems_b"] = np.asarray([subset[i]["stem"] for i in packed["idx_b"]])
    packed["split"] = np.array(split)
    return packed


def save_pairs(path: str | Path, packed: dict[str, np.ndarray]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **packed)
