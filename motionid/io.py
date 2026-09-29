"""On-disk format for canonical pose windows."""

from __future__ import annotations

from pathlib import Path

import numpy as np

REQUIRED_KEYS = ("joints", "speaker_ids", "content_ids")


def save_windows(
    path: str | Path,
    joints: np.ndarray,
    speaker_ids: np.ndarray,
    content_ids: np.ndarray,
    *,
    fps: float = 30.0,
    extra: dict | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "joints": np.asarray(joints, dtype=np.float32),
        "speaker_ids": np.asarray(speaker_ids),
        "content_ids": np.asarray(content_ids),
        "fps": np.float32(fps),
    }
    if extra:
        payload.update(extra)
    np.savez_compressed(path, **payload)


def load_windows(path: str | Path) -> dict[str, np.ndarray]:
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        missing = [k for k in REQUIRED_KEYS if k not in data.files]
        if missing:
            raise KeyError(f"{path} missing keys {missing}; has {data.files}")
        return {k: data[k] for k in data.files}


def load_joint_sequence(path: str | Path) -> np.ndarray:
    """Load a single (T, J, 3) clip from .npy or .npz (key 'joints' or 'poses')."""
    path = Path(path)
    if path.suffix == ".npy":
        arr = np.load(path)
    elif path.suffix == ".npz":
        with np.load(path) as data:
            if "joints" in data.files:
                arr = data["joints"]
            elif "poses" in data.files:
                arr = data["poses"]
            else:
                raise KeyError(f"{path} has no 'joints' or 'poses' key: {data.files}")
    else:
        raise ValueError(f"unsupported pose file {path}")
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"{path}: expected (T, J, 3), got {arr.shape}")
    return arr
