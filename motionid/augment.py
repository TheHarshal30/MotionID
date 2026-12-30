"""Training-time augmentation for canonical motion windows (N, T, J, 3)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Left/right joint pairs among the 22 SMPL-X body joints.
MIRROR_PAIRS = ((1, 2), (4, 5), (7, 8), (10, 11), (13, 14), (16, 17), (18, 19), (20, 21))


@dataclass(frozen=True)
class AugmentConfig:
    noise_std: float = 0.0  # metres of per-joint Gaussian jitter
    speed_min: float = 1.0  # sample a random sub-segment of speed_min..1 of the window, stretch to full length
    mirror: bool = False  # swap left/right with p=0.5; may hurt if handedness is part of identity

    @property
    def active(self) -> bool:
        return self.noise_std > 0 or self.speed_min < 1.0 or self.mirror


def _mirror_perm(n_joints: int) -> np.ndarray:
    perm = np.arange(n_joints)
    for a, b in MIRROR_PAIRS:
        if a < n_joints and b < n_joints:
            perm[a], perm[b] = b, a
    return perm


def _stretch(window: np.ndarray, rng: np.random.Generator, speed_min: float) -> np.ndarray:
    t = window.shape[0]
    length = int(round(t * rng.uniform(speed_min, 1.0)))
    length = max(2, min(length, t))
    start = int(rng.integers(0, t - length + 1))
    seg = window[start : start + length]
    src = np.linspace(0, length - 1, t)
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, length - 1)
    frac = (src - lo)[:, None, None].astype(window.dtype)
    return seg[lo] * (1 - frac) + seg[hi] * frac


def augment_windows(x: np.ndarray, rng: np.random.Generator, cfg: AugmentConfig) -> np.ndarray:
    if not cfg.active:
        return x
    out = np.array(x, copy=True)
    if cfg.speed_min < 1.0:
        out = np.stack([_stretch(w, rng, cfg.speed_min) for w in out])
    if cfg.mirror:
        perm = _mirror_perm(out.shape[2])
        flip = rng.random(out.shape[0]) < 0.5
        out[flip] = out[flip][:, :, perm]
        out[flip, ..., 0] *= -1.0
    if cfg.noise_std > 0:
        out = out + rng.normal(0.0, cfg.noise_std, size=out.shape).astype(out.dtype)
    return out
