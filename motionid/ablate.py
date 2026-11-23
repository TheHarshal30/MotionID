"""TODO step 3 -- what is E1 using: posture or dynamics?

Two kinds of controls, both scored exactly like E1 (clip embedding = mean over
windows, cosine, identity-disjoint EER/AUC on the same speaker k-folds):

* **Input ablations of E1** (same ST-GCN, same training, different input):
  ``shuffle`` permutes the frames of every window (keeps the pose distribution,
  destroys temporal order / velocity); ``static`` replaces every frame by the
  window's mean pose (posture only); ``centered`` subtracts the window's mean
  pose (movement only); ``velocity`` feeds frame-to-frame joint velocity only.
* **No-network statistics**: per-window mean (and std) of canonical joints over
  time, averaged per clip. ``*_z`` = z-scored cosine (train-fold statistics);
  ``*_lda`` = linear discriminant projection fitted on train-fold speakers only.

Ladder (least -> most temporal information): static / stats_mean  <
stats_meanstd < shuffle < full.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from motionid.data import SplitIndex
from motionid.metrics import verify_embeddings

INPUT_MODES = ("full", "shuffle", "static", "centered", "velocity")
FPS = 30.0
STATS_METHODS = ("stats_mean_z", "stats_meanstd_z", "stats_mean_lda", "stats_meanstd_lda")


def apply_input_mode(x: np.ndarray, mode: str, rng: np.random.Generator) -> np.ndarray:
    """x: (N, T, J, 3) windows -> ablated windows of the same shape."""
    if mode == "full":
        return x
    if mode == "shuffle":
        n, t = x.shape[:2]
        order = np.argsort(rng.random((n, t)), axis=1)
        return x[np.arange(n)[:, None], order]
    if mode == "static":
        return np.broadcast_to(x.mean(axis=1, keepdims=True), x.shape).copy()
    if mode == "centered":  # dynamics only: posture (window mean pose) removed, motion around it kept
        return x - x.mean(axis=1, keepdims=True)
    if mode == "velocity":  # dynamics only: per-frame joint velocity in m/s, first frame zero
        v = np.zeros_like(x)
        v[:, 1:] = (x[:, 1:] - x[:, :-1]) * FPS
        return v
    raise ValueError(f"unknown input mode {mode!r}; use one of {INPUT_MODES}")


def window_stats(joints: np.ndarray, *, with_std: bool = True) -> np.ndarray:
    """(N, T, J, 3) -> (N, J*3) temporal mean, plus (N, J*3) temporal std if ``with_std``."""
    joints = np.asarray(joints, dtype=np.float64)
    n = joints.shape[0]
    parts = [joints.mean(axis=1).reshape(n, -1)]
    if with_std:
        parts.append(joints.std(axis=1).reshape(n, -1))
    return np.concatenate(parts, axis=1)


def clip_stats(index: SplitIndex, *, with_std: bool) -> dict[str, np.ndarray]:
    return {
        "features": np.stack([window_stats(c.joints, with_std=with_std).mean(axis=0) for c in index.clips]),
        "speaker_ids": index.speaker_ids,
        "content_ids": index.content_ids,
    }


def _embed_stats(train: np.ndarray, train_spk: np.ndarray, test: np.ndarray, kind: str) -> np.ndarray:
    mu = train.mean(axis=0)
    sd = train.std(axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    ztr, zte = (train - mu) / sd, (test - mu) / sd
    if kind == "z":
        return zte
    if kind == "lda":
        lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto")
        lda.fit(ztr, train_spk)
        return lda.transform(zte)
    raise ValueError(kind)


def stats_kfold(
    everything: SplitIndex,
    folds: list[dict[str, list[int]]],
    *,
    bootstrap: int = 100,
    seed: int = 0,
) -> dict:
    """Score the no-network stats baselines on given folds (fit on each fold's train speakers only)."""
    feats = {ws: clip_stats(everything, with_std=ws) for ws in (False, True)}
    spk = everything.speaker_ids
    con = everything.content_ids
    per_fold, rows = [], {m: [] for m in STATS_METHODS}
    for i, fold in enumerate(folds):
        tr = np.isin(spk, fold["train"])
        te = np.isin(spk, fold["test"])
        res = {}
        for method in STATS_METHODS:
            _, which, kind = method.split("_")
            x = feats[which == "meanstd"]["features"]
            emb = _embed_stats(x[tr], spk[tr], x[te], kind)
            res[method] = verify_embeddings(emb, spk[te], con[te], bootstrap=bootstrap, seed=seed).as_dict()
            rows[method].append(res[method])
        per_fold.append({"fold": i, **fold, "results": res})
        print(f"fold {i}: " + " ".join(f"{m}={res[m]['eer']:.3f}" for m in STATS_METHODS), flush=True)
    mean_std = {}
    for m, r in rows.items():
        mean_std[m] = {}
        for key in ("eer", "auc"):
            vals = np.asarray([x[key] for x in r], dtype=np.float64)
            mean_std[m][key] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0}
    return {"folds": per_fold, "mean_std": mean_std}


def run_stats_kfold(
    *,
    processed_dir: str | Path,
    out_dir: str | Path,
    k: int = 5,
    n_val: int = 3,
    seed: int = 0,
    bootstrap: int = 100,
) -> dict:
    from motionid.kfold import _load_all, speaker_kfold  # same folds as `kfold`

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    everything = _load_all(Path(processed_dir))
    folds = speaker_kfold(everything.speaker_ids, k=k, n_val=n_val, seed=seed)
    (out_dir / "folds.json").write_text(json.dumps(folds, indent=2))
    summary = {"k": k, "seed": seed, "n_val": n_val, **stats_kfold(everything, folds, bootstrap=bootstrap, seed=seed)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    for m, a in summary["mean_std"].items():
        print(f"{m}: EER {a['eer']['mean']:.3f} ± {a['eer']['std']:.3f}  AUC {a['auc']['mean']:.3f} ± {a['auc']['std']:.3f}")
    return summary
