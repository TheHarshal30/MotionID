"""Step 2 -- posture vs movement: score fusion and per-body-part breakdown (post-hoc, CPU).

Everything uses the same speaker k-folds and clip order as ``kfold`` / ``kfold-stats``
(``kfold._load_all`` + ``speaker_kfold``), and the same clip-pair trials as
``metrics.clip_pair_trials`` (all clip pairs except same-content).

* **Fusion**: per fold, z-normalize each method's trial scores over that fold's trials
  (label-free) and average them. E1 test embeddings come from ``<kfold_dir>/fold{i}/test_emb.npz``;
  the linear baseline is LDA on per-window joint mean+std fitted on the fold's train speakers.
* **Body parts**: LDA mean+std baseline restricted to one joint group (``only``) or with one
  group removed (``drop``), to see which joints carry identity.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from motionid.ablate import _embed_stats, clip_stats
from motionid.data import SplitIndex
from motionid.metrics import clip_pair_trials, verify_from_trials

# 22 SMPL-X body joints grouped by body part.
BODY_PARTS: dict[str, tuple[int, ...]] = {
    "torso": (0, 3, 6, 9),
    "head_neck": (12, 15),
    "left_arm": (13, 16, 18, 20),
    "right_arm": (14, 17, 19, 21),
    "legs": (1, 2, 4, 5, 7, 8, 10, 11),
}


def _columns(joints: tuple[int, ...], n_joints: int = 22, with_std: bool = True) -> np.ndarray:
    """Feature columns of ``window_stats`` (mean block, then std block) for the given joints."""
    cols = [j * 3 + c for j in joints for c in range(3)]
    if with_std:
        cols += [n_joints * 3 + x for x in cols]
    return np.asarray(sorted(cols), dtype=np.int64)


def _l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8, None)


def _eer_auc(emb: np.ndarray, spk: np.ndarray, con: np.ndarray) -> tuple[float, float]:
    labels, scores = clip_pair_trials(_l2(emb), spk, con)
    r = verify_from_trials(labels, scores)
    return float(r.eer), float(r.auc)


def _znorm(scores: np.ndarray) -> np.ndarray:
    sd = scores.std()
    return (scores - scores.mean()) / (sd if sd > 1e-12 else 1.0)


def fused_eer(embs: list[np.ndarray], spk: np.ndarray, con: np.ndarray, weights: list[float] | None = None) -> tuple[float, float]:
    """Average of per-method z-normalized cosine trial scores (same trial order for every method)."""
    weights = weights or [1.0 / len(embs)] * len(embs)
    labels = None
    total = None
    for w, e in zip(weights, embs):
        lab, sc = clip_pair_trials(_l2(e), spk, con)
        if labels is None:
            labels, total = lab, w * _znorm(sc)
        else:
            assert np.array_equal(lab, labels)
            total = total + w * _znorm(sc)
    r = verify_from_trials(labels, total)
    return float(r.eer), float(r.auc)


def _agg(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    return {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0, "folds": [float(v) for v in a]}


def _fold_e1(kfold_dir: Path, fold: int, stems_order: list[str]) -> np.ndarray:
    d = np.load(kfold_dir / f"fold{fold}" / "test_emb.npz")
    pos = {s: i for i, s in enumerate(d["stems"].tolist())}
    missing = [s for s in stems_order if s not in pos]
    if missing:
        raise KeyError(f"{kfold_dir}/fold{fold}: {len(missing)} test clips missing from test_emb.npz")
    return d["embeddings"][[pos[s] for s in stems_order]]


def posture_analysis(
    everything: SplitIndex,
    folds: list[dict[str, list[int]]],
    *,
    e1_dirs: dict[str, Path] | None = None,
) -> dict:
    """Fusion (if E1 k-fold dirs given) and body-part LDA breakdown on the given folds."""
    e1_dirs = {k: Path(v) for k, v in (e1_dirs or {}).items()}
    feats = clip_stats(everything, with_std=True)["features"]
    spk = everything.speaker_ids
    con = everything.content_ids
    stems = np.asarray([c.stem for c in everything.clips])
    rows: dict[str, dict[str, list[float]]] = {}

    def add(name: str, eer: float, auc: float) -> None:
        rows.setdefault(name, {"eer": [], "auc": []})
        rows[name]["eer"].append(eer)
        rows[name]["auc"].append(auc)

    for i, fold in enumerate(folds):
        tr = np.isin(spk, fold["train"])
        te = np.isin(spk, fold["test"])
        s_te, c_te = spk[te], con[te]
        lda = _embed_stats(feats[tr], spk[tr], feats[te], "lda")
        add("lda_meanstd", *_eer_auc(lda, s_te, c_te))
        for part, joints in BODY_PARTS.items():
            only = _columns(joints)
            keep = np.setdiff1d(np.arange(feats.shape[1]), only)
            add(f"lda_only_{part}", *_eer_auc(_embed_stats(feats[tr][:, only], spk[tr], feats[te][:, only], "lda"), s_te, c_te))
            add(f"lda_drop_{part}", *_eer_auc(_embed_stats(feats[tr][:, keep], spk[tr], feats[te][:, keep], "lda"), s_te, c_te))
        for name, kdir in e1_dirs.items():
            e1 = _fold_e1(kdir, i, stems[te].tolist())
            add(f"e1_{name}", *_eer_auc(e1, s_te, c_te))
            add(f"fusion_e1_{name}+lda", *fused_eer([e1, lda], s_te, c_te))
        print(f"fold {i}: " + " ".join(f"{k}={v['eer'][-1]:.3f}" for k, v in rows.items() if not k.startswith("lda_drop")), flush=True)
    return {name: {"eer": _agg(v["eer"]), "auc": _agg(v["auc"])} for name, v in rows.items()}


def run_posture_analysis(
    *,
    processed_dir: str | Path,
    runs_dir: str | Path,
    out_dir: str | Path,
    e1_runs: tuple[str, ...] = ("kfold", "kfold_static", "kfold_centered", "kfold_velocity", "kfold_shuffle"),
    k: int = 5,
    n_val: int = 3,
    seed: int = 0,
) -> dict:
    from motionid.kfold import _load_all, speaker_kfold

    runs_dir, out_dir = Path(runs_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    everything = _load_all(Path(processed_dir))
    folds = speaker_kfold(everything.speaker_ids, k=k, n_val=n_val, seed=seed)
    e1_dirs = {}
    for r in e1_runs:
        if (runs_dir / r / "fold0" / "test_emb.npz").exists():
            e1_dirs[r.replace("kfold_", "").replace("kfold", "full")] = runs_dir / r
        else:
            print(f"skip {r}: no per-fold test embeddings", flush=True)
    summary = {"k": k, "seed": seed, "n_val": n_val, "body_parts": {p: list(j) for p, j in BODY_PARTS.items()},
               "fusion": "mean of per-method z-normalized cosine trial scores (label-free, per fold)",
               "results": posture_analysis(everything, folds, e1_dirs=e1_dirs)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    for name, r in summary["results"].items():
        print(f"{name:28s} EER {r['eer']['mean']:.3f} ± {r['eer']['std']:.3f}  AUC {r['auc']['mean']:.3f}")
    return summary


def reeval_kfold(*, processed_dir, kfold_dir, checkpoint: str = "best", k: int = 5, n_val: int = 3, seed: int = 0) -> dict:
    """Re-score an existing k-fold run with another per-fold checkpoint (no retraining).

    ``best`` = lowest val-EER epoch of that fold (val speakers only, never the test fold), so it is a
    legitimate selection rule; ``last`` = final epoch.
    """
    import torch

    from motionid.e1 import _select_device, embed_split
    from motionid.encoder import IdentityEncoder
    from motionid.kfold import _load_all, _subset, speaker_kfold
    from motionid.metrics import verify_embeddings

    processed_dir, kfold_dir = Path(processed_dir), Path(kfold_dir)
    device = _select_device()
    everything = _load_all(processed_dir)
    folds = speaker_kfold(everything.speaker_ids, k=k, n_val=n_val, seed=seed)
    rows = []
    for i, fold in enumerate(folds):
        payload = torch.load(kfold_dir / f"fold{i}" / f"{checkpoint}.pt", map_location=device, weights_only=False)
        model = IdentityEncoder(n_joints=int(payload["n_joints"]), embed_dim=int(payload["embed_dim"]))
        model.load_state_dict(payload["model"])
        model.to(device).eval()
        mode = str(payload.get("input_mode", "full"))
        packed = embed_split(model, _subset(everything, fold["test"]), device, input_mode=mode, seed=seed)
        r = verify_embeddings(packed["embeddings"], packed["speaker_ids"], packed["content_ids"], bootstrap=0)
        rows.append({"fold": i, "test": fold["test"], "epoch": int(payload["epoch"]), "eer": float(r.eer), "auc": float(r.auc)})
        print(f"fold {i}: epoch {payload['epoch']} eer={r.eer:.3f} auc={r.auc:.3f}", flush=True)
    summary = {"kfold_dir": str(kfold_dir), "checkpoint": checkpoint, "folds": rows,
               "eer": _agg([r["eer"] for r in rows]), "auc": _agg([r["auc"] for r in rows])}
    (kfold_dir / f"reeval_{checkpoint}.json").write_text(json.dumps(summary, indent=2))
    print(f"{kfold_dir.name} {checkpoint}: EER {summary['eer']['mean']:.3f} ± {summary['eer']['std']:.3f}", flush=True)
    return summary
