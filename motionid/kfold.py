"""K-fold speaker-disjoint evaluation: E1 vs frozen EMAGE vs mean-pose on every speaker."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from motionid.beat2 import DEFAULT_PROCESSED
from motionid.data import SplitIndex, load_split_index
from motionid.e1 import DEFAULT_RUNS, embed_split, fit_e1
from motionid.e2 import DEFAULT_EMAGE_ROOT, embed_manifest_split, load_emage_encoder
from motionid.encoder import IdentityEncoder
from motionid.metrics import verify_embeddings


def speaker_kfold(speaker_ids, *, k: int = 5, n_val: int = 3, seed: int = 0) -> list[dict[str, list[int]]]:
    """Each speaker is in exactly one test fold. Val speakers come from the remaining ones."""
    unique = np.unique(np.asarray(speaker_ids, dtype=np.int32))
    if k < 2 or k > len(unique):
        raise ValueError(f"k={k} invalid for {len(unique)} speakers")
    rng = np.random.default_rng(seed)
    order = unique.copy()
    rng.shuffle(order)
    test_folds = [sorted(int(x) for x in chunk) for chunk in np.array_split(order, k)]
    folds = []
    for i, test in enumerate(test_folds):
        rest = [int(x) for x in order if int(x) not in test]
        val = sorted(int(x) for x in np.random.default_rng(seed + 1 + i).choice(rest, size=n_val, replace=False))
        train = sorted(x for x in rest if x not in val)
        assert not (set(train) & set(val)) and not (set(train) & set(test)) and not (set(val) & set(test))
        folds.append({"train": train, "val": val, "test": test})
    return folds


def _subset(index: SplitIndex, speakers: list[int]) -> SplitIndex:
    keep = set(speakers)
    return SplitIndex(clips=[c for c in index.clips if c.speaker_id in keep])


def _load_all(processed_dir: Path) -> SplitIndex:
    clips = []
    for split in ("train", "val", "test"):
        clips.extend(load_split_index(processed_dir, split).clips)
    return SplitIndex(clips=clips)


def _verify(emb, spk, con, mask, bootstrap, seed) -> dict:
    return verify_embeddings(emb[mask], spk[mask], con[mask], bootstrap=bootstrap, seed=seed).as_dict()


def _agg(rows: list[dict]) -> dict:
    out = {}
    for key in ("eer", "auc"):
        vals = np.asarray([r[key] for r in rows], dtype=np.float64)
        out[key] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0}
    return out


def run_kfold(
    *,
    processed_dir: str | Path = DEFAULT_PROCESSED,
    out_dir: str | Path = DEFAULT_RUNS / "kfold",
    emage_root: str | Path = DEFAULT_EMAGE_ROOT,
    k: int = 5,
    n_val: int = 3,
    seed: int = 0,
    bootstrap: int = 100,
    skip_baselines: bool = False,
    checkpoint: str = "last",
    train_seed: int = 0,
    **fit_kwargs,
) -> dict:
    processed_dir, out_dir = Path(processed_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    everything = _load_all(processed_dir)
    folds = speaker_kfold(everything.speaker_ids, k=k, n_val=n_val, seed=seed)
    (out_dir / "folds.json").write_text(json.dumps(folds, indent=2))

    baselines = {}
    if not skip_baselines:
        emage, dev = load_emage_encoder(emage_root)
        for method in ("emage", "pose6d_mean"):
            baselines[method] = embed_manifest_split(
                processed_dir=processed_dir, split=None, method=method, model=emage, device=dev
            )
        del emage

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    per_fold, rows = [], {m: [] for m in ("e1", *baselines)}
    histories = []
    for i, fold in enumerate(folds):
        print(f"=== fold {i + 1}/{k} test={fold['test']} val={fold['val']}", flush=True)
        fold_dir = out_dir / f"fold{i}"
        fit = fit_e1(
            _subset(everything, fold["train"]),
            _subset(everything, fold["val"]),
            out_dir=fold_dir,
            seed=seed + i + 1000 * train_seed,  # train_seed varies training only; folds depend on seed
            bootstrap=bootstrap,
            log_index=_subset(everything, fold["test"]),
            **fit_kwargs,
        )
        histories.append(fit["history"])
        if checkpoint not in ("last", "best"):
            raise ValueError(f"checkpoint must be last|best, got {checkpoint}")
        payload = torch.load(fold_dir / f"{checkpoint}.pt", map_location=device, weights_only=False)
        model = IdentityEncoder(n_joints=int(payload["n_joints"]), embed_dim=int(payload["embed_dim"]))
        model.load_state_dict(payload["model"])
        model.to(device)
        test_index = _subset(everything, fold["test"])
        packed = embed_split(model, test_index, device, input_mode=str(payload.get("input_mode", "full")), seed=seed)
        np.savez_compressed(fold_dir / "test_emb.npz", **packed, stems=np.asarray([c.stem for c in test_index.clips]))
        res = {"e1": verify_embeddings(packed["embeddings"], packed["speaker_ids"], packed["content_ids"],
                                       bootstrap=bootstrap, seed=seed).as_dict()}
        res["e1"]["best_epoch"] = int(payload["epoch"])  # epoch of the evaluated checkpoint
        res["e1"]["checkpoint"] = checkpoint
        res["e1"]["input_mode"] = str(payload.get("input_mode", "full"))
        for method, b in baselines.items():
            mask = np.isin(b["speaker_ids"], fold["test"])
            res[method] = _verify(b["embeddings"], b["speaker_ids"], b["content_ids"], mask, bootstrap, seed)
        for m in rows:
            rows[m].append(res[m])
        per_fold.append({"fold": i, **fold, "results": res})
        print(
            " ".join(f"{m}: eer={res[m]['eer']:.3f} auc={res[m]['auc']:.3f}" for m in rows), flush=True
        )
        (out_dir / "summary.json").write_text(json.dumps({"k": k, "folds": per_fold}, indent=2))

    # Pick one epoch for all folds from the mean *validation* curve (never the test fold), report test there.
    n_ep = min(len(h) for h in histories)
    val_curve = np.mean([[h[e]["val_eer"] for e in range(n_ep)] for h in histories], axis=0)
    best_ep = int(np.argmin(val_curve))
    at = lambda e: [h[e]["log_eer"] for h in histories]
    fixed = {"epoch": best_ep + 1, "test_eer": at(best_ep)}
    last = {"epoch": n_ep, "test_eer": at(n_ep - 1)}
    for d in (fixed, last):
        d["mean"], d["std"] = float(np.mean(d["test_eer"])), float(np.std(d["test_eer"], ddof=1))
    summary = {"k": k, "seed": seed, "train_seed": train_seed, "n_val": n_val, "checkpoint": checkpoint, "folds": per_fold,
               "mean_std": {m: _agg(r) for m, r in rows.items()},
               "e1_fixed_epoch": fixed, "e1_last_epoch": last,
               "mean_val_eer_by_epoch": val_curve.tolist(),
               "mean_test_eer_by_epoch": np.mean([[h[e]["log_eer"] for e in range(n_ep)] for h in histories], axis=0).tolist(),
               "fit_kwargs": {k_: (v.__dict__ if hasattr(v, "__dict__") else v) for k_, v in fit_kwargs.items()}}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    for m, a in summary["mean_std"].items():
        print(f"{m}: EER {a['eer']['mean']:.3f} ± {a['eer']['std']:.3f}  AUC {a['auc']['mean']:.3f} ± {a['auc']['std']:.3f}")
    print(f"e1 fixed epoch {fixed['epoch']} (mean val curve): test EER {fixed['mean']:.3f} ± {fixed['std']:.3f}")
    print(f"e1 last epoch {last['epoch']}: test EER {last['mean']:.3f} ± {last['std']:.3f}")
    return summary
