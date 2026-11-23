"""Experiment E3: 1:N identification after enrolling one clip per person."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from motionid.beat2 import DEFAULT_PROCESSED
from motionid.data import load_split_index
from motionid.e1 import DEFAULT_RUNS, _select_device, embed_split
from motionid.encoder import IdentityEncoder


def _l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.clip(n, 1e-8, None)


def _clips_by_speaker(speaker_ids: np.ndarray) -> dict[int, np.ndarray]:
    by: dict[int, list[int]] = defaultdict(list)
    for i, spk in enumerate(speaker_ids):
        by[int(spk)].append(i)
    return {spk: np.asarray(idx, dtype=np.int32) for spk, idx in by.items()}


def enrolment_vs_n(
    embeddings: np.ndarray,
    speaker_ids: np.ndarray,
    *,
    gallery_sizes: list[int] | None = None,
    n_trials: int = 200,
    n_enrol: int = 1,
    seed: int = 0,
) -> dict:
    """Closed-set ID: enrol `n_enrol` clips/person, probe the rest, gallery size N.

    Rank-1 chance is 1/N. Speakers need at least n_enrol+1 clips.
    """
    embeddings = _l2(embeddings)
    speaker_ids = np.asarray(speaker_ids)
    by_spk = _clips_by_speaker(speaker_ids)
    usable = sorted(spk for spk, idx in by_spk.items() if len(idx) >= n_enrol + 1)
    if len(usable) < 2:
        raise ValueError("need at least two speakers with enrolment+probe clips")
    max_n = len(usable)
    if gallery_sizes is None:
        gallery_sizes = list(range(2, max_n + 1))
    gallery_sizes = [int(n) for n in gallery_sizes if 2 <= int(n) <= max_n]
    rng = np.random.default_rng(seed)
    out: dict[str, dict] = {}
    for n in gallery_sizes:
        micro: list[float] = []
        macro: list[float] = []
        cmc_acc: list[np.ndarray] = []
        for _ in range(n_trials):
            chosen = rng.choice(usable, size=n, replace=False)
            gallery = np.zeros((n, embeddings.shape[1]), dtype=np.float64)
            gallery_spk = np.zeros(n, dtype=np.int32)
            probes: list[np.ndarray] = []
            probe_spk: list[int] = []
            for g, spk in enumerate(chosen):
                idx = by_spk[int(spk)]
                perm = rng.permutation(len(idx))
                enrol_idx = idx[perm[:n_enrol]]
                probe_idx = idx[perm[n_enrol:]]
                gvec = _l2(embeddings[enrol_idx].mean(axis=0, keepdims=True))[0]
                gallery[g] = gvec
                gallery_spk[g] = int(spk)
                p = embeddings[probe_idx]
                probes.append(p)
                probe_spk.extend([int(spk)] * len(probe_idx))
            probe_mat = np.concatenate(probes, axis=0)
            labels = np.asarray(probe_spk, dtype=np.int32)
            sim = probe_mat @ gallery.T
            order = np.argsort(-sim, axis=1)
            ranked = gallery_spk[order]
            hits = ranked[:, 0] == labels
            micro.append(float(hits.mean()))
            # macro: mean rank-1 per enrolled speaker
            speaker_acc = []
            cmc = np.zeros(n, dtype=np.float64)
            for k in range(n):
                cmc[k] = float(np.any(ranked[:, : k + 1] == labels[:, None], axis=1).mean())
            offset = 0
            for spk, n_p in zip(chosen, [len(p) for p in probes]):
                h = hits[offset : offset + n_p]
                speaker_acc.append(float(h.mean()) if n_p else 0.0)
                offset += n_p
            macro.append(float(np.mean(speaker_acc)))
            cmc_acc.append(cmc)
        cmc_mean = np.mean(np.stack(cmc_acc, axis=0), axis=0)
        out[str(n)] = {
            "n": n,
            "chance": 1.0 / n,
            "rank1_micro_mean": float(np.mean(micro)),
            "rank1_micro_std": float(np.std(micro)),
            "rank1_macro_mean": float(np.mean(macro)),
            "rank1_macro_std": float(np.std(macro)),
            "cmc": [float(x) for x in cmc_mean],
            "n_trials": n_trials,
            "n_enrol": n_enrol,
            "n_speakers_available": max_n,
        }
    return out


def _concat_packs(packs: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {
        "embeddings": np.concatenate([p["embeddings"] for p in packs], axis=0),
        "speaker_ids": np.concatenate([p["speaker_ids"] for p in packs], axis=0),
        "content_ids": np.concatenate([p["content_ids"] for p in packs], axis=0),
    }


def embed_e1_splits(
    ckpt: str | Path,
    processed_dir: str | Path,
    splits: tuple[str, ...],
) -> dict[str, np.ndarray]:
    device = _select_device()
    payload = torch.load(ckpt, map_location=device, weights_only=False)
    model = IdentityEncoder(n_joints=int(payload["n_joints"]), embed_dim=int(payload["embed_dim"]))
    model.load_state_dict(payload["model"])
    model.to(device)
    packs = []
    for split in splits:
        index = load_split_index(processed_dir, split)
        print(f"e1 embed {split} clips={len(index.clips)}", flush=True)
        packs.append(embed_split(model, index, device))
    return _concat_packs(packs)


def load_e2_split_embeddings(e2_dir: str | Path, method: str, splits: tuple[str, ...]) -> dict[str, np.ndarray]:
    e2_dir = Path(e2_dir)
    packs = []
    for split in splits:
        path = e2_dir / f"{method}_{split}_emb.npz"
        with np.load(path, allow_pickle=False) as data:
            packs.append(
                {
                    "embeddings": data["embeddings"],
                    "speaker_ids": data["speaker_ids"],
                    "content_ids": data["content_ids"],
                }
            )
    return _concat_packs(packs)


def run_e3(
    *,
    processed_dir: str | Path = DEFAULT_PROCESSED,
    e1_ckpt: str | Path = DEFAULT_RUNS / "e1" / "last.pt",
    e2_dir: str | Path = DEFAULT_RUNS / "e2",
    out_dir: str | Path = DEFAULT_RUNS / "e3",
    pools: dict[str, tuple[str, ...]] | None = None,
    n_trials: int = 200,
    n_enrol: int = 1,
    seed: int = 0,
) -> dict:
    """Identify among N enrolled people (1 clip each). Pools are identity-disjoint from train."""
    if pools is None:
        pools = {
            "test": ("test",),
            "eval8": ("val", "test"),
        }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {
        "protocol": (
            "Enrol n_enrol clip(s) per person, probe remaining clips of those people. "
            "Closed-set rank-1 vs gallery size N. Chance = 1/N. "
            "test pool = 4 held-out speakers; eval8 = val+test (8 speakers, still unseen in E1 training)."
        ),
        "n_enrol": n_enrol,
        "n_trials": n_trials,
        "methods": {},
    }

    methods: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    needed_splits = tuple(dict.fromkeys(s for splits in pools.values() for s in splits))
    e1_splits = {}
    for split in needed_splits:
        e1_splits[split] = embed_e1_splits(e1_ckpt, processed_dir, (split,))
    methods["e1"] = {
        pool_name: _concat_packs([e1_splits[s] for s in splits]) for pool_name, splits in pools.items()
    }

    e2_dir = Path(e2_dir)
    if e2_dir.is_dir():
        for method in ("emage", "pose6d_mean"):
            try:
                methods[method] = {
                    pool_name: load_e2_split_embeddings(e2_dir, method, splits)
                    for pool_name, splits in pools.items()
                }
            except FileNotFoundError:
                print(f"skip {method}: embeddings missing in {e2_dir}", flush=True)

    for method, pool_map in methods.items():
        summary["methods"][method] = {}
        for pool_name, packed in pool_map.items():
            curve = enrolment_vs_n(
                packed["embeddings"],
                packed["speaker_ids"],
                n_trials=n_trials,
                n_enrol=n_enrol,
                seed=seed,
            )
            summary["methods"][method][pool_name] = curve
            bits = [
                f"N={row['n']} rank1={row['rank1_macro_mean']:.3f} (chance={row['chance']:.3f})"
                for row in curve.values()
            ]
            print(f"{method} {pool_name}: " + " | ".join(bits), flush=True)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
