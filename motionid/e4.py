"""Experiment E4: frozen E1 on real vs generated motion + domain probe.

Generated clips are EMAGE audio-to-motion outputs in BEAT SMPL-X npz format.
We do not train on generated data.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from motionid.beat2 import DEFAULT_PROCESSED, load_beat2_npz
from motionid.canonicalize import CanonicalizeConfig, canonicalize
from motionid.data import ClipWindows, SplitIndex, load_split_index
from motionid.e1 import DEFAULT_RUNS, _select_device, embed_split
from motionid.encoder import IdentityEncoder
from motionid.metrics import verify_embeddings, verify_from_trials
from motionid.pipeline import PipelineConfig
from motionid.smplx_fk import load_smplx_neutral
from motionid.windows import window_sequence

DEFAULT_GEN_DIR = Path("/mnt/disk1/vaishnavi/motionid/generated/emage")


def generated_stem(path: str | Path) -> str:
    stem = Path(path).stem
    if stem.endswith("_output"):
        stem = stem[: -len("_output")]
    return stem


def list_generated_npz(gen_dir: str | Path) -> list[Path]:
    gen_dir = Path(gen_dir)
    files = sorted(gen_dir.glob("*_output.npz")) + sorted(gen_dir.glob("*.npz"))
    # de-dupe while preferring *_output.npz names
    seen: set[str] = set()
    out: list[Path] = []
    for path in files:
        stem = generated_stem(path)
        if stem in seen:
            continue
        seen.add(stem)
        out.append(path)
    return out


def process_generated_clip(path: str | Path, smplx, pipeline: PipelineConfig) -> np.ndarray:
    packed = load_beat2_npz(path)
    betas = np.zeros_like(packed["betas"])  # same mean-body pipeline as real clips (beat2.fk_clip default)
    joints = smplx.joints(packed["poses"], packed["trans"], betas, n_joints=pipeline.canonicalize.n_joints)
    return window_sequence(canonicalize(joints, pipeline.canonicalize), pipeline.windows)


def load_generated_index(
    gen_dir: str | Path,
    processed_dir: str | Path,
    split: str,
) -> SplitIndex:
    """Match generated npz to the identity-disjoint manifest by clip stem."""
    processed_dir = Path(processed_dir)
    manifest = json.loads((processed_dir / "manifest.json").read_text())
    by_stem = {c["stem"]: c for c in manifest["clips"] if c["split"] == split}
    clips: list[ClipWindows] = []
    smplx = load_smplx_neutral()
    pipeline = PipelineConfig(canonicalize=CanonicalizeConfig(n_joints=22))
    missing = 0
    empty = 0
    for path in list_generated_npz(gen_dir):
        stem = generated_stem(path)
        rec = by_stem.get(stem)
        if rec is None:
            missing += 1
            continue
        windows = process_generated_clip(path, smplx, pipeline)
        if windows.shape[0] == 0:
            empty += 1
            continue
        clips.append(
            ClipWindows(
                joints=np.asarray(windows, dtype=np.float32),
                speaker_id=int(rec["speaker_id"]),
                content_id=int(rec["content_id"]),
                stem=stem,
                split=split,
            )
        )
    if not clips:
        raise FileNotFoundError(
            f"no generated clips matched split={split} in {gen_dir} "
            f"(unmatched={missing} empty={empty})"
        )
    print(f"generated {split}: kept={len(clips)} unmatched={missing} empty={empty}", flush=True)
    return SplitIndex(clips=clips)


def _load_e1(ckpt: str | Path, device: torch.device) -> IdentityEncoder:
    payload = torch.load(ckpt, map_location=device, weights_only=False)
    model = IdentityEncoder(n_joints=int(payload["n_joints"]), embed_dim=int(payload["embed_dim"]))
    model.load_state_dict(payload["model"])
    model.to(device)
    model.eval()
    return model


def _l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.clip(n, 1e-8, None)


def cross_channel_trials(
    emb_a: np.ndarray,
    spk_a: np.ndarray,
    content_a: np.ndarray,
    emb_b: np.ndarray,
    spk_b: np.ndarray,
    content_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Pairs across two channels. Skip same-content so we do not score the same sentence."""
    emb_a = _l2(emb_a)
    emb_b = _l2(emb_b)
    labels: list[int] = []
    scores: list[float] = []
    for i in range(len(emb_a)):
        for j in range(len(emb_b)):
            if content_a[i] == content_b[j]:
                continue
            labels.append(int(spk_a[i] == spk_b[j]))
            scores.append(float(np.dot(emb_a[i], emb_b[j])))
    return np.asarray(labels, dtype=np.int32), np.asarray(scores, dtype=np.float64)


def domain_probe_auc(
    emb_real: np.ndarray,
    emb_gen: np.ndarray,
    speaker_real: np.ndarray,
    speaker_gen: np.ndarray,
    *,
    seed: int = 0,
) -> dict:
    """Linear probe: real vs generated from frozen embeddings. Target is ~0.5."""
    x = np.concatenate([_l2(emb_real), _l2(emb_gen)], axis=0)
    y = np.concatenate(
        [np.zeros(len(emb_real), dtype=np.int32), np.ones(len(emb_gen), dtype=np.int32)]
    )
    groups = np.concatenate([speaker_real, speaker_gen])
    clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("logreg", LogisticRegression(max_iter=2000, random_state=seed)),
        ]
    )
    n_groups = int(len(np.unique(groups)))
    scores = np.zeros(len(y), dtype=np.float64)
    if n_groups >= 3:
        splitter = GroupKFold(n_splits=min(4, n_groups))
        for train_idx, test_idx in splitter.split(x, y, groups):
            clf.fit(x[train_idx], y[train_idx])
            scores[test_idx] = clf.predict_proba(x[test_idx])[:, 1]
        grouped_auc = float(roc_auc_score(y, scores))
    else:
        grouped_auc = float("nan")
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.3, random_state=seed)
        train_idx, test_idx = next(splitter.split(x, y))
        clf.fit(x[train_idx], y[train_idx])
        scores[test_idx] = clf.predict_proba(x[test_idx])[:, 1]
    pooled = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("logreg", LogisticRegression(max_iter=2000, random_state=seed)),
        ]
    )
    # in-sample pooled fit is optimistic; prefer grouped CV when possible
    pooled.fit(x, y)
    pooled_auc = float(roc_auc_score(y, pooled.predict_proba(x)[:, 1]))
    return {
        "auc_grouped_cv": grouped_auc,
        "auc_in_sample": pooled_auc,
        "n_real": int(len(emb_real)),
        "n_gen": int(len(emb_gen)),
        "target": 0.5,
    }


def _pack_to_verify(packed: dict[str, np.ndarray], bootstrap: int, seed: int) -> dict:
    result = verify_embeddings(
        packed["embeddings"], packed["speaker_ids"], packed["content_ids"], bootstrap=bootstrap, seed=seed
    )
    return result.as_dict()


def run_e4(
    *,
    processed_dir: str | Path = DEFAULT_PROCESSED,
    gen_dir: str | Path = DEFAULT_GEN_DIR / "npz",
    e1_ckpt: str | Path = DEFAULT_RUNS / "e1" / "last.pt",
    out_dir: str | Path = DEFAULT_RUNS / "e4",
    split: str = "test",
    bootstrap: int = 200,
    seed: int = 0,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = _select_device()
    model = _load_e1(e1_ckpt, device)
    real_index = load_split_index(processed_dir, split)
    gen_index = load_generated_index(gen_dir, processed_dir, split)
    print(f"embedding real clips={len(real_index.clips)} gen clips={len(gen_index.clips)} on {device}", flush=True)
    real = embed_split(model, real_index, device)
    gen = embed_split(model, gen_index, device)

    labels, scores = cross_channel_trials(
        real["embeddings"],
        real["speaker_ids"],
        real["content_ids"],
        gen["embeddings"],
        gen["speaker_ids"],
        gen["content_ids"],
    )
    cross = verify_from_trials(labels, scores)
    domain = domain_probe_auc(
        real["embeddings"],
        gen["embeddings"],
        real["speaker_ids"],
        gen["speaker_ids"],
        seed=seed,
    )
    summary = {
        "split": split,
        "generator": "EMAGE audio-to-motion (H-Liu1997/emage_audio), eval only",
        "n_real_clips": int(len(real_index.clips)),
        "n_gen_clips": int(len(gen_index.clips)),
        "real_real": _pack_to_verify(real, bootstrap, seed),
        "gen_gen": _pack_to_verify(gen, bootstrap, seed),
        "real_gen": cross.as_dict(),
        "domain_probe": domain,
        "note": (
            "real_gen skips same-content pairs. Domain probe should sit near 0.5 if the "
            "encoder is not a real-vs-fake detector. EMAGE inference uses a default speaker id "
            "(not the BEAT speaker), so generated motion is audio-driven, not identity-conditioned."
        ),
    }
    np.savez_compressed(
        out_dir / f"{split}_embeddings.npz",
        real_emb=real["embeddings"],
        real_spk=real["speaker_ids"],
        real_content=real["content_ids"],
        gen_emb=gen["embeddings"],
        gen_spk=gen["speaker_ids"],
        gen_content=gen["content_ids"],
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"real-real eer={summary['real_real']['eer']:.4f} auc={summary['real_real']['auc']:.4f}",
        flush=True,
    )
    print(f"gen-gen   eer={summary['gen_gen']['eer']:.4f} auc={summary['gen_gen']['auc']:.4f}", flush=True)
    print(f"real-gen  eer={cross.eer:.4f} auc={cross.auc:.4f}", flush=True)
    print(
        f"domain    grouped_cv={domain['auc_grouped_cv']:.4f} in_sample={domain['auc_in_sample']:.4f} (target 0.5)",
        flush=True,
    )
    return summary
