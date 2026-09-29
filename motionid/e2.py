"""Experiment E2: frozen motion-style embeddings as identity verifiers.

EMAGE's FGD encoder (VAESKConv / AESKConv_240_100) is on this machine.
ZeroEGGS and PersonaGest checkpoints were not found on disk.
A mean-pooled 6D pose vector is included as a no-network control.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

from motionid.beat2 import DEFAULT_PROCESSED, load_beat2_npz
from motionid.e1 import DEFAULT_RUNS
from motionid.metrics import VerifyResult, verify_embeddings
from motionid.rot6d import axis_angle_poses_to_6d

DEFAULT_EMAGE_ROOT = Path("/mnt/disk1/sai/GestureSyn/emage_evaltools")
GESTURESYN_ROOT = Path("/mnt/disk1/sai/GestureSyn")
EMAGE_BLOCK = 32
SKIPPED_MODELS = ("ZeroEGGS", "PersonaGest")


class _EmageArgs:
    vae_length = 240
    vae_test_dim = 330
    vae_test_len = 32
    vae_layer = 4
    vae_test_stride = 20
    vae_grow = [1, 1, 2, 1]
    variational = False


def _ensure_emage_path() -> None:
    root = str(GESTURESYN_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def load_emage_encoder(emage_root: str | Path = DEFAULT_EMAGE_ROOT, device: torch.device | None = None):
    _ensure_emage_path()
    from emage_evaltools.motion_encoder import VAESKConv

    emage_root = Path(emage_root)
    ckpt = emage_root / "AESKConv_240_100.bin"
    if not ckpt.is_file():
        raise FileNotFoundError(f"EMAGE FGD weights missing: {ckpt}")
    model = VAESKConv(_EmageArgs(), model_save_path=str(emage_root) + "/")
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    state = {k.replace("module.", ""): v for k, v in blob["model_state"].items()}
    model.load_state_dict(state)
    model.eval()
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return model.to(device), device


def _trim_or_pad_block(feat: np.ndarray, block: int = EMAGE_BLOCK) -> np.ndarray:
    t = feat.shape[0]
    if t >= block:
        drop = t % block
        return feat if drop == 0 else feat[: t - drop]
    pad = np.repeat(feat[-1:], block - t, axis=0)
    return np.concatenate([feat, pad], axis=0)


@torch.no_grad()
def emage_embed_poses(model, poses: np.ndarray, device: torch.device) -> np.ndarray:
    sixd = axis_angle_poses_to_6d(poses)
    sixd = _trim_or_pad_block(sixd)
    x = torch.from_numpy(np.ascontiguousarray(sixd[None])).to(device)
    latent = model.map2latent(x)
    vec = latent.mean(dim=1).squeeze(0)
    vec = torch.nn.functional.normalize(vec, dim=-1)
    return vec.detach().cpu().numpy()


def pose6d_mean_embed(poses: np.ndarray) -> np.ndarray:
    sixd = axis_angle_poses_to_6d(poses)
    vec = sixd.mean(axis=0)
    n = np.linalg.norm(vec)
    return (vec / n).astype(np.float32) if n > 1e-8 else vec.astype(np.float32)


def embed_manifest_split(
    *,
    processed_dir: str | Path,
    split: str | None,
    method: str,
    model=None,
    device: torch.device | None = None,
) -> dict[str, np.ndarray]:
    processed_dir = Path(processed_dir)
    manifest = json.loads((processed_dir / "manifest.json").read_text())
    recs = [c for c in manifest["clips"] if split is None or c["split"] == split]
    if not recs:
        raise ValueError(f"no clips in split {split}")
    embs: list[np.ndarray] = []
    speakers: list[int] = []
    contents: list[int] = []
    for i, rec in enumerate(recs):
        packed = load_beat2_npz(rec["path"])
        if method == "emage":
            if model is None:
                raise ValueError("emage method needs a loaded encoder")
            embs.append(emage_embed_poses(model, packed["poses"], device))
        elif method == "pose6d_mean":
            embs.append(pose6d_mean_embed(packed["poses"]))
        else:
            raise ValueError(f"unknown method {method}")
        speakers.append(int(rec["speaker_id"]))
        contents.append(int(rec["content_id"]))
        if (i + 1) % 50 == 0 or i + 1 == len(recs):
            print(f"{method} {split} {i + 1}/{len(recs)}", flush=True)
    stacked = np.stack(embs, axis=0)
    norms = np.linalg.norm(stacked, axis=-1, keepdims=True)
    stacked = stacked / np.clip(norms, 1e-8, None)
    return {
        "embeddings": stacked.astype(np.float32),
        "speaker_ids": np.asarray(speakers, dtype=np.int32),
        "content_ids": np.asarray(contents, dtype=np.int32),
        "stems": np.asarray([c["stem"] for c in recs]),
    }


def run_e2(
    *,
    processed_dir: str | Path = DEFAULT_PROCESSED,
    out_dir: str | Path = DEFAULT_RUNS / "e2",
    emage_root: str | Path = DEFAULT_EMAGE_ROOT,
    splits: tuple[str, ...] = ("val", "test"),
    methods: tuple[str, ...] = ("emage", "pose6d_mean"),
    bootstrap: int = 200,
    seed: int = 0,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, device = (None, None)
    if "emage" in methods:
        model, device = load_emage_encoder(emage_root)
        print(f"loaded EMAGE FGD encoder on {device}", flush=True)

    summary: dict = {
        "skipped_models": list(SKIPPED_MODELS),
        "note": (
            "ZeroEGGS and PersonaGest weights were not on this machine. "
            "EMAGE uses the frozen FGD VAESKConv (AESKConv_240_100). "
            "pose6d_mean is mean-pooled 6D SMPL-X pose (no network)."
        ),
        "splits": {},
    }
    for split in splits:
        summary["splits"][split] = {}
        for method in methods:
            packed = embed_manifest_split(
                processed_dir=processed_dir,
                split=split,
                method=method,
                model=model,
                device=device,
            )
            np.savez_compressed(
                out_dir / f"{method}_{split}_emb.npz",
                embeddings=packed["embeddings"],
                speaker_ids=packed["speaker_ids"],
                content_ids=packed["content_ids"],
                stems=packed["stems"],
            )
            result = verify_embeddings(
                packed["embeddings"],
                packed["speaker_ids"],
                packed["content_ids"],
                bootstrap=bootstrap,
                seed=seed,
            )
            summary["splits"][split][method] = result.as_dict()
            print(
                f"{method} {split}: auc={result.auc:.4f} eer={result.eer:.4f} "
                f"boot={result.eer_mean:.4f}±{result.eer_std:.4f} "
                f"pos={result.n_positive} neg={result.n_negative}",
                flush=True,
            )
    e1_test = Path(DEFAULT_RUNS) / "e1" / "test.json"
    e1_val = Path(DEFAULT_RUNS) / "e1" / "val.json"
    summary["e1"] = {}
    for name, path in (("val", e1_val), ("test", e1_test)):
        if path.is_file():
            summary["e1"][name] = json.loads(path.read_text())
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
