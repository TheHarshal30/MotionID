"""Experiment E1: train/eval an ST-GCN identity verifier on canonical BEAT2 windows."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

from motionid.beat2 import DEFAULT_PROCESSED
from motionid.ablate import apply_input_mode
from motionid.augment import AugmentConfig, augment_windows
from motionid.data import SplitIndex, load_split_index, sample_contrastive_batch
from motionid.encoder import build_encoder, load_encoder_from_payload, IdentityEncoder, infonce_paired
from motionid.metrics import VerifyResult, verify_embeddings

DEFAULT_RUNS = Path(os.environ.get("MOTIONID_RUNS", "/mnt/disk1/vaishnavi/motionid/runs"))


@torch.no_grad()
def embed_split(
    model: IdentityEncoder,
    index: SplitIndex,
    device: torch.device,
    batch_size: int = 64,
    *,
    input_mode: str = "full",
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Clip embedding = L2-normalized mean of window embeddings. ``input_mode`` ablates inputs (step 3)."""
    model.eval()
    rng = np.random.default_rng(seed)  # deterministic frame shuffles at eval
    clip_embs: list[np.ndarray] = []
    speakers: list[int] = []
    contents: list[int] = []
    for clip in index.clips:
        joints = clip.joints
        parts: list[torch.Tensor] = []
        for start in range(0, joints.shape[0], batch_size):
            chunk = apply_input_mode(joints[start : start + batch_size], input_mode, rng)
            chunk = torch.as_tensor(np.ascontiguousarray(chunk), device=device)
            parts.append(model(chunk).cpu())
        mean = torch.cat(parts, dim=0).mean(dim=0)
        mean = torch.nn.functional.normalize(mean, dim=0)
        clip_embs.append(mean.numpy())
        speakers.append(clip.speaker_id)
        contents.append(clip.content_id)
    return {
        "embeddings": np.stack(clip_embs, axis=0),
        "speaker_ids": np.asarray(speakers, dtype=np.int32),
        "content_ids": np.asarray(contents, dtype=np.int32),
    }


def evaluate_split(
    model: IdentityEncoder,
    index: SplitIndex,
    device: torch.device,
    *,
    bootstrap: int = 200,
    seed: int = 0,
    input_mode: str = "full",
) -> VerifyResult:
    packed = embed_split(model, index, device, input_mode=input_mode, seed=seed)
    return verify_embeddings(
        packed["embeddings"],
        packed["speaker_ids"],
        packed["content_ids"],
        bootstrap=bootstrap,
        seed=seed,
    )


def _select_device() -> torch.device:
    """CUDA if available; otherwise fail fast. Never fall back to CPU silently: on a shared
    server that would turn every job into a many-core CPU job.
    Set MOTIONID_ALLOW_CPU=1 to opt in (threads capped by MOTIONID_CPU_THREADS, default 4)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if os.environ.get("MOTIONID_ALLOW_CPU") == "1":
        torch.set_num_threads(int(os.environ.get("MOTIONID_CPU_THREADS", "4")))
        return torch.device("cpu")
    raise RuntimeError("CUDA is not available; refusing to run on CPU (set MOTIONID_ALLOW_CPU=1 to override)")


def train_e1(
    *,
    processed_dir: str | Path = DEFAULT_PROCESSED,
    out_dir: str | Path = DEFAULT_RUNS / "e1",
    **kwargs,
) -> dict:
    train_index = load_split_index(Path(processed_dir), "train")
    val_index = load_split_index(Path(processed_dir), "val")
    return fit_e1(train_index, val_index, out_dir=out_dir, **kwargs)


def fit_e1(
    train_index: SplitIndex,
    val_index: SplitIndex,
    *,
    out_dir: str | Path,
    embed_dim: int = 128,
    epochs: int = 20,
    steps_per_epoch: int = 200,
    n_speakers: int = 16,
    lr: float = 3e-4,
    temperature: float = 0.07,
    seed: int = 0,
    bootstrap: int = 100,
    weight_decay: float = 1e-4,
    dropout: float = 0.1,
    augment: AugmentConfig | None = None,
    log_index: SplitIndex | None = None,
    input_mode: str = "full",
    arch: str = "stgcn",
) -> dict:
    """log_index (e.g. the test fold) is only scored and logged each epoch, never used to pick the checkpoint."""
    augment = augment or AugmentConfig()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = _select_device()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    print(f"train clips={len(train_index.clips)} val clips={len(val_index.clips)} device={device}", flush=True)
    n_speakers = min(n_speakers, len(train_index.pairable_speakers))
    n_joints = train_index.clips[0].joints.shape[2]

    model = build_encoder(arch, n_joints=n_joints, embed_dim=embed_dim, dropout=dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    history: list[dict] = []
    best_eer = 1.0
    best_path = out_dir / "best.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        losses: list[float] = []
        for _ in range(steps_per_epoch):
            batch = sample_contrastive_batch(train_index, n_speakers=n_speakers, rng=rng)
            x_a = apply_input_mode(augment_windows(batch["x_a"], rng, augment), input_mode, rng)
            x_b = apply_input_mode(augment_windows(batch["x_b"], rng, augment), input_mode, rng)
            x_a = torch.as_tensor(np.ascontiguousarray(x_a), device=device)
            x_b = torch.as_tensor(np.ascontiguousarray(x_b), device=device)
            z_a = model(x_a)
            z_b = model(x_b)
            loss = infonce_paired(z_a, z_b, temperature=temperature)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
        val = evaluate_split(model, val_index, device, bootstrap=bootstrap, seed=seed, input_mode=input_mode)
        row = {
            "epoch": epoch,
            "loss": float(np.mean(losses)),
            "val_eer": val.eer,
            "val_auc": val.auc,
            "val_eer_mean": val.eer_mean,
            "val_eer_std": val.eer_std,
        }
        if log_index is not None:
            row["log_eer"] = evaluate_split(model, log_index, device, bootstrap=0, seed=seed, input_mode=input_mode).eer
        history.append(row)
        print(
            f"epoch {epoch:03d} loss={row['loss']:.4f} val_eer={val.eer:.4f} "
            f"val_auc={val.auc:.4f} boot_eer={val.eer_mean:.4f}±{val.eer_std:.4f}",
            flush=True,
        )
        ckpt = {
            "epoch": epoch,
            "model": model.state_dict(),
            "embed_dim": embed_dim,
            "n_joints": n_joints,
            "input_mode": input_mode,
            "arch": arch,
            "val": val.as_dict(),
        }
        torch.save(ckpt, out_dir / "last.pt")
        if val.eer < best_eer:
            best_eer = val.eer
            torch.save(ckpt, best_path)

    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    return {"best_eer": best_eer, "out_dir": str(out_dir), "history": history, "device": str(device)}


def eval_e1(
    *,
    ckpt: str | Path,
    processed_dir: str | Path = DEFAULT_PROCESSED,
    split: str = "test",
    bootstrap: int = 200,
    seed: int = 0,
) -> VerifyResult:
    device = _select_device()
    payload = torch.load(ckpt, map_location=device, weights_only=False)
    model = load_encoder_from_payload(payload)
    model.to(device)
    index = load_split_index(processed_dir, split)
    mode = str(payload.get("input_mode", "full"))
    return evaluate_split(model, index, device, bootstrap=bootstrap, seed=seed, input_mode=mode)
