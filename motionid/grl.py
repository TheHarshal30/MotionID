"""Step 3 -- E4 follow-up: whose identity does EMAGE motion carry, and a domain-adversarial E1.

The released EMAGE checkpoint (H-Liu1997/emage_audio) has ``speaker_dims = 1`` and PantoMatrix lists
it as trained on BEAT2 English **speaker 2 (scott)** only, so it cannot be conditioned on the true
speaker. ``whose_identity`` measures whose identity generated motion actually carries.

``fit_e1_grl`` = E1 (InfoNCE on real same-speaker / different-clip pairs) plus a real-vs-generated
domain head behind a gradient-reversal layer (DANN). Generated motion of TRAIN speakers only is used,
and only for the domain loss (its identity label is the generator's, not the audio speaker's).
``e4_kfold`` evaluates any k-fold run dir per fold: real-real, gen-gen, real-gen, domain AUC.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from motionid.ablate import apply_input_mode
from motionid.data import SplitIndex, sample_contrastive_batch
from motionid.e1 import _select_device, embed_split
from motionid.e4 import cross_channel_trials, domain_probe_auc, load_generated_index
from motionid.encoder import IdentityEncoder, infonce_paired
from motionid.metrics import verify_embeddings, verify_from_trials

SPLITS = ("train", "val", "test")


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lam * grad, None


def grad_reverse(x: torch.Tensor, lam: float) -> torch.Tensor:
    return _GradReverse.apply(x, lam)


def dann_lambda(progress: float, lambda_max: float) -> float:
    """Ganin & Lempitsky schedule: 0 -> lambda_max as training progresses."""
    return float(lambda_max * (2.0 / (1.0 + np.exp(-10.0 * progress)) - 1.0))


def load_generated_all(gen_dir: str | Path, processed_dir: str | Path) -> SplitIndex:
    clips = []
    for s in SPLITS:
        try:
            clips.extend(load_generated_index(gen_dir, processed_dir, s).clips)
        except FileNotFoundError:
            print(f"no generated clips for split={s}", flush=True)
    if not clips:
        raise FileNotFoundError(f"no generated clips in {gen_dir}")
    return SplitIndex(clips=clips)


def _subset(index: SplitIndex, speakers) -> SplitIndex:
    keep = set(int(s) for s in speakers)
    return SplitIndex(clips=[c for c in index.clips if c.speaker_id in keep])


def _sample_clip_windows(index: SplitIndex, n_clips: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """(n_clips * k, T, J, 3): k windows from each of n_clips random clips (for clip-level domain samples)."""
    out = []
    for c in rng.integers(0, len(index.clips), size=n_clips):
        j = index.clips[int(c)].joints
        out.extend(j[int(i)] for i in rng.integers(0, j.shape[0], size=k))
    return np.stack(out, axis=0)


def _sample_windows(index: SplitIndex, n: int, rng: np.random.Generator) -> np.ndarray:
    ci = rng.integers(0, len(index.clips), size=n)
    out = []
    for c in ci:
        j = index.clips[int(c)].joints
        out.append(j[int(rng.integers(0, j.shape[0]))])
    return np.stack(out, axis=0)


def fit_e1_grl(
    train_real: SplitIndex,
    train_gen: SplitIndex,
    *,
    out_dir: str | Path,
    embed_dim: int = 128,
    epochs: int = 20,
    steps_per_epoch: int = 200,
    n_speakers: int = 16,
    lr: float = 3e-4,
    temperature: float = 0.07,
    weight_decay: float = 1e-4,
    dropout: float = 0.1,
    lambda_max: float = 1.0,
    domain_batch: int = 32,
    seed: int = 0,
    device: torch.device | None = None,
    clip_windows: int = 1,
    head_hidden: int = 64,
    head_lr_mult: float = 1.0,
) -> dict:
    """clip_windows=1, default head: original window-level DANN (unbalanced: n_speakers real vs domain_batch gen).

    clip_windows>1 ("v2"): balanced batches of domain_batch real and domain_batch generated *clip* samples,
    each the L2-normalized mean of clip_windows windows from one clip, matching how E1 is evaluated
    (clip embedding = mean of window embeddings). Wider head (head_hidden, 2 layers) with head_lr_mult x lr.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = device or _select_device()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    n_joints = train_real.clips[0].joints.shape[2]
    n_speakers = min(n_speakers, len(train_real.pairable_speakers))
    model = IdentityEncoder(n_joints=n_joints, embed_dim=embed_dim, dropout=dropout).to(device)
    v2 = clip_windows > 1
    if v2:
        head = nn.Sequential(nn.Linear(embed_dim, head_hidden), nn.ReLU(), nn.Linear(head_hidden, head_hidden),
                             nn.ReLU(), nn.Linear(head_hidden, 1)).to(device)
    else:
        head = nn.Sequential(nn.Linear(embed_dim, head_hidden), nn.ReLU(), nn.Linear(head_hidden, 1)).to(device)
    opt = torch.optim.AdamW([{"params": model.parameters(), "lr": lr},
                             {"params": head.parameters(), "lr": lr * head_lr_mult}], lr=lr, weight_decay=weight_decay)
    bce = nn.BCEWithLogitsLoss()
    total = epochs * steps_per_epoch
    history = []
    step = 0
    for epoch in range(1, epochs + 1):
        model.train()
        head.train()
        l_id, l_dom, acc = [], [], []
        for _ in range(steps_per_epoch):
            lam = dann_lambda(step / max(total - 1, 1), lambda_max)
            batch = sample_contrastive_batch(train_real, n_speakers=n_speakers, rng=rng)
            x_a = torch.as_tensor(batch["x_a"], device=device)
            x_b = torch.as_tensor(batch["x_b"], device=device)
            n = x_a.shape[0]
            if v2:
                x_r = torch.as_tensor(_sample_clip_windows(train_real, domain_batch, clip_windows, rng), device=device)
                x_g = torch.as_tensor(_sample_clip_windows(train_gen, domain_batch, clip_windows, rng), device=device)
                z = model(torch.cat([x_a, x_b, x_r, x_g], dim=0))
                z_a, z_b = z[:n], z[n : 2 * n]
                zr = z[2 * n : 2 * n + x_r.shape[0]].reshape(domain_batch, clip_windows, -1).mean(1)
                zg = z[2 * n + x_r.shape[0] :].reshape(domain_batch, clip_windows, -1).mean(1)
                z_dom = torch.nn.functional.normalize(torch.cat([zr, zg], dim=0), dim=-1)
                y_dom = torch.cat([torch.zeros(domain_batch, device=device), torch.ones(domain_batch, device=device)])
            else:
                x_g = torch.as_tensor(_sample_windows(train_gen, domain_batch, rng), device=device)
                z = model(torch.cat([x_a, x_b, x_g], dim=0))
                z_a, z_b, z_g = z[:n], z[n : 2 * n], z[2 * n :]
                z_dom = torch.cat([z_a, z_g], dim=0)
                y_dom = torch.cat([torch.zeros(n, device=device), torch.ones(z_g.shape[0], device=device)])
            loss_id = infonce_paired(z_a, z_b, temperature=temperature)
            logits = head(grad_reverse(z_dom, lam)).squeeze(-1)
            loss_dom = bce(logits, y_dom)
            loss = loss_id + loss_dom
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), 1.0)
            opt.step()
            l_id.append(float(loss_id.item()))
            l_dom.append(float(loss_dom.item()))
            acc.append(float(((logits > 0).float() == y_dom).float().mean().item()))
            step += 1
        row = {"epoch": epoch, "loss_id": float(np.mean(l_id)), "loss_domain": float(np.mean(l_dom)),
               "domain_head_acc": float(np.mean(acc)), "lambda": lam}
        history.append(row)
        print(f"epoch {epoch:03d} id={row['loss_id']:.4f} dom={row['loss_domain']:.4f} head_acc={row['domain_head_acc']:.3f} lam={lam:.3f}", flush=True)
    ckpt = {"epoch": epochs, "model": model.state_dict(), "embed_dim": embed_dim, "n_joints": n_joints,
            "input_mode": "full", "grl": {"lambda_max": lambda_max, "domain_batch": domain_batch,
                                          "clip_windows": clip_windows, "head_hidden": head_hidden, "head_lr_mult": head_lr_mult}}
    torch.save(ckpt, out_dir / "last.pt")
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    return {"history": history, "out_dir": str(out_dir)}


def _load_model(ckpt: Path, device: torch.device) -> tuple[IdentityEncoder, str]:
    payload = torch.load(ckpt, map_location=device, weights_only=False)
    model = IdentityEncoder(n_joints=int(payload["n_joints"]), embed_dim=int(payload["embed_dim"]))
    model.load_state_dict(payload["model"])
    return model.to(device).eval(), str(payload.get("input_mode", "full"))


def e4_eval(model: IdentityEncoder, real: SplitIndex, gen: SplitIndex, device: torch.device, *,
            input_mode: str = "full", seed: int = 0) -> dict:
    r = embed_split(model, real, device, input_mode=input_mode, seed=seed)
    g = embed_split(model, gen, device, input_mode=input_mode, seed=seed)
    labels, scores = cross_channel_trials(r["embeddings"], r["speaker_ids"], r["content_ids"],
                                          g["embeddings"], g["speaker_ids"], g["content_ids"])
    cross = verify_from_trials(labels, scores)
    dom = domain_probe_auc(r["embeddings"], g["embeddings"], r["speaker_ids"], g["speaker_ids"], seed=seed)
    rr = verify_embeddings(r["embeddings"], r["speaker_ids"], r["content_ids"], bootstrap=0)
    gg = verify_embeddings(g["embeddings"], g["speaker_ids"], g["content_ids"], bootstrap=0)
    return {"real_real": {"eer": rr.eer, "auc": rr.auc}, "gen_gen": {"eer": gg.eer, "auc": gg.auc},
            "real_gen": {"eer": cross.eer, "auc": cross.auc}, "domain_auc": dom["auc_grouped_cv"],
            "n_real": len(real.clips), "n_gen": len(gen.clips)}


def _agg(rows: list[dict]) -> dict:
    out = {}
    for key in ("real_real", "gen_gen", "real_gen"):
        for m in ("eer", "auc"):
            v = np.asarray([r[key][m] for r in rows])
            out[f"{key}_{m}"] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)), "folds": v.tolist()}
    v = np.asarray([r["domain_auc"] for r in rows])
    out["domain_auc"] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)), "folds": v.tolist()}
    return out


def _folds(processed_dir: Path, k: int, n_val: int, seed: int):
    from motionid.kfold import _load_all, speaker_kfold

    everything = _load_all(processed_dir)
    return everything, speaker_kfold(everything.speaker_ids, k=k, n_val=n_val, seed=seed)


def e4_kfold(*, processed_dir, gen_dir, kfold_dir, out_dir, k: int = 5, n_val: int = 3, seed: int = 0) -> dict:
    """E4 per fold for an existing k-fold run (uses each fold's last.pt; test speakers only)."""
    processed_dir, kfold_dir, out_dir = Path(processed_dir), Path(kfold_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = _select_device()
    everything, folds = _folds(processed_dir, k, n_val, seed)
    gen_all = load_generated_all(gen_dir, processed_dir)
    rows = []
    for i, fold in enumerate(folds):
        model, mode = _load_model(kfold_dir / f"fold{i}" / "last.pt", device)
        res = e4_eval(model, _subset(everything, fold["test"]), _subset(gen_all, fold["test"]), device, input_mode=mode, seed=seed)
        rows.append({"fold": i, **fold, **res})
        print(f"fold {i}: real-real {res['real_real']['eer']:.3f} real-gen auc {res['real_gen']['auc']:.3f} "
              f"gen-gen {res['gen_gen']['eer']:.3f} domain {res['domain_auc']:.3f}", flush=True)
    summary = {"kfold_dir": str(kfold_dir), "gen_dir": str(gen_dir), "folds": rows, "mean_std": _agg(rows)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def run_grl_kfold(*, processed_dir, gen_dir, out_dir, k: int = 5, n_val: int = 3, seed: int = 0, **fit_kwargs) -> dict:
    """Domain-adversarial E1 per fold; generated motion of the fold's TRAIN speakers only."""
    processed_dir, out_dir = Path(processed_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    everything, folds = _folds(processed_dir, k, n_val, seed)
    gen_all = load_generated_all(gen_dir, processed_dir)
    (out_dir / "folds.json").write_text(json.dumps(folds, indent=2))
    for i, fold in enumerate(folds):
        train_gen = _subset(gen_all, fold["train"])
        assert not set(c.speaker_id for c in train_gen.clips) & set(fold["test"])
        print(f"=== fold {i + 1}/{k} test={fold['test']} train_gen_clips={len(train_gen.clips)}", flush=True)
        fit_e1_grl(_subset(everything, fold["train"]), train_gen, out_dir=out_dir / f"fold{i}", seed=seed + i, **fit_kwargs)
    return e4_kfold(processed_dir=processed_dir, gen_dir=gen_dir, kfold_dir=out_dir, out_dir=out_dir / "e4",
                    k=k, n_val=n_val, seed=seed)


def whose_identity(*, processed_dir, gen_dir, ckpt, out_dir, generator_speaker: int = 2) -> dict:
    """For each generated clip: which real speaker's centroid is nearest (E1 embedding space)."""
    processed_dir, out_dir = Path(processed_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = _select_device()
    model, mode = _load_model(Path(ckpt), device)
    from motionid.kfold import _load_all

    real = embed_split(model, _load_all(processed_dir), device, input_mode=mode)
    gen = embed_split(model, load_generated_all(gen_dir, processed_dir), device, input_mode=mode)
    spk = np.unique(real["speaker_ids"])
    cent = np.stack([real["embeddings"][real["speaker_ids"] == s].mean(0) for s in spk])
    cent /= np.linalg.norm(cent, axis=1, keepdims=True)
    sim = gen["embeddings"] @ cent.T  # (n_gen, n_speakers)
    nearest = spk[np.argmax(sim, axis=1)]
    gi = int(np.where(spk == generator_speaker)[0][0])
    own = np.asarray([sim[i, int(np.where(spk == s)[0][0])] for i, s in enumerate(gen["speaker_ids"])])
    not_scott = gen["speaker_ids"] != generator_speaker
    counts = {int(s): int(np.sum(nearest == s)) for s in spk if np.sum(nearest == s) > 0}
    summary = {
        "ckpt": str(ckpt), "n_gen": int(len(nearest)), "n_speakers": int(len(spk)), "chance": 1.0 / len(spk),
        "generator_speaker": generator_speaker,
        "frac_nearest_generator_speaker": float(np.mean(nearest[not_scott] == generator_speaker)),
        "frac_nearest_audio_speaker": float(np.mean(nearest[not_scott] == gen["speaker_ids"][not_scott])),
        "mean_cos_to_generator_speaker": float(sim[not_scott, gi].mean()),
        "mean_cos_to_audio_speaker": float(own[not_scott].mean()),
        "nearest_counts": counts,
        "note": "excludes generated clips whose audio speaker is the generator speaker",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k_: v for k_, v in summary.items() if k_ != "nearest_counts"}, indent=2), flush=True)
    return summary
