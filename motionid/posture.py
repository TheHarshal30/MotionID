"""Round 2 B -- stronger no-network posture baselines with val-only model selection.

Per fold (same speaker k-folds as ``kfold``), every config is fitted on the fold's TRAIN speakers,
scored on its VAL speakers and on its TEST speakers. The per-fold val-selected config is the official
"posture_valsel" result; every fixed config is also reported for transparency.

Features (per window, averaged per clip):
  ms   per-joint mean + std over the window                                (the round-1 LDA baseline)
  cov  low-rank posture covariance: window frames projected on the top-r PCA axes of train-fold
       frames, upper triangle of the r x r covariance                       (fitted per fold)
  dyn  movement statistics: mean |velocity| and velocity std per coordinate (m/s)
Models:
  lda       z-score -> shrinkage LDA -> cosine
  wccn      LDA -> within-class covariance normalisation -> length-norm -> cosine
  plda      LDA -> two-covariance PLDA log-likelihood ratio
  pca_lda   z-score -> PCA(min(100, d)) -> LDA -> cosine
  win_lda   LDA fitted on window-level features (<= 20 windows / clip), windows projected then averaged
"""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from motionid.data import SplitIndex
from motionid.metrics import verify_from_trials

FPS = 30.0
FEATURE_SETS = ("ms", "ms+cov", "ms+dyn", "ms+cov+dyn")
MODELS = ("lda", "wccn", "plda", "pca_lda", "win_lda")


# --------------------------------------------------------------------------- features

def window_ms(w: np.ndarray) -> np.ndarray:
    n = w.shape[0]
    return np.concatenate([w.mean(1).reshape(n, -1), w.std(1).reshape(n, -1)], axis=1)


def window_dyn(w: np.ndarray) -> np.ndarray:
    n = w.shape[0]
    v = np.diff(w, axis=1) * FPS
    return np.concatenate([np.abs(v).mean(1).reshape(n, -1), v.std(1).reshape(n, -1)], axis=1)


def window_cov(w: np.ndarray, basis: np.ndarray) -> np.ndarray:
    n, t = w.shape[:2]
    x = w.reshape(n, t, -1)
    y = (x - x.mean(1, keepdims=True)) @ basis  # (n, t, r)
    c = np.einsum("nti,ntj->nij", y, y) / max(t - 1, 1)
    iu = np.triu_indices(basis.shape[1])
    return c[:, iu[0], iu[1]]


def cov_basis(index: SplitIndex, speakers, r: int = 12, n_frames: int = 20000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    keep = [c for c in index.clips if c.speaker_id in set(speakers)]
    frames = []
    per = max(1, n_frames // len(keep))
    for c in keep:
        f = c.joints.reshape(-1, c.joints.shape[2] * 3)
        frames.append(f[rng.choice(f.shape[0], size=min(per, f.shape[0]), replace=False)])
    f = np.concatenate(frames).astype(np.float64)
    return PCA(n_components=r, random_state=seed).fit(f).components_.T  # (D, r)


def clip_features(index: SplitIndex, basis: np.ndarray | None, *, max_windows: int | None = None, seed: int = 0) -> dict:
    """Per clip: dict of feature blocks averaged over windows, plus window-level blocks (subsampled)."""
    rng = np.random.default_rng(seed)
    out = {"ms": [], "dyn": [], "cov": [], "win": []}
    for c in index.clips:
        w = c.joints.astype(np.float64)
        ms, dyn = window_ms(w), window_dyn(w)
        cov = window_cov(w, basis) if basis is not None else np.zeros((w.shape[0], 0))
        out["ms"].append(ms.mean(0)); out["dyn"].append(dyn.mean(0)); out["cov"].append(cov.mean(0))
        idx = np.arange(w.shape[0]) if max_windows is None or w.shape[0] <= max_windows else rng.choice(w.shape[0], max_windows, replace=False)
        out["win"].append({"ms": ms[idx], "dyn": dyn[idx], "cov": cov[idx]})
    for k in ("ms", "dyn", "cov"):
        out[k] = np.stack(out[k])
    return out


def assemble(feats: dict, fset: str, rows=None) -> np.ndarray:
    blocks = fset.split("+")
    x = np.concatenate([feats[b] for b in blocks], axis=1)
    return x if rows is None else x[rows]


def assemble_windows(feats: dict, fset: str, rows) -> tuple[np.ndarray, np.ndarray]:
    blocks = fset.split("+")
    xs, owner = [], []
    for i in rows:
        w = feats["win"][i]
        xs.append(np.concatenate([w[b] for b in blocks], axis=1))
        owner.append(np.full(xs[-1].shape[0], i))
    return np.concatenate(xs), np.concatenate(owner)


# --------------------------------------------------------------------------- models

class PostureModel:
    def __init__(self, kind: str):
        self.kind = kind

    def fit(self, x: np.ndarray, y: np.ndarray, xw: np.ndarray | None = None, yw: np.ndarray | None = None):
        self.mu = x.mean(0)
        sd = x.std(0)
        self.sd = np.where(sd > 1e-8, sd, 1.0)
        z = self._z(x)
        if self.kind == "pca_lda":
            self.pca = PCA(n_components=min(100, z.shape[1], z.shape[0] - 1), random_state=0).fit(z)
            z = self.pca.transform(z)
        if self.kind == "win_lda":
            zw = self._z(xw)
            self.lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(zw, yw)
            return self
        self.lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(z, y)
        e = self.lda.transform(z)
        if self.kind in ("wccn", "plda"):
            classes = np.unique(y)
            means = np.stack([e[y == c].mean(0) for c in classes])
            within = np.concatenate([e[y == c] - means[i] for i, c in enumerate(classes)])
            W = np.cov(within, rowvar=False) + 1e-6 * np.eye(e.shape[1])
            if self.kind == "wccn":
                self.wccn = np.linalg.cholesky(np.linalg.inv(W))
            else:
                self.m = e.mean(0)
                self.B = np.cov(means, rowvar=False) + 1e-6 * np.eye(e.shape[1])
                self.W = W
        return self

    def _z(self, x):
        return (x - self.mu) / self.sd

    def embed(self, x: np.ndarray, xw: np.ndarray | None = None, owner: np.ndarray | None = None) -> np.ndarray:
        if self.kind == "win_lda":
            ew = self.lda.transform(self._z(xw))
            ew /= np.clip(np.linalg.norm(ew, axis=1, keepdims=True), 1e-8, None)
            rows = np.unique(owner)
            return np.stack([ew[owner == r].mean(0) for r in rows])
        z = self._z(x)
        if self.kind == "pca_lda":
            z = self.pca.transform(z)
        e = self.lda.transform(z)
        if self.kind == "wccn":
            e = e @ self.wccn
        return e

    def score_matrix(self, e: np.ndarray) -> np.ndarray:
        if self.kind != "plda":
            u = e / np.clip(np.linalg.norm(e, axis=1, keepdims=True), 1e-8, None)
            return u @ u.T
        # two-covariance PLDA LLR: same-speaker vs different-speaker hypotheses
        x = e - self.m
        T = self.B + self.W
        d = x.shape[1]
        tot = np.block([[T, self.B], [self.B, T]])
        P = np.linalg.inv(tot)
        Ti = np.linalg.inv(T)
        Q, R = P[:d, :d] - Ti, P[:d, d:]
        q = np.einsum("ij,jk,ik->i", x, Q, x)
        return -0.5 * (q[:, None] + q[None, :]) - x @ R @ x.T


def matrix_trials(S: np.ndarray, spk: np.ndarray, con: np.ndarray, mask_pairs=None) -> tuple[np.ndarray, np.ndarray]:
    """Upper-triangle trials of a score matrix, excluding same-content pairs (as metrics.clip_pair_trials)."""
    iu = np.triu_indices(len(spk), k=1)
    keep = con[iu[0]] != con[iu[1]]
    if mask_pairs is not None:
        keep &= mask_pairs[iu]
    i, j = iu[0][keep], iu[1][keep]
    return (spk[i] == spk[j]).astype(np.int32), S[i, j]


def eer_from_matrix(S, spk, con) -> tuple[float, float]:
    labels, scores = matrix_trials(S, spk, con)
    r = verify_from_trials(labels, scores)
    return float(r.eer), float(r.auc)


# --------------------------------------------------------------------------- k-fold driver

def fit_config(feats, fset, kind, tr_rows, spk):
    xw = yw = None
    if kind == "win_lda":
        xw, ow = assemble_windows(feats, fset, tr_rows)
        yw = spk[ow]
    return PostureModel(kind).fit(assemble(feats, fset, tr_rows), spk[tr_rows], xw, yw)


def embed_rows(model, feats, fset, rows):
    if model.kind == "win_lda":
        xw, ow = assemble_windows(feats, fset, rows)
        return model.embed(None, xw, ow)
    return model.embed(assemble(feats, fset, rows))


def posture_kfold(everything: SplitIndex, folds, *, feature_sets=FEATURE_SETS, models=MODELS, cov_rank: int = 12,
                  max_windows: int = 20, seed: int = 0, save_dir: Path | None = None) -> dict:
    spk = everything.speaker_ids
    con = everything.content_ids
    stems = np.asarray([c.stem for c in everything.clips])
    configs = [f"{m}|{f}" for f, m in product(feature_sets, models)]
    res = {c: {"val": [], "test": [], "test_auc": []} for c in configs}
    valsel = {"eer": [], "auc": [], "config": []}
    for i, fold in enumerate(folds):
        basis = cov_basis(everything, fold["train"], r=cov_rank, seed=seed) if any("cov" in f for f in feature_sets) else None
        feats = clip_features(everything, basis, max_windows=max_windows, seed=seed + i)
        tr, va, te = (np.where(np.isin(spk, fold[k]))[0] for k in ("train", "val", "test"))
        best = (np.inf, None, None)
        for cfg in configs:
            kind, fset = cfg.split("|")
            model = fit_config(feats, fset, kind, tr, spk)
            ev = embed_rows(model, feats, fset, va)
            v_eer, _ = eer_from_matrix(model.score_matrix(ev), spk[va], con[va])
            et = embed_rows(model, feats, fset, te)
            t_eer, t_auc = eer_from_matrix(model.score_matrix(et), spk[te], con[te])
            res[cfg]["val"].append(v_eer); res[cfg]["test"].append(t_eer); res[cfg]["test_auc"].append(t_auc)
            if v_eer < best[0]:
                best = (v_eer, cfg, (model, et))
        cfg = best[1]
        valsel["config"].append(cfg)
        valsel["eer"].append(res[cfg]["test"][-1]); valsel["auc"].append(res[cfg]["test_auc"][-1])
        if save_dir is not None:  # val-selected + fixed LDA|ms score matrices (val and test) for fusion / paired tests
            model, et = best[2]
            ev = embed_rows(model, feats, cfg.split("|")[1], va)
            base = fit_config(feats, "ms", "lda", tr, spk)
            np.savez_compressed(
                save_dir / f"fold{i}_valsel.npz", config=np.array(cfg),
                test_spk=spk[te], test_con=con[te], test_stems=stems[te], val_spk=spk[va], val_con=con[va], val_stems=stems[va],
                test_score=model.score_matrix(et), val_score=model.score_matrix(ev),
                test_score_lda=base.score_matrix(embed_rows(base, feats, "ms", te)),
                val_score_lda=base.score_matrix(embed_rows(base, feats, "ms", va)))
        print(f"fold {i}: val-selected {cfg} test EER {valsel['eer'][-1]:.3f} | lda|ms {res['lda|ms']['test'][-1]:.3f}", flush=True)
    agg = lambda v: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, "folds": [float(x) for x in v]}
    return {
        "valsel": {"eer": agg(valsel["eer"]), "auc": agg(valsel["auc"]), "configs": valsel["config"]},
        "configs": {c: {"test_eer": agg(r["test"]), "val_eer": agg(r["val"]), "test_auc": agg(r["test_auc"])} for c, r in res.items()},
    }


def run_posture_kfold(*, processed_dir, out_dir, k: int = 5, n_val: int = 3, seed: int = 0, cov_rank: int = 12) -> dict:
    from motionid.kfold import _load_all, speaker_kfold

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    everything = _load_all(Path(processed_dir))
    folds = speaker_kfold(everything.speaker_ids, k=k, n_val=n_val, seed=seed)
    (out_dir / "folds.json").write_text(json.dumps(folds, indent=2))
    summary = {"k": k, "seed": seed, "n_val": n_val, "cov_rank": cov_rank, "processed": str(processed_dir),
               "selection": "per fold, config with lowest VAL EER (fit on train speakers only)",
               **posture_kfold(everything, folds, cov_rank=cov_rank, seed=seed, save_dir=out_dir)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    v = summary["valsel"]["eer"]
    print(f"posture val-selected: EER {v['mean']:.3f} ± {v['std']:.3f}  configs {summary['valsel']['configs']}")
    for c, r in sorted(summary["configs"].items(), key=lambda kv: kv[1]["test_eer"]["mean"])[:8]:
        print(f"  {c:22s} test {r['test_eer']['mean']:.3f} ± {r['test_eer']['std']:.3f}  val {r['val_eer']['mean']:.3f}")
    return summary
