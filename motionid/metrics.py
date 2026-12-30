"""Open-set verification metrics: cosine AUC, EER, DET, speaker bootstrap."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


@dataclass(frozen=True)
class VerifyResult:
    auc: float
    eer: float
    threshold: float
    n_positive: int
    n_negative: int
    fpr: np.ndarray
    fnr: np.ndarray
    eer_mean: float | None = None
    eer_std: float | None = None
    eer_ci95: tuple[float, float] | None = None

    def as_dict(self) -> dict:
        out = {
            "auc": self.auc,
            "eer": self.eer,
            "threshold": self.threshold,
            "n_positive": self.n_positive,
            "n_negative": self.n_negative,
            "eer_mean": self.eer_mean,
            "eer_std": self.eer_std,
            "eer_ci95": list(self.eer_ci95) if self.eer_ci95 is not None else None,
        }
        return out


def cosine_scores(emb_a: np.ndarray, emb_b: np.ndarray) -> np.ndarray:
    a = emb_a / np.clip(np.linalg.norm(emb_a, axis=-1, keepdims=True), 1e-8, None)
    b = emb_b / np.clip(np.linalg.norm(emb_b, axis=-1, keepdims=True), 1e-8, None)
    return np.sum(a * b, axis=-1)


def equal_error_rate(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float, np.ndarray, np.ndarray]:
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=np.float64)
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    eer = float(0.5 * (fpr[idx] + fnr[idx]))
    thresh = float(thresholds[idx]) if idx < len(thresholds) else 0.0
    return eer, thresh, fpr, fnr


def clip_pair_trials(
    embeddings: np.ndarray,
    speaker_ids: np.ndarray,
    content_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """All clip pairs except same-content. embeddings (N, D)."""
    n = embeddings.shape[0]
    labels: list[int] = []
    scores: list[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            if content_ids[i] == content_ids[j]:
                continue
            labels.append(int(speaker_ids[i] == speaker_ids[j]))
            scores.append(float(np.dot(embeddings[i], embeddings[j])))
    return np.asarray(labels, dtype=np.int32), np.asarray(scores, dtype=np.float64)


def verify_from_trials(labels: np.ndarray, scores: np.ndarray) -> VerifyResult:
    if len(np.unique(labels)) < 2:
        raise ValueError("need both positive and negative trials")
    auc = float(roc_auc_score(labels, scores))
    eer, thresh, fpr, fnr = equal_error_rate(labels, scores)
    return VerifyResult(
        auc=auc,
        eer=eer,
        threshold=thresh,
        n_positive=int((labels == 1).sum()),
        n_negative=int((labels == 0).sum()),
        fpr=np.asarray(fpr, dtype=np.float64),
        fnr=np.asarray(fnr, dtype=np.float64),
    )


def speaker_bootstrap_eer(
    embeddings: np.ndarray,
    speaker_ids: np.ndarray,
    content_ids: np.ndarray,
    *,
    n_boot: int = 200,
    seed: int = 0,
) -> tuple[float, float, tuple[float, float]]:
    """Resample speakers with replacement (unique set each draw), recompute EER."""
    rng = np.random.default_rng(seed)
    unique = np.unique(speaker_ids)
    eers: list[float] = []
    for _ in range(n_boot):
        drawn = rng.choice(unique, size=len(unique), replace=True)
        keep = np.unique(drawn)
        if keep.size < 2:
            continue
        mask = np.isin(speaker_ids, keep)
        if mask.sum() < 4:
            continue
        labels, scores = clip_pair_trials(embeddings[mask], speaker_ids[mask], content_ids[mask])
        if labels.min() == labels.max():
            continue
        eer, _, _, _ = equal_error_rate(labels, scores)
        eers.append(eer)
    if not eers:
        return float("nan"), float("nan"), (float("nan"), float("nan"))
    arr = np.asarray(eers, dtype=np.float64)
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return float(arr.mean()), float(arr.std()), (float(lo), float(hi))


def verify_embeddings(
    embeddings: np.ndarray,
    speaker_ids: np.ndarray,
    content_ids: np.ndarray,
    *,
    bootstrap: int = 200,
    seed: int = 0,
) -> VerifyResult:
    embeddings = np.asarray(embeddings, dtype=np.float64)
    norms = np.linalg.norm(embeddings, axis=-1, keepdims=True)
    embeddings = embeddings / np.clip(norms, 1e-8, None)
    labels, scores = clip_pair_trials(embeddings, speaker_ids, content_ids)
    result = verify_from_trials(labels, scores)
    if bootstrap > 0:
        mean, std, ci = speaker_bootstrap_eer(
            embeddings, speaker_ids, content_ids, n_boot=bootstrap, seed=seed
        )
        return VerifyResult(
            auc=result.auc,
            eer=result.eer,
            threshold=result.threshold,
            n_positive=result.n_positive,
            n_negative=result.n_negative,
            fpr=result.fpr,
            fnr=result.fnr,
            eer_mean=mean,
            eer_std=std,
            eer_ci95=ci,
        )
    return result
