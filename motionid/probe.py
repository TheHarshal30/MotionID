"""Linear probe: can identity be recovered from bone lengths alone?"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from motionid.canonicalize import mean_bone_lengths
from motionid.skeleton import Skeleton

# Bone lengths are compared at 0.1 mm resolution. Real between-person differences
# are centimetres; below this, differences are float32 storage noise, which a
# StandardScaler would otherwise blow up to unit variance and which correlates
# with posture (i.e. it would report a fake "leak" on retargeted windows).
DEFAULT_RESOLUTION_M = 1e-4


@dataclass(frozen=True)
class ProbeResult:
    accuracy: float
    chance: float
    n_identities: int
    n_samples: int
    auc_ovr: float | None

    def passes_morphology_present(self, min_accuracy: float = 0.70) -> bool:
        return self.accuracy >= min_accuracy

    def passes_morphology_removed(self, max_over_chance: float = 0.15) -> bool:
        return self.accuracy <= self.chance + max_over_chance


def _features(joints: np.ndarray, n_joints: int) -> np.ndarray:
    skeleton = Skeleton.smplx(n_joints)
    return mean_bone_lengths(joints, skeleton)


def run_bone_length_probe(
    joints: np.ndarray,
    speaker_ids: np.ndarray,
    *,
    n_joints: int | None = None,
    test_size: float = 0.3,
    seed: int = 0,
    resolution: float = DEFAULT_RESOLUTION_M,
) -> ProbeResult:
    """Train/test a linear classifier on time-averaged bone lengths."""
    joints = np.asarray(joints, dtype=np.float64)
    speaker_ids = np.asarray(speaker_ids)
    if joints.ndim != 4:
        raise ValueError(f"expected (N, T, J, 3), got {joints.shape}")
    n_joints = n_joints or joints.shape[2]
    x = _features(joints, n_joints)
    return run_feature_probe(x, speaker_ids, test_size=test_size, seed=seed, resolution=resolution)


def run_feature_probe(
    x: np.ndarray,
    speaker_ids: np.ndarray,
    *,
    test_size: float = 0.3,
    seed: int = 0,
    resolution: float = DEFAULT_RESOLUTION_M,
) -> ProbeResult:
    """Linear identity probe on precomputed per-sample features (e.g. bone lengths).

    ``resolution`` quantizes features (metres) before scaling; 0 disables it.
    """
    x = np.asarray(x, dtype=np.float64)
    if resolution > 0:
        x = np.round(x / resolution) * resolution
    y = np.asarray(speaker_ids)
    n_identities = int(len(np.unique(y)))
    if n_identities < 2:
        raise ValueError("need at least two identities")
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(x, y))
    clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "logreg",
                LogisticRegression(max_iter=2000, random_state=seed),
            ),
        ]
    )
    clf.fit(x[train_idx], y[train_idx])
    pred = clf.predict(x[test_idx])
    acc = float(accuracy_score(y[test_idx], pred))
    auc: float | None = None
    try:
        ovr = OneVsRestClassifier(
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("logreg", LogisticRegression(max_iter=2000, random_state=seed)),
                ]
            )
        )
        ovr.fit(x[train_idx], y[train_idx])
        proba = ovr.predict_proba(x[test_idx])
        auc = float(roc_auc_score(y[test_idx], proba, multi_class="ovr", average="macro"))
    except ValueError:
        auc = None
    return ProbeResult(
        accuracy=acc,
        chance=1.0 / n_identities,
        n_identities=n_identities,
        n_samples=int(x.shape[0]),
        auc_ovr=auc,
    )
