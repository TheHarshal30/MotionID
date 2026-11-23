import numpy as np
import pytest

from motionid.data import ClipWindows, SplitIndex
from motionid.metrics import clip_pair_trials
from motionid.posture import MODELS, PostureModel, matrix_trials, posture_kfold
from motionid.r2 import _cond_eers, _segments, condition_of, paired


def _index(n_speakers=8, clips=4, seed=0, windows=6):
    out = []
    for s in range(n_speakers):
        posture = np.random.default_rng(100 + s).normal(scale=0.3, size=(1, 1, 22, 3))
        for c in range(clips):
            j = posture + np.random.default_rng(seed + s * 10 + c).normal(scale=0.05, size=(windows, 30, 22, 3))
            out.append(ClipWindows(joints=j.astype(np.float32), speaker_id=s, content_id=s * 100 + c,
                                   stem=f"{s}_x_{c % 2}_{c}_{c}", split="x"))
    return SplitIndex(clips=out)


def test_matrix_trials_match_clip_pair_trials():
    rng = np.random.default_rng(0)
    e = rng.normal(size=(12, 5)); e /= np.linalg.norm(e, axis=1, keepdims=True)
    spk = np.repeat(np.arange(4), 3); con = np.arange(12); con[1] = con[0]
    l1, s1 = clip_pair_trials(e, spk, con)
    l2, s2 = matrix_trials(e @ e.T, spk, con)
    assert np.array_equal(l1, l2) and np.allclose(s1, s2)


def test_posture_models_fit_and_separate_postures():
    idx = _index()
    folds = [{"train": [0, 1, 2, 3, 4], "val": [5, 6], "test": [5, 6, 7]}]
    res = posture_kfold(idx, folds, feature_sets=("ms", "ms+cov", "ms+dyn"), models=MODELS, cov_rank=4, max_windows=4)
    assert res["valsel"]["configs"][0].split("|")[0] in MODELS
    for cfg, r in res["configs"].items():
        assert r["test_eer"]["mean"] < 0.25, cfg


def test_plda_scores_symmetric_and_rank_same_speaker_higher():
    rng = np.random.default_rng(1)
    centers = rng.normal(size=(6, 8)) * 3
    x = np.concatenate([centers[s] + rng.normal(size=(10, 8)) for s in range(6)]); y = np.repeat(np.arange(6), 10)
    m = PostureModel("plda").fit(x, y)
    S = m.score_matrix(m.embed(x))
    assert np.allclose(S, S.T, atol=1e-8)
    same = S[y[:, None] == y[None, :]].mean(); diff = S[y[:, None] != y[None, :]].mean()
    assert same > diff


def test_segments_and_condition_parsing():
    rng = np.random.default_rng(0)
    assert _segments(3, rng) == []
    assert len(_segments(12, rng)[0]) == 12
    segs = _segments(400, rng)
    assert len(segs) == 2 and all(len(s) == 20 for s in segs) and not set(segs[0]) & set(segs[1])
    assert condition_of("10_kieks_1_3_3") == 1 and condition_of("2_scott_0_1_1") == 0


def test_cond_eers_reports_all_trial_types():
    rng = np.random.default_rng(0)
    spk = np.repeat(np.arange(4), 4); clip = np.arange(16); cond = np.tile([0, 0, 1, 1], 4)
    e = np.eye(4)[spk] + 0.1 * rng.normal(size=(16, 4))
    out = _cond_eers(e @ e.T, spk, clip, cond)
    assert set(out) == {"same_cond0", "same_cond1", "cross", "same_cond"}
    assert all(v < 0.2 for v in out.values())


def test_paired_detects_better_method(tmp_path):
    rng = np.random.default_rng(0)
    for name, noise in (("good", 0.2), ("bad", 1.5)):
        d = tmp_path / name; d.mkdir()
        for i in range(3):
            spk = np.repeat(np.arange(5), 4); con = np.arange(20); stems = np.asarray([f"s{j}" for j in range(20)])
            e = np.eye(5)[spk] + noise * np.random.default_rng(i).normal(size=(20, 5))
            e /= np.linalg.norm(e, axis=1, keepdims=True)
            np.savez(d / f"fold{i}_valsel.npz", test_score=e @ e.T, test_spk=spk, test_con=con, test_stems=stems,
                     val_score=e @ e.T, val_spk=spk, val_con=con, val_stems=stems, config=np.array("lda|ms"))
    res = paired(a=[f"posture:{tmp_path / 'good'}"], b=[f"posture:{tmp_path / 'bad'}"], n_boot=50, k=3)
    assert res["mean_diff"] < 0 and res["a_better_folds"] >= 2
    assert res["speaker_bootstrap"]["ci95"][1] < 0.05


def test_enrol_test_eer_2x2_cells():
    from motionid.r2 import enrol_test_eer

    rng = np.random.default_rng(0)
    spk = np.repeat(np.arange(4), 24)
    clip = np.repeat(np.arange(48), 2)            # 2 segments per clip, 12 clips per speaker
    cond = np.tile(np.repeat([0, 1], 12), 4)      # first 6 clips type 0, last 6 type 1
    centers = np.eye(4)
    emb = centers[spk] + 0.15 * rng.normal(size=(96, 4))
    emb[cond == 1] += 0.4 * rng.normal(size=4)    # condition shift common to all speakers
    scorer = lambda T, P: (T / np.linalg.norm(T, axis=1, keepdims=True)) @ (P / np.linalg.norm(P, axis=1, keepdims=True)).T
    info = {"spk": spk, "clip": clip, "cond": cond}
    vals = {(e, t): enrol_test_eer(emb, scorer, info, e, t, n_enrol=4, reps=3) for e in (0, 1) for t in (0, 1)}
    assert all(0.0 <= v < 0.3 for v in vals.values())
