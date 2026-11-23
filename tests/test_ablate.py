import numpy as np
import pytest

from motionid.ablate import STATS_METHODS, apply_input_mode, clip_stats, stats_kfold, window_stats
from motionid.data import ClipWindows, SplitIndex


def _windows(seed=0, n=4, t=90, j=22):
    return np.random.default_rng(seed).normal(size=(n, t, j, 3)).astype(np.float32)


def test_full_mode_is_identity():
    x = _windows()
    assert apply_input_mode(x, "full", np.random.default_rng(0)) is x


def test_shuffle_keeps_each_windows_frames_but_breaks_order():
    x = _windows()
    y = apply_input_mode(x, "shuffle", np.random.default_rng(0))
    assert y.shape == x.shape
    for w in range(x.shape[0]):
        # same multiset of frames (sorted by a scalar key), different order
        key = lambda a: np.sort(a.reshape(a.shape[0], -1)[:, 0])
        assert np.array_equal(key(x[w]), key(y[w]))
        assert not np.array_equal(x[w], y[w])
    # frames never cross windows: per-window mean/std unchanged
    assert np.allclose(window_stats(x), window_stats(y), atol=1e-5)


def test_static_mode_is_constant_mean_pose():
    x = _windows()
    y = apply_input_mode(x, "static", np.random.default_rng(0))
    assert np.allclose(y, y[:, :1])
    assert np.allclose(y[:, 0], x.mean(axis=1), atol=1e-6)


def test_unknown_mode_rejected():
    with pytest.raises(ValueError):
        apply_input_mode(_windows(), "reverse", np.random.default_rng(0))


def test_window_stats_dims():
    x = _windows()
    assert window_stats(x, with_std=False).shape == (4, 66)
    assert window_stats(x).shape == (4, 132)


def _toy_index(n_speakers=10, clips=4):
    """Each speaker has a distinct mean posture -> stats baselines should separate them."""
    clips_out = []
    for s in range(n_speakers):
        posture = np.random.default_rng(100 + s).normal(scale=0.3, size=(1, 1, 22, 3))
        for c in range(clips):
            j = posture + np.random.default_rng(s * 10 + c).normal(scale=0.05, size=(3, 30, 22, 3))
            clips_out.append(ClipWindows(joints=j.astype(np.float32), speaker_id=s, content_id=c, stem=f"{s}_{c}", split="x"))
    return SplitIndex(clips=clips_out)


def test_stats_kfold_scores_every_method_and_separates_postures():
    index = _toy_index()
    assert clip_stats(index, with_std=True)["features"].shape == (40, 132)
    folds = [
        {"train": list(range(0, 6)), "val": [6], "test": [7, 8, 9]},
        {"train": list(range(4, 10)), "val": [3], "test": [0, 1, 2]},
    ]
    out = stats_kfold(index, folds, bootstrap=0)
    assert set(out["mean_std"]) == set(STATS_METHODS)
    for m in STATS_METHODS:
        assert out["mean_std"][m]["eer"]["mean"] < 0.2, (m, out["mean_std"][m])
    for f in out["folds"]:  # test speakers never in train
        assert not set(f["train"]) & set(f["test"])


def test_e1_embed_split_static_ignores_dynamics():
    torch = pytest.importorskip("torch")
    from motionid.e1 import embed_split
    from motionid.encoder import IdentityEncoder

    rng = np.random.default_rng(0)
    base = rng.normal(size=(2, 90, 22, 3)).astype(np.float32)
    # same per-window mean pose, different dynamics
    other = base.mean(axis=1, keepdims=True) + rng.normal(size=base.shape).astype(np.float32)
    other -= other.mean(axis=1, keepdims=True) - base.mean(axis=1, keepdims=True)
    index = SplitIndex(clips=[
        ClipWindows(joints=base, speaker_id=0, content_id=0, stem="a", split="x"),
        ClipWindows(joints=other.astype(np.float32), speaker_id=1, content_id=1, stem="b", split="x"),
    ])
    torch.manual_seed(0)
    model = IdentityEncoder(n_joints=22, embed_dim=16)
    dev = torch.device("cpu")
    static = embed_split(model, index, dev, input_mode="static")["embeddings"]
    full = embed_split(model, index, dev, input_mode="full")["embeddings"]
    assert np.allclose(static[0], static[1], atol=1e-5)
    assert not np.allclose(full[0], full[1], atol=1e-3)
    s1 = embed_split(model, index, dev, input_mode="shuffle", seed=3)["embeddings"]
    s2 = embed_split(model, index, dev, input_mode="shuffle", seed=3)["embeddings"]
    assert np.array_equal(s1, s2)  # deterministic eval shuffles


def test_dynamics_only_modes_remove_posture():
    x = _windows()
    posture = np.random.default_rng(9).normal(size=(4, 1, 22, 3)).astype(np.float32)
    shifted = x + posture  # same motion, different habitual posture
    for mode in ("centered", "velocity"):
        a = apply_input_mode(x, mode, np.random.default_rng(0))
        b = apply_input_mode(shifted, mode, np.random.default_rng(0))
        assert a.shape == x.shape
        assert np.allclose(a, b, atol=1e-4), mode
    c = apply_input_mode(x, "centered", np.random.default_rng(0))
    assert np.allclose(c.mean(axis=1), 0, atol=1e-5)
    v = apply_input_mode(x, "velocity", np.random.default_rng(0))
    assert np.allclose(v[:, 0], 0) and np.allclose(v[:, 1], (x[:, 1] - x[:, 0]) * 30, atol=1e-4)
