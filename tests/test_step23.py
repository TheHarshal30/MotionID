import numpy as np
import pytest

from motionid.analysis import BODY_PARTS, _columns, fused_eer, posture_analysis
from motionid.data import ClipWindows, SplitIndex


def _index(n_speakers=8, clips=4, seed=0):
    out = []
    for s in range(n_speakers):
        posture = np.random.default_rng(100 + s).normal(scale=0.3, size=(1, 1, 22, 3))
        for c in range(clips):
            j = posture + np.random.default_rng(seed + s * 10 + c).normal(scale=0.05, size=(3, 30, 22, 3))
            out.append(ClipWindows(joints=j.astype(np.float32), speaker_id=s, content_id=s * 100 + c, stem=f"{s}_x_{c}", split="x"))
    return SplitIndex(clips=out)


def test_body_parts_cover_every_body_joint_once():
    joints = sorted(j for js in BODY_PARTS.values() for j in js)
    assert joints == list(range(22))
    cols = _columns(BODY_PARTS["head_neck"])
    assert list(cols) == [36, 37, 38, 45, 46, 47, 102, 103, 104, 111, 112, 113]


def test_fusion_of_identical_methods_equals_single_method():
    idx = _index()
    emb = np.stack([c.joints.mean(axis=(0, 1)).reshape(-1) for c in idx.clips])
    from motionid.analysis import _eer_auc

    single = _eer_auc(emb, idx.speaker_ids, idx.content_ids)
    fused = fused_eer([emb, emb], idx.speaker_ids, idx.content_ids)
    assert np.allclose(single, fused)


def test_posture_analysis_runs_and_separates_postures():
    idx = _index()
    folds = [{"train": [0, 1, 2, 3, 4], "val": [5], "test": [5, 6, 7]}, {"train": [3, 4, 5, 6, 7], "val": [2], "test": [0, 1, 2]}]
    res = posture_analysis(idx, folds)
    assert res["lda_meanstd"]["eer"]["mean"] < 0.2
    assert {f"lda_only_{p}" for p in BODY_PARTS} <= set(res)


def test_grad_reverse_flips_gradient_and_dann_schedule():
    torch = pytest.importorskip("torch")
    from motionid.grl import dann_lambda, grad_reverse

    x = torch.ones(3, requires_grad=True)
    grad_reverse(x, 0.5).sum().backward()
    assert torch.allclose(x.grad, torch.full((3,), -0.5))
    assert dann_lambda(0.0, 1.0) == pytest.approx(0.0)
    assert 0.99 < dann_lambda(1.0, 1.0) <= 1.0


def test_fit_e1_grl_and_e4_eval_tiny(tmp_path):
    torch = pytest.importorskip("torch")
    from motionid.grl import _load_model, e4_eval, fit_e1_grl

    real = _index(n_speakers=4, clips=3)
    gen = _index(n_speakers=4, clips=3, seed=500)
    fit_e1_grl(real, gen, out_dir=tmp_path, epochs=1, steps_per_epoch=2, n_speakers=4, embed_dim=16,
               domain_batch=4, device=torch.device("cpu"))
    model, mode = _load_model(tmp_path / "last.pt", torch.device("cpu"))
    assert mode == "full"
    res = e4_eval(model, real, gen, torch.device("cpu"))
    assert set(res) >= {"real_real", "gen_gen", "real_gen", "domain_auc"}


def test_fit_e1_grl_v2_clip_level_tiny(tmp_path):
    torch = pytest.importorskip("torch")
    from motionid.grl import _load_model, fit_e1_grl

    real = _index(n_speakers=4, clips=3)
    gen = _index(n_speakers=4, clips=3, seed=500)
    out = fit_e1_grl(real, gen, out_dir=tmp_path, epochs=1, steps_per_epoch=2, n_speakers=4, embed_dim=16,
                     domain_batch=3, clip_windows=2, head_hidden=32, head_lr_mult=5.0, device=torch.device("cpu"))
    assert 0.0 <= out["history"][0]["domain_head_acc"] <= 1.0
    assert _load_model(tmp_path / "last.pt", torch.device("cpu"))[1] == "full"
