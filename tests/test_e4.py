import numpy as np

from motionid.e4 import cross_channel_trials, domain_probe_auc, generated_stem
from motionid.metrics import verify_from_trials


def test_generated_stem_strips_output_suffix():
    assert generated_stem("5_stewart_0_1_1_output.npz") == "5_stewart_0_1_1"
    assert generated_stem("/tmp/2_scott_0_103_103.npz") == "2_scott_0_103_103"


def test_cross_channel_skips_same_content_and_labels_speakers():
    emb_a = np.eye(3)
    emb_b = np.eye(3)
    labels, scores = cross_channel_trials(
        emb_a,
        np.array([1, 1, 2]),
        np.array([10, 11, 20]),
        emb_b,
        np.array([1, 2, 2]),
        np.array([10, 20, 21]),
    )
    # same content 10-10 and 20-20 dropped
    assert len(labels) == 3 * 3 - 2
    pos = labels == 1
    assert pos.sum() >= 1
    result = verify_from_trials(labels, scores)
    assert 0.0 <= result.eer <= 1.0


def test_domain_probe_separable_near_one():
    rng = np.random.default_rng(0)
    real = rng.normal(size=(20, 8))
    gen = rng.normal(size=(20, 8)) + 3.0
    spk_r = np.repeat(np.arange(4), 5)
    spk_g = np.repeat(np.arange(4), 5)
    out = domain_probe_auc(real, gen, spk_r, spk_g, seed=0)
    assert out["auc_grouped_cv"] > 0.9
    assert out["target"] == 0.5
