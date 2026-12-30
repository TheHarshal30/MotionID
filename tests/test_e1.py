import numpy as np
import pytest

from motionid.data import ClipWindows, SplitIndex, sample_contrastive_batch
from motionid.graph import stgcn_adjacency
from motionid.metrics import equal_error_rate, verify_embeddings
from motionid.skeleton import BODY_JOINT_COUNT


def test_stgcn_adjacency_is_row_normalized():
    adj = stgcn_adjacency(BODY_JOINT_COUNT)
    assert adj.shape == (3, 22, 22)
    for k in range(3):
        row = adj[k].sum(axis=1)
        nonzero = row > 1e-8
        assert np.allclose(row[nonzero], 1.0, atol=1e-6)
    assert np.all(np.diag(adj[0]) > 0)


def test_contrastive_batch_same_speaker_different_clip():
    clips = []
    for spk in range(4):
        for content in range(3):
            joints = np.random.default_rng(spk * 10 + content).normal(size=(5, 90, 22, 3)).astype(
                np.float32
            )
            clips.append(
                ClipWindows(
                    joints=joints,
                    speaker_id=spk,
                    content_id=spk * 10 + content,
                    stem=f"{spk}_{content}",
                    split="train",
                )
            )
    index = SplitIndex(clips=clips)
    batch = sample_contrastive_batch(index, n_speakers=4, rng=np.random.default_rng(0))
    assert batch["x_a"].shape == (4, 90, 22, 3)
    assert len(np.unique(batch["speaker_ids"])) == 4
    assert np.all(batch["content_a"] != batch["content_b"])


def test_perfect_cosine_has_zero_eer():
    speakers = np.array([0, 0, 1, 1, 2, 2])
    contents = np.arange(6)
    proto = np.eye(3, 8)
    emb = proto[speakers]
    result = verify_embeddings(emb, speakers, contents, bootstrap=20, seed=0)
    assert result.eer < 1e-6
    assert result.auc > 0.99
    assert result.n_positive > 0 and result.n_negative > 0


def test_random_scores_eer_near_chance():
    labels = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    scores = np.array([0.1, 0.9, 0.2, 0.8, 0.15, 0.85, 0.25, 0.75])
    eer, _, _, _ = equal_error_rate(labels, scores)
    assert 0.2 < eer < 0.8
