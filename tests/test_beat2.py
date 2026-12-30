import numpy as np
import pytest

from motionid.beat2 import parse_beat2_stem, speaker_disjoint_split
from motionid.pairs import mine_clip_pairs
from motionid.skeleton import PARENTS
from motionid.smplx_fk import axis_angle_to_matrix, forward_kinematics


def test_parse_beat2_stems():
    assert parse_beat2_stem("1_wayne_0_1_1") == (1, "wayne")
    assert parse_beat2_stem("10_kieks_0_103_103") == (10, "kieks")
    with pytest.raises(ValueError):
        parse_beat2_stem("not_a_beat2_name")


def test_speaker_disjoint_split_has_no_leak():
    ids = [1, 1, 2, 2, 3, 4, 5, 6, 7, 8]
    splits = speaker_disjoint_split(ids, n_val=2, n_test=2, seed=0)
    assert set(splits["train"]) | set(splits["val"]) | set(splits["test"]) == set(range(1, 9))
    assert not (set(splits["train"]) & set(splits["val"]))
    assert not (set(splits["train"]) & set(splits["test"]))
    assert not (set(splits["val"]) & set(splits["test"]))
    again = speaker_disjoint_split(ids, n_val=2, n_test=2, seed=0)
    assert again == splits


def test_pairs_are_same_speaker_different_content():
    speaker_ids = np.array([1, 1, 1, 2, 2, 3], dtype=np.int32)
    content_ids = np.array([10, 11, 12, 20, 21, 30], dtype=np.int32)
    clip_indices = np.arange(len(speaker_ids), dtype=np.int32)
    packed = mine_clip_pairs(clip_indices, speaker_ids, content_ids, neg_per_pos=1, seed=0)
    pos = packed["label"] == 1
    assert pos.sum() > 0
    assert np.all(packed["speaker_a"][pos] == packed["speaker_b"][pos])
    assert np.all(content_ids[packed["idx_a"][pos]] != content_ids[packed["idx_b"][pos]])
    neg = packed["label"] == 0
    assert np.all(packed["speaker_a"][neg] != packed["speaker_b"][neg])


def test_axis_angle_identity_and_fk_bone_lengths():
    ident = axis_angle_to_matrix(np.zeros((4, 3)))
    assert np.allclose(ident, np.eye(3)[None].repeat(4, axis=0))

    rest = np.zeros((4, 3), dtype=np.float64)
    rest[1] = (0.1, 0.0, 0.0)
    rest[2] = (0.1, 0.2, 0.0)
    rest[3] = (0.1, 0.2, 0.3)
    parents = (-1, 0, 1, 2)
    t = 12
    poses = np.zeros((t, 4, 3))
    poses[:, 1, 1] = 0.4 * np.sin(np.linspace(0, 3, t))
    poses[:, 2, 0] = 0.3 * np.cos(np.linspace(0, 2, t))
    trans = np.zeros((t, 3))
    trans[:, 0] = np.linspace(0, 1, t)
    posed = forward_kinematics(poses, trans, rest, parents)
    for j in range(1, 4):
        lengths = np.linalg.norm(posed[:, j] - posed[:, parents[j]], axis=-1)
        target = np.linalg.norm(rest[j] - rest[parents[j]])
        assert np.allclose(lengths, target, atol=1e-8)
    assert np.allclose(posed[:, 0], rest[0] + trans)


def test_smplx_parents_match_skeleton():
    assert tuple(int(p) for p in PARENTS)[:22] == (
        -1,
        0,
        0,
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        9,
        9,
        12,
        13,
        14,
        16,
        17,
        18,
        19,
    )
