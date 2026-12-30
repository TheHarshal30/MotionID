from pathlib import Path

import numpy as np
import pytest

from motionid.beat2 import aligned_raw_and_canonical_windows, fk_clip
from motionid.canonicalize import CanonicalizeConfig, canonicalize
from motionid.pipeline import PipelineConfig
from motionid.skeleton import Skeleton, sequence_bone_lengths
from motionid.smplx_fk import DEFAULT_SMPLX_NEUTRAL, load_smplx_neutral

BEAT2_CLIP = Path("/mnt/disk1/sai/BEAT2/beat_english_v2.0.0/smplxflame_30/1_wayne_0_1_1.npz")
OTHER_CLIP = Path("/mnt/disk1/sai/BEAT2/beat_english_v2.0.0/smplxflame_30/2_scott_0_1_1.npz")


@pytest.mark.skipif(not DEFAULT_SMPLX_NEUTRAL.is_file(), reason="SMPL-X 2020 npz not on this machine")
def test_betas_change_rest_bone_lengths():
    model = load_smplx_neutral()
    rest0 = model.rest_joints(np.zeros(300))
    rest1 = model.rest_joints(np.array([3.0] + [0.0] * 299))
    skel = Skeleton.smplx(22)
    l0 = sequence_bone_lengths(rest0[None, :22], skel.parents)[0]
    l1 = sequence_bone_lengths(rest1[None, :22], skel.parents)[0]
    assert np.mean(np.abs(l0[1:] - l1[1:])) > 0.01


@pytest.mark.skipif(
    not (DEFAULT_SMPLX_NEUTRAL.is_file() and BEAT2_CLIP.is_file()),
    reason="BEAT2 or SMPL-X missing",
)
def test_real_clip_retarget_matches_canonical_skeleton():
    model = load_smplx_neutral()
    joints, fps = fk_clip(BEAT2_CLIP, model, n_joints=22)
    assert fps == 30.0
    posed = canonicalize(joints, CanonicalizeConfig(n_joints=22))
    skel = Skeleton.smplx(22)
    lengths = sequence_bone_lengths(posed, skel.parents).mean(axis=0)
    assert np.allclose(lengths[1:], skel.bone_lengths[1:], atol=1e-5)


@pytest.mark.skipif(
    not (DEFAULT_SMPLX_NEUTRAL.is_file() and BEAT2_CLIP.is_file() and OTHER_CLIP.is_file()),
    reason="BEAT2 or SMPL-X missing",
)
def test_two_speakers_differ_before_canonicalize():
    model = load_smplx_neutral()
    a, _ = fk_clip(BEAT2_CLIP, model, n_joints=22, zero_betas=False)  # person bones
    b, _ = fk_clip(OTHER_CLIP, model, n_joints=22, zero_betas=False)
    pipeline = PipelineConfig(canonicalize=CanonicalizeConfig(n_joints=22))
    raw_a, canon_a = aligned_raw_and_canonical_windows(a[:180], pipeline)
    raw_b, canon_b = aligned_raw_and_canonical_windows(b[:180], pipeline)
    assert raw_a.shape[0] > 0 and raw_b.shape[0] > 0
    skel = Skeleton.smplx(22)
    bone_a = sequence_bone_lengths(raw_a, skel.parents).mean(axis=(0, 1))
    bone_b = sequence_bone_lengths(raw_b, skel.parents).mean(axis=(0, 1))
    canon_a_l = sequence_bone_lengths(canon_a, skel.parents).mean(axis=(0, 1))
    canon_b_l = sequence_bone_lengths(canon_b, skel.parents).mean(axis=(0, 1))
    assert np.mean(np.abs(bone_a[1:] - bone_b[1:])) > 0.005
    assert np.allclose(canon_a_l[1:], canon_b_l[1:], atol=1e-5)


def test_zero_betas_fk_ignores_body_shape(tmp_path):
    """Mean-body FK: two clips with identical poses but different betas give identical joints."""
    import numpy as np
    from motionid.beat2 import fk_clip
    from motionid.smplx_fk import SmplxNeutral
    from motionid.skeleton import PARENTS

    rng = np.random.default_rng(0)
    n_verts, n_betas = 60, 300
    j_reg = rng.uniform(size=(55, n_verts)); j_reg /= j_reg.sum(1, keepdims=True)
    model = SmplxNeutral(
        v_template=rng.normal(size=(n_verts, 3)),
        shapedirs=rng.normal(size=(n_verts, 3, n_betas)) * 0.01,
        j_regressor=j_reg,
        parents=np.asarray(PARENTS),
    )
    poses = rng.normal(0, 0.3, size=(5, 165)).astype(np.float32)
    trans = np.zeros((5, 3), dtype=np.float32)
    paths = []
    for k in range(2):
        p = tmp_path / f"{k + 1}_spk_0_1_1.npz"
        np.savez(p, poses=poses, trans=trans, betas=rng.normal(size=n_betas).astype(np.float32), mocap_frame_rate=np.array(30))
        paths.append(p)
    a, _ = fk_clip(paths[0], model, zero_betas=True)
    b, _ = fk_clip(paths[1], model, zero_betas=True)
    assert np.allclose(a, b)
    a1, _ = fk_clip(paths[0], model, zero_betas=False)
    b1, _ = fk_clip(paths[1], model, zero_betas=False)
    assert not np.allclose(a1, b1)
    d, _ = fk_clip(paths[0], model)  # default = mean body
    assert np.allclose(d, a)
