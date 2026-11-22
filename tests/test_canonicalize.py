import numpy as np
import pytest

from motionid.canonicalize import canonicalize, strip_root_and_yaw
from motionid.skeleton import LEFT_HIP, RIGHT_HIP, Skeleton, sequence_bone_lengths
from motionid.synth import synthesize_dataset
from motionid.windows import WindowConfig, motion_energy, window_sequence


def test_strip_root_places_pelvis_at_origin():
    data = synthesize_dataset(n_identities=2, n_contents=1, frames=40, seed=1)
    posed = strip_root_and_yaw(data["joints"][0])
    assert np.allclose(posed[:, 0], 0.0, atol=1e-6)


def test_yaw_alignment_faces_plus_z():
    data = synthesize_dataset(n_identities=1, n_contents=3, frames=60, seed=2)
    posed = strip_root_and_yaw(data["joints"][0])
    hip = posed[:, RIGHT_HIP] - posed[:, LEFT_HIP]
    hip[:, 1] = 0
    forward = np.stack([-hip[:, 2], np.zeros(len(hip)), hip[:, 0]], axis=-1)
    # Dominant component should be +Z.
    assert forward[:, 2].mean() > 0
    assert np.abs(forward[:, 0]).mean() < 0.05 * np.abs(forward[:, 2]).mean() + 0.02


def test_retarget_matches_canonical_bone_lengths():
    skeleton = Skeleton.smplx(22)
    data = synthesize_dataset(n_identities=4, n_contents=2, frames=50, seed=3)
    posed = canonicalize(data["joints"][0])
    lengths = sequence_bone_lengths(posed, skeleton.parents).mean(axis=0)
    target = skeleton.bone_lengths
    # Root is 0; remaining bones should match the template.
    assert np.allclose(lengths[1:], target[1:], atol=1e-5)


def test_windowing_drops_static_and_keeps_motion():
    static = np.zeros((100, 22, 3))
    static[:, 0, 1] = 1.0
    empty = window_sequence(static, WindowConfig(window_frames=30, stride=30, min_energy=1e-3))
    assert empty.shape[0] == 0

    moving = np.zeros((100, 22, 3))
    moving[:, :, 0] = np.linspace(0, 2, 100)[:, None]
    kept = window_sequence(moving, WindowConfig(window_frames=30, stride=30, min_energy=1e-3))
    assert kept.shape[0] > 0
    assert motion_energy(kept[0]) >= 1e-3


def test_canonicalize_rejects_wrong_joint_count():
    joints = np.zeros((10, 10, 3))
    with pytest.raises(ValueError, match="expected 22 joints"):
        canonicalize(joints)
