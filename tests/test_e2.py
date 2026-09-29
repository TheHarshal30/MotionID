import numpy as np
import pytest

from motionid.e2 import _trim_or_pad_block, pose6d_mean_embed
from motionid.rot6d import axis_angle_poses_to_6d
from motionid.smplx_fk import axis_angle_to_matrix


def test_axis_angle_to_6d_matches_first_two_rows():
    poses = np.zeros((5, 165), dtype=np.float64)
    poses[:, 3] = 0.4
    sixd = axis_angle_poses_to_6d(poses)
    assert sixd.shape == (5, 330)
    rot = axis_angle_to_matrix(poses.reshape(5, 55, 3))
    expect = rot[..., :2, :].reshape(5, 330).astype(np.float32)
    assert np.allclose(sixd, expect, atol=1e-5)


def test_pose6d_mean_is_unit():
    rng = np.random.default_rng(0)
    poses = rng.normal(size=(40, 165)).astype(np.float64) * 0.1
    vec = pose6d_mean_embed(poses)
    assert vec.shape == (330,)
    assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-5


def test_trim_or_pad_block():
    x = np.arange(40, dtype=np.float32).reshape(40, 1)
    y = _trim_or_pad_block(x, 32)
    assert y.shape[0] == 32
    short = np.arange(10, dtype=np.float32).reshape(10, 1)
    z = _trim_or_pad_block(short, 32)
    assert z.shape[0] == 32
    assert np.allclose(z[-1], short[-1])
