import numpy as np

from motionid.augment import AugmentConfig, augment_windows


def _x():
    return np.random.default_rng(0).normal(size=(4, 90, 22, 3)).astype(np.float32)


def test_noop_returns_input():
    x = _x()
    assert augment_windows(x, np.random.default_rng(0), AugmentConfig()) is x


def test_shapes_and_dtype_preserved():
    x = _x()
    cfg = AugmentConfig(noise_std=0.01, speed_min=0.8, mirror=True)
    y = augment_windows(x, np.random.default_rng(1), cfg)
    assert y.shape == x.shape and y.dtype == x.dtype
    assert not np.allclose(x, y)


def test_mirror_is_involution_and_swaps_sides():
    x = _x()

    class AlwaysFlip(np.random.Generator):
        def random(self, size=None, *a, **k):
            return np.zeros(size)

    rng = AlwaysFlip(np.random.PCG64(0))
    cfg = AugmentConfig(mirror=True)
    y = augment_windows(x, rng, cfg)
    np.testing.assert_allclose(y[:, :, 16, 0], -x[:, :, 17, 0])  # left shoulder <- mirrored right
    np.testing.assert_allclose(y[:, :, 0, 1], x[:, :, 0, 1])  # pelvis height unchanged
    np.testing.assert_allclose(augment_windows(y, rng, cfg), x)


def test_speed_stretch_keeps_length_and_endpoints_inside_range():
    x = _x()
    y = augment_windows(x, np.random.default_rng(2), AugmentConfig(speed_min=0.5))
    assert y.shape == x.shape
    assert y.min() >= x.min() - 1e-5 and y.max() <= x.max() + 1e-5
