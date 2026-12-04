"""
Tests for the checker-bitmap construction in robosuite.utils.mjmod.TextureModder.

Covers NumPy 2.x compatibility: np.row_stack was deprecated in NumPy 2.0 and
removed in NumPy 2.5 (numpy/numpy#30463), which broke checker texture
randomization (TextureModder.rand_checker / set_checker). See
https://github.com/ARISE-Initiative/robosuite/issues/865
"""
import numpy as np

from robosuite.utils.mjmod import TextureModder


def _make_checker_matrices(h, w):
    # _make_checker_matrices is pure NumPy, so bypass __init__ (no MuJoCo model needed)
    modder = TextureModder.__new__(TextureModder)
    return modder._make_checker_matrices(h, w)


def test_make_checker_matrices_shapes():
    for h, w in [(1, 1), (2, 3), (7, 8), (16, 16)]:
        cbd1, cbd2 = _make_checker_matrices(h, w)
        assert cbd1.shape == (h, w, 1)
        assert cbd2.shape == (h, w, 1)


def test_make_checker_matrices_is_binary_complementary_checkerboard():
    cbd1, cbd2 = _make_checker_matrices(8, 8)
    assert set(np.unique(cbd1).tolist()) <= {0, 1}
    assert set(np.unique(cbd2).tolist()) <= {0, 1}
    np.testing.assert_array_equal(cbd1 + cbd2, np.ones((8, 8, 1), dtype=cbd1.dtype))
    # cbd1 starts with 0 at the origin and alternates along both axes; cbd2 is its complement
    assert cbd1[0, 0, 0] == 0 and cbd1[0, 1, 0] == 1 and cbd1[1, 0, 0] == 1
    assert cbd2[0, 0, 0] == 1
