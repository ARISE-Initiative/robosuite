"""
Tests for clip_rotation in transform_utils.

A quaternion and its negation describe the same rotation, so clipping must give the
same result for both signs.
"""

import numpy as np
import pytest

import robosuite.utils.transform_utils as T


def _rotvec(quat):
    quat = np.asarray(quat, dtype=np.float64)
    if quat[3] < 0:
        quat = -quat
    return T.quat2axisangle(quat.copy())


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_clip_rotation_within_limit_ignores_quaternion_sign(sign):
    half = np.radians(10)
    quat = sign * np.array([0.0, 0.0, np.sin(half), np.cos(half)])

    clipped, was_clipped = T.clip_rotation(quat, np.radians(30))

    assert not was_clipped
    np.testing.assert_allclose(_rotvec(clipped), [0.0, 0.0, np.radians(20)], atol=1e-6)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_clip_rotation_above_limit_ignores_quaternion_sign(sign):
    half = np.radians(30)
    quat = sign * np.array([0.0, np.sin(half), 0.0, np.cos(half)])

    clipped, was_clipped = T.clip_rotation(quat, np.radians(45))

    assert was_clipped
    np.testing.assert_allclose(_rotvec(clipped), [0.0, np.radians(45), 0.0], atol=1e-6)
