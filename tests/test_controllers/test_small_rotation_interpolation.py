"""Check that small quaternion rotations are interpolated instead of skipped."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation, Slerp

from robosuite.utils import transform_utils as T
from robosuite.utils.traj_utils import LinearInterpolator


def _qx(angle):
    return np.array([np.sin(angle / 2), 0.0, 0.0, np.cos(angle / 2)])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("angle", [1e-4, 5e-4])
@pytest.mark.parametrize("fraction", [0.25, 0.5, 0.75])
@pytest.mark.parametrize("sign", [1, -1])
def test_small_rotation_intermediate(dtype, angle, fraction, sign):
    q0 = _qx(0).astype(dtype)
    q1 = (sign * _qx(angle)).astype(dtype)
    actual = T.quat_slerp(q0, q1, fraction)
    np.testing.assert_allclose(actual, _qx(angle * fraction), rtol=1e-6, atol=1e-7)
    assert actual.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(actual), 1, atol=2e-7)
    np.testing.assert_array_equal(q0, _qx(0).astype(dtype))
    np.testing.assert_array_equal(q1, (sign * _qx(angle)).astype(dtype))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("fraction", [0.0, 1.0])
@pytest.mark.parametrize("sign", [1, -1])
def test_endpoints(dtype, fraction, sign):
    q0 = _qx(0.1).astype(dtype)
    q1 = (sign * _qx(0.1001)).astype(dtype)
    actual = T.quat_slerp(q0, q1, fraction)
    np.testing.assert_allclose(actual, T.unit_vector(q0 if fraction == 0 else q1), atol=1e-7)
    assert actual.dtype == np.float32


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("sign", [1, -1])
def test_equivalent_rotations(dtype, sign):
    q0 = _qx(0.8).astype(dtype)
    np.testing.assert_allclose(T.quat_slerp(q0, sign * q0, 0.5), T.unit_vector(q0), atol=1e-7)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("sign", [1, -1])
def test_small_delta_from_nonidentity(dtype, sign):
    q0 = Rotation.from_rotvec([0.4, -0.3, 0.2])
    q1 = q0 * Rotation.from_rotvec([0.0, 0.0001, 0.0])
    pair = np.stack([q0.as_quat(), sign * q1.as_quat()]).astype(dtype)
    actual = T.quat_slerp(pair[0], pair[1], 0.5)
    reference = Slerp([0.0, 1.0], Rotation.from_quat(pair))(0.5)
    assert (Rotation.from_quat(actual).inv() * reference).magnitude() < 4e-7


@pytest.mark.parametrize("shortest", [True, False])
@pytest.mark.parametrize("sign", [1, -1])
def test_ordinary_paths(shortest, sign):
    actual = T.quat_slerp(_qx(0), sign * _qx(2 * np.pi / 3), 0.5, shortestpath=shortest)
    expected_angle = -2 * np.pi / 3 if not shortest and sign == -1 else np.pi / 3
    np.testing.assert_allclose(actual, _qx(expected_angle), rtol=1e-6, atol=1e-7)


def test_small_angle_no_shortest_path():
    np.testing.assert_allclose(T.quat_slerp(_qx(0), _qx(0.0001), 0.5, shortestpath=False), _qx(0.00005), atol=1e-7)


def test_explicit_antipodal_path():
    q0 = _qx(0)
    np.testing.assert_array_equal(T.quat_slerp(q0, -q0, 0.5, shortestpath=False), q0)


def test_linear_interpolator_small_rotation():
    interpolator = LinearInterpolator(
        ndim=4, controller_freq=100, policy_freq=10, ramp_ratio=0.4, ori_interpolate="quat"
    )
    interpolator.set_goal(_qx(0.0005))
    actual = np.stack([interpolator.get_interpolated_goal() for _ in range(5)])
    expected = np.stack([_qx(0.0005 * fraction) for fraction in [0.25, 0.5, 0.75, 1.0, 1.0]])
    np.testing.assert_allclose(actual, expected, atol=1e-7)
