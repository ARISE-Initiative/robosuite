import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robosuite.utils.control_utils import set_goal_orientation


@pytest.mark.parametrize(
    "lower, upper, yaw, expected",
    [
        (-0.5, 0.5, -0.6, -0.5),
        (-0.5, 0.5, 0.6, 0.5),
        (-3.0, -1.0, 3.1, -3.0),
        (1.0, 3.0, -3.1, 3.0),
        (2.5, -2.5, 2.0, 2.5),
        (2.5, -2.5, -2.0, -2.5),
        (2.5, -2.5, -0.25, -2.5),
        (2.5, -2.5, -3.0, -3.0),
    ],
)
def test_orientation_limit_uses_nearest_boundary(lower, upper, yaw, expected):
    limits = np.array([[-np.pi, -np.pi / 2, lower], [np.pi, np.pi / 2, upper]])
    goal = set_goal_orientation(np.array([0.0, 0.0, yaw]), np.eye(3), orientation_limit=limits)
    np.testing.assert_allclose(goal, Rotation.from_euler("z", expected).as_matrix(), atol=1e-6)


def test_clipping_yaw_preserves_roll_and_pitch():
    limits = np.array([[-1.0, -1.0, -0.5], [1.0, 1.0, 0.5]])
    target = Rotation.from_euler("xyz", [0.3, -0.2, 0.8]).as_matrix()
    goal = set_goal_orientation(None, None, orientation_limit=limits, set_ori=target)
    expected = Rotation.from_euler("xyz", [0.3, -0.2, 0.5]).as_matrix()
    np.testing.assert_allclose(goal, expected, atol=1e-6)
