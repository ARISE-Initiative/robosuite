"""Tests for the Gymnasium adapter using a headless Lift environment."""

import numpy as np
import pytest

import robosuite as suite
from robosuite.wrappers.gym_wrapper import GymWrapper


@pytest.mark.parametrize("hard_reset", [False, True], ids=["soft", "hard"])
def test_seeded_reset_repeats_observations(hard_reset):
    env = GymWrapper(
        suite.make(
            "Lift",
            robots="Panda",
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            hard_reset=hard_reset,
        )
    )
    global_state = np.random.get_state()
    expected_global_draw = np.random.random()
    np.random.set_state(global_state)
    try:
        first, _ = env.reset(seed=13)
        second, _ = env.reset(seed=13)
        unseeded, _ = env.reset()

        np.testing.assert_array_equal(first, second)
        assert not np.array_equal(first, unseeded)
        assert np.random.random() == expected_global_draw
    finally:
        np.random.set_state(global_state)
        env.close()
