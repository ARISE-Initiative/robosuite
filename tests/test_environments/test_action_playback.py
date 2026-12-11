"""
Test script for recording a sequence of random actions and playing them back
"""

import argparse
import json
import os
import random

import h5py
import numpy as np
import pytest

import robosuite
from robosuite.controllers import load_composite_controller_config


def test_playback():
    # set seeds
    random.seed(0)
    np.random.seed(0)

    env = robosuite.make(
        "Lift",
        robots=["Panda"],
        controller_configs=load_composite_controller_config(controller="BASIC"),
        has_renderer=False,
        has_offscreen_renderer=False,
        ignore_done=True,
        use_camera_obs=False,
        reward_shaping=True,
        control_freq=20,
    )
    env.reset()

    # task instance
    task_xml = env.sim.model.get_xml()
    task_init_state = np.array(env.sim.get_state().flatten())

    # trick for ensuring that we can play MuJoCo demonstrations back
    # deterministically by using the recorded actions open loop
    env.reset_from_xml_string(task_xml)
    env.sim.reset()
    env.sim.set_state_from_flattened(task_init_state)
    env.sim.forward()

    # random actions to play
    n_actions = 100
    actions = 0.1 * np.random.uniform(low=-1.0, high=1.0, size=(n_actions, env.action_spec[0].shape[0]))

    # play actions
    print("playing random actions...")
    states = [task_init_state]
    for i in range(n_actions):
        env.step(actions[i])
        states.append(np.array(env.sim.get_state().flatten()))

    # try playback
    print("attempting playback...")
    env.reset()
    env.reset_from_xml_string(task_xml)
    env.sim.reset()
    env.sim.set_state_from_flattened(task_init_state)
    env.sim.forward()

    for i in range(n_actions):
        env.step(actions[i])
        state_playback = env.sim.get_state().flatten()
        assert np.all(np.equal(states[i + 1], state_playback))

    env.close()
    print("test passed!")


@pytest.mark.parametrize(
    "env_name,robots", [("Lift", "Panda"), ("Lift", "PandaOmron"), ("TwoArmLift", ["Panda", "Panda"])]
)
def test_playback_after_state_restore(env_name, robots):
    """
    After restoring a state and calling env.reset_controllers(), replaying actions must not depend on what the env
    did before the restore.
    """
    env = robosuite.make(
        env_name,
        robots=robots,
        controller_configs=load_composite_controller_config(controller="BASIC"),
        has_renderer=False,
        has_offscreen_renderer=False,
        ignore_done=True,
        use_camera_obs=False,
        hard_reset=False,
        seed=0,
    )
    env.reset()
    init_state = np.array(env.sim.get_state().flatten())
    actions = np.random.default_rng(0).uniform(low=-1.0, high=1.0, size=(50, env.action_dim))

    def restore_and_play():
        env.sim.reset()
        env.sim.set_state_from_flattened(init_state)
        env.sim.forward()
        env.reset_controllers()
        qpos = []
        for action in actions:
            env.step(action.copy())  # copy since the mobile base controller modifies the action in place
            qpos.append(np.array(env.sim.data.qpos))
        return np.array(qpos)

    qpos = restore_and_play()

    # restore again after a reset with different noise, and after a reset and some steps
    for n_steps in (0, 10):
        env.reset()
        for action in actions[:n_steps]:
            env.step(-action)
        assert np.array_equal(restore_and_play(), qpos)
    env.close()


def test_reset_controllers_keeps_enabled_parts():
    env = robosuite.make(
        "Lift",
        robots="PandaOmron",
        controller_configs=load_composite_controller_config(controller="BASIC"),
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
    )
    env.reset()
    robot = env.robots[0]
    robot.enable_parts(base=False)
    env.reset_controllers()
    assert not robot.enabled(robot.base)
    assert robot.enabled("right")
    env.close()


if __name__ == "__main__":

    test_playback()
