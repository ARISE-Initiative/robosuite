"""
Tests that arms which stop at their joint limits on the real robot also do so in simulation.

$ pytest -s tests/test_robots/test_joint_limit_stop.py
"""
import numpy as np
import pytest

import robosuite as suite
from robosuite.controllers import load_composite_controller_config


def _arm_motion(env, steps=5):
    """Largest joint motion (rad) in @steps equal actions, and the arms that are stopped after them."""
    robot = env.robots[0]
    qpos_index = robot.part_controllers["right"].qpos_index
    start = np.array(env.sim.data.qpos[qpos_index])
    action = np.zeros(env.action_dim)
    action[:3] = [-1.0, 1.0, 1.0]
    motion = 0.0
    for _ in range(steps):
        env.step(action.copy())
        motion = max(motion, np.abs(env.sim.data.qpos[qpos_index] - start).max())
    return motion, robot.composite_controller.stopped_qpos


@pytest.mark.parametrize(
    "robot, stops", [("Panda", True), ("PandaOmron", True), ("XArm7", True), ("IIWA", True), ("Sawyer", False)]
)
def test_joint_limit_stop(robot, stops):
    env = suite.make(
        "Lift",
        robots=robot,
        controller_configs=load_composite_controller_config(controller="BASIC"),
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        ignore_done=True,
        seed=0,
    )
    env.reset()
    state = env.sim.get_state()

    # the last joint starts just past its limit
    controller = env.robots[0].part_controllers["right"]
    env.sim.data.qpos[controller.qpos_index[-1]] = env.sim.model.jnt_range[controller.joint_index[-1], 1] + 0.001
    env.sim.forward()
    motion, stopped = _arm_motion(env)
    assert ("right" in stopped) == stops
    assert (motion < 0.01) == stops

    # setting a state clears the stop, and so does a reset
    env.sim.set_state(state)
    env.sim.forward()
    motion, stopped = _arm_motion(env)
    assert not stopped
    assert motion > 0.02

    env.reset()
    motion, stopped = _arm_motion(env)
    assert not stopped
    assert motion > 0.02
    env.close()
