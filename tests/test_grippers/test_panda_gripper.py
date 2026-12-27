"""
Tests panda gripper on grabbing task
"""

import numpy as np

import robosuite
from robosuite.models.grippers import GripperTester, PandaGripper


def test_panda_gripper():
    panda_gripper_tester(False)


def panda_gripper_tester(render, total_iters=1, test_y=True):
    gripper = PandaGripper()
    tester = GripperTester(
        gripper=gripper,
        pos="0 0 0.3",
        quat="0 0 1 0",
        gripper_low_pos=-0.10,
        gripper_high_pos=0.01,
        render=render,
    )
    tester.start_simulation()
    tester.loop(total_iters=total_iters, test_y=test_y)
    tester.close()


def test_panda_gripper_timing():
    """
    The fingers start 0.2 s after a command, at any control frequency, and move at the speed of the real Franka Hand (at
    most 50 mm/s each). A reset drops the commands still under way.
    """
    for control_freq in (10, 20, 50):
        env = robosuite.make(
            "Lift",
            robots="Panda",
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            control_freq=control_freq,
        )
        env.reset()
        robot = env.robots[0]
        fingers = []

        def run(command, seconds):
            action = np.zeros(env.action_dim)
            action[-1] = command
            fingers.clear()
            for _ in range(int(round(seconds * control_freq))):
                env.step(action)
                fingers.append(env.sim.data.qpos[robot._ref_gripper_joint_pos_indexes["right"]].copy())
            return np.array(fingers)

        opened = run(-1, 1.0)[-1]
        assert opened[0] > 0.039
        closing = run(1, 0.6)
        steps = int(round(0.2 * control_freq))
        assert np.allclose(closing[:steps], opened, atol=2e-4)
        assert closing[steps, 0] < opened[0] - 5e-4
        speed = (closing[steps, 0] - closing[-1, 0]) * control_freq / (len(closing) - 1 - steps)
        assert 0.044 < speed < 0.05

        # the close command given last must not act after the reset
        run(-1, 1.0)
        run(1, 0.1)
        env.reset()
        assert np.all(np.diff(run(-1, 0.3)[:, 0]) > -1e-4)
        env.close()


if __name__ == "__main__":
    panda_gripper_tester(True, 20, True)
    panda_gripper_tester(True, 20, True)
