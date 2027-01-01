"""
Tests panda gripper on grabbing task
"""
import numpy as np
import pytest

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


@pytest.mark.parametrize("width", [0.01, 0.02, 0.06])
def test_panda_gripper_force(width):
    """
    The real Franka Hand grasps with a set force of 30 to 70 N, whatever the width of the object.
    """
    tester = GripperTester(
        gripper=PandaGripper(),
        pos="0 0 0.3",
        quat="0 0 1 0",
        gripper_low_pos=-0.10,
        gripper_high_pos=0.01,
        box_size=[0.02, width / 2, 0.02],
        render=False,
    )
    tester.start_simulation()
    # open, lower, close and lift, then read the force of both fingers while the box is held in the air
    for tester.gripper_z_is_low, tester.gripper_is_closed in [
        (False, False),
        (True, False),
        (True, True),
        (False, True),
    ]:
        for _ in range(500):
            tester.step()
    assert tester.object_height > 0.05
    np.testing.assert_allclose(np.abs(tester.sim.data.actuator_force[tester.gripper_actuator_ids]), 30, rtol=0.05)
    tester.close()


if __name__ == "__main__":
    panda_gripper_tester(True, 20, True)
    panda_gripper_tester(True, 20, True)
