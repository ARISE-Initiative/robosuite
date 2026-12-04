"""
Tests SO-101 gripper on grabbing task
"""

from robosuite.models.grippers import GripperTester, SO101Gripper


def test_so101_gripper():
    so101_gripper_tester(False)


def so101_gripper_tester(render, total_iters=1, test_y=True):
    gripper = SO101Gripper()
    # The grip site is 2.5 cm from the gripper axis (towards the moving jaw), so shift the gripper to center the box
    tester = GripperTester(
        gripper=gripper,
        pos="0.025 0 0.3",
        quat="0 0 1 0",
        gripper_low_pos=-0.09,
        gripper_high_pos=0.01,
        box_size=[0.02] * 3,
        box_density=1000,
        render=render,
    )
    tester.start_simulation()
    tester.sim.forward()
    start_height = tester.sim.data.body_xpos[tester.object_id][2]
    tester.loop(total_iters=total_iters, test_y=test_y)
    if test_y:
        # The loop ends with the gripper raised and closed, so the box should be held well above the table
        lift = tester.sim.data.body_xpos[tester.object_id][2] - start_height
        assert lift > 0.05, "box was only lifted by {:.3f} m".format(lift)
    tester.close()


if __name__ == "__main__":
    so101_gripper_tester(True, 20, True)
