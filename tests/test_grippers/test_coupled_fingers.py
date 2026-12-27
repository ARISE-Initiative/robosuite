"""
Tests that the two fingers of grippers with a single motor move together, also when only one of them is pushed
"""
import numpy as np
import pytest

from robosuite.models.grippers import GRIPPER_MAPPING, GripperTester


@pytest.mark.parametrize(
    "gripper_name, push",  # push: force (N) or torque (Nm) on one finger
    [("PandaGripper", 25), ("RethinkGripper", 25), ("Robotiq85Gripper", 3), ("Robotiq140Gripper", 3)],
)
def test_coupled_fingers(gripper_name, push):
    gripper = GRIPPER_MAPPING[gripper_name]()
    tester = GripperTester(
        gripper=gripper, pos="0 0 0.5", quat="0 0 1 0", gripper_low_pos=0, gripper_high_pos=0.01, render=False
    )
    tester.start_simulation()
    model, data = tester.sim.model, tester.sim.data
    joints = [model.actuator_trnid[i, 0] for i in tester.gripper_actuator_ids]
    qpos, qvel = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    closing = np.sign(gripper.format_action(np.array([1])))

    # open the gripper, then push one finger in the closing direction
    tester.gripper_is_closed = False
    for _ in range(500):
        tester.step()
    start = np.array(data.qpos[qpos])
    data.qfrc_applied[qvel[0]] = push * closing[0]
    for _ in range(500):
        tester.step()
    travel = (np.array(data.qpos[qpos]) - start) * closing
    tester.close()

    assert travel[0] > 0.01
    np.testing.assert_allclose(travel[1], travel[0], rtol=0.2)
