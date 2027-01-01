"""
Tests panda gripper on grabbing task
"""
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

import robosuite
from robosuite.models.grippers import GripperTester, PandaGripper
from robosuite.utils.mjcf_utils import new_joint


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


def test_panda_gripper_closes_behind_bar():
    """
    The real fingers are bent: they pinch a bar held between the fingertips, and close behind one that sits deeper
    """
    gripper = PandaGripper()
    tip = 0.0584 + 0.054  # end of the fingers, from the flange

    def opening(depth, radius=0.006):
        root = ET.fromstring(gripper.get_xml())
        hand = root.find("./worldbody/body")
        # a slide joint, as on an arm the hand is not part of the world: it does not collide with its own fingers
        hand.insert(0, new_joint(name="hand", type="slide", axis="0 0 1", damping="1000"))
        bar = {"type": "cylinder", "size": f"{radius} 0.1", "pos": f"0 0 {tip - depth}", "quat": "1 0 1 0"}
        ET.SubElement(root.find("worldbody"), "geom", bar)
        ET.SubElement(root, "option", gravity="0 0 0", cone="elliptic", impratio="20")
        model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        data = mujoco.MjData(model)
        fingers = [model.joint(name).qposadr[0] for name in gripper.joints]
        data.qpos[fingers] = [0.04, -0.04]
        data.ctrl[:] = 0
        mujoco.mj_step(model, data, 1000)
        return data.qpos[fingers[0]] - data.qpos[fingers[1]]

    assert abs(opening(depth=0.012) - 0.012) < 0.001
    assert opening(depth=0.026) < 0.002


def test_panda_gripper_closes_on_table():
    """
    The fingers slide, and do not stick, when the gripper closes while the hand presses them on a table with 30 N
    """
    gripper = PandaGripper()
    root = ET.fromstring(gripper.get_xml())
    root.find("./worldbody/body").insert(0, new_joint(name="hand", type="slide", axis="0 0 1", damping="1000"))
    table = {"type": "box", "size": "0.2 0.2 0.05", "pos": "0 0 0.1634", "friction": "1 0.005 0.0001"}
    ET.SubElement(root.find("worldbody"), "geom", table)
    ET.SubElement(root, "option", gravity="0 0 0", cone="elliptic", impratio="20")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    fingers = [model.joint(name).qposadr[0] for name in gripper.joints]
    data.qpos[fingers] = [0.04, -0.04]
    data.ctrl[:] = [0.04, -0.04]
    data.joint("hand").qfrc_applied[0] = 30
    mujoco.mj_step(model, data, 250)
    data.ctrl[:] = 0
    mujoco.mj_step(model, data, 1000)
    assert data.ncon > 0
    assert data.qpos[fingers[0]] - data.qpos[fingers[1]] < 0.06


def test_panda_gripper_grip_site():
    """
    The grip site is the centre of the fingertips (Franka's hand_tcp frame)
    """
    gripper = PandaGripper()
    model = mujoco.MjModel.from_xml_string(gripper.get_xml())
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    pads = [name for side in ("left", "right") for name in gripper.important_geoms[side + "_fingerpad"]]
    center = np.mean([data.geom(name).xpos for name in pads], axis=0)
    np.testing.assert_allclose(data.site(gripper.important_sites["grip_site"]).xpos, center, atol=5e-4)


def test_panda_gripper_old_model():
    """
    A model saved before the fingers had several collision geoms (e.g. of a recorded demonstration) can still be loaded
    """
    env = robosuite.make(
        "Lift", robots="Panda", has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, hard_reset=False
    )
    root = ET.fromstring(env.sim.model.get_xml())
    for body in root.iter("body"):
        for geom in body.findall("geom"):
            if geom.get("name", "").endswith(("_slide_collision", "_bend_collision", "_pad2_collision")):
                body.remove(geom)
    env.reset_from_xml_string(ET.tostring(root, encoding="unicode"))
    assert "gripper0_right_finger1_pad2_collision" not in env.sim.model.geom_names
    env.step(np.zeros(env.action_dim))
    env.close()


if __name__ == "__main__":
    panda_gripper_tester(True, 20, True)
    panda_gripper_tester(True, 20, True)
