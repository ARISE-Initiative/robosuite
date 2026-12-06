"""Exercise native joint lookup, controller mass matrices and reset rendering.

Set ROBOSUITE_TEST_RENDER=1 to include the graphics-session regression test.
"""

import os

import mujoco
import numpy as np
import pytest

import robosuite as suite
from robosuite.utils.binding_utils import MjSim


@pytest.mark.parametrize("kind,nq,nv", [("hinge", 1, 1), ("slide", 1, 1), ("ball", 4, 3), ("free", 7, 6)])
def test_joint_addresses(kind, nq, nv):
    sim = MjSim.from_xml_string(
        f'<mujoco><worldbody><body><joint name="j" type="{kind}"/><geom size=".1"/></body></worldbody></mujoco>'
    )
    assert sim.model.get_joint_qpos_addr("j") == (0 if nq == 1 else (0, nq))
    assert sim.model.get_joint_qvel_addr("j") == (0 if nv == 1 else (0, nv))


@pytest.mark.parametrize("task", ["Lift", "Stack", "Door"])
def test_control_reset_and_mass_matrix(task):
    np.random.seed(0)
    env = suite.make(
        task, robots="Panda", has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, horizon=30
    )
    try:
        for _ in range(2):
            env.reset()
            initial = env.sim.data.qpos.copy()
            for step in range(30):
                action = np.zeros(env.action_dim)
                action[0] = 0.15 * np.sin(step / 5)
                action[-1] = -1
                _, _, done, _ = env.step(action)
                assert np.isfinite(env.sim.data.qpos).all()
                assert np.isfinite(env.sim.data.qvel).all()
                assert done == (step == 29)
            assert np.linalg.norm(env.sim.data.qpos - initial) > 1e-4
            controller = env.robots[0].part_controllers["right"]
            controller.update(force=True)
            # Validate the controller matrix against independent M*v operations.
            nv = env.sim.model.nv
            dense = np.empty((nv, nv))
            for i in range(nv):
                unit = np.zeros(nv)
                unit[i] = 1
                result = np.empty(nv)
                mujoco.mj_mulM(env.sim.model._model, env.sim.data._data, result, unit)
                dense[:, i] = result
            indices = controller.qvel_index
            np.testing.assert_allclose(controller.mass_matrix, dense[np.ix_(indices, indices)], atol=1e-10)
            assert np.linalg.eigvalsh(controller.mass_matrix).min() > 0
    finally:
        env.close()


@pytest.mark.skipif(os.environ.get("ROBOSUITE_TEST_RENDER") != "1", reason="requires a graphics session")
def test_render_after_repeated_reset():
    env = suite.make("Lift", robots="Panda", has_renderer=False, has_offscreen_renderer=True, use_camera_obs=False)
    try:
        for _ in range(3):
            env.reset()
            frames = [env.sim.render(width=320, height=240, camera_name="agentview", depth=True) for _ in range(2)]
            for rgb, depth in frames:
                assert rgb.shape == (240, 320, 3)
                assert np.ptp(rgb) > 20
                assert np.isfinite(depth).all()
                assert (depth >= 0).all() and (depth <= 1).all()
            np.testing.assert_array_equal(frames[0][0], frames[1][0])
            np.testing.assert_array_equal(frames[0][1], frames[1][1])
    finally:
        env.close()
