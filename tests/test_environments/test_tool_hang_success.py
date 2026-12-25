"""
Regression tests for ToolHang success semantics (issue #883, part 1).

The existing success predicate is purely geometric and instantaneous: it
credits a pose once the tool hole is more than 5% along the hook, even when
the wrench is still moving quickly during a drop. These tests teleport the
frame and wrench to a MuJoCo state that satisfies all five existing geometry/
contact checks, then distinguish a moving transient credit from a stationary
hang using the free-joint velocity.

Run from the repository root with:

    python -m pytest tests/test_environments/test_tool_hang_success.py -q
"""

import numpy as np

import robosuite as suite

# Deterministic headless setup: ToolHang / Panda / seed=42. The following
# qpos values teleport the free frame and wrench directly to a state where
# _check_frame_assembled() and _check_tool_on_frame() both return True.
FRAME_POS = np.array([-0.125259255, 0.053323333, 0.92045])
FRAME_QUAT_WXYZ = np.array([0.991444861, 0.0, 0.0, -0.130526192])

TOOL_POS = np.array([-0.111473142, 0.076761958, 0.910354211])
TOOL_QUAT_WXYZ = np.array([0.707106781, 0.183012702, 0.683012702, 0.0])

# Reproduces the downward/backward motion measured at the first transient
# credit in the MuJoCo reproduction trace (~0.41 m/s linear speed).
MOVING_TOOL_QVEL = np.array([0.10, 0.0, -0.40, 0.0, 0.0, 0.0])


def _make_env():
    """Create the same headless ToolHang configuration used by the repro."""
    return suite.make(
        env_name="ToolHang",
        robots="Panda",
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        use_object_obs=True,
        control_freq=20,
        horizon=1000,
        ignore_done=True,
        hard_reset=False,
        seed=42,
    )


def _teleport_free_joint(env, joint_name, xyz, quat_wxyz, qvel=None):
    """Set a free joint's qpos/qvel and recompute MuJoCo contacts."""
    qpos = env.sim.data.get_joint_qpos(joint_name).copy()
    qpos[:3] = np.asarray(xyz, dtype=float)
    qpos[3:7] = np.asarray(quat_wxyz, dtype=float)
    env.sim.data.set_joint_qpos(joint_name, qpos)

    joint_id = env.sim.model.joint_name2id(joint_name)
    dof_adr = env.sim.model.jnt_dofadr[joint_id]
    if qvel is None:
        qvel = np.zeros(6)
    env.sim.data.qvel[dof_adr : dof_adr + 6] = np.asarray(qvel, dtype=float)
    env.sim.forward()
    return dof_adr


def _prepare_credited_pose(env, moving):
    """Reset and place the objects in a geometry-passing ToolHang state."""
    env.reset()

    frame_joint = env.frame.joints[0]
    _teleport_free_joint(env, frame_joint, FRAME_POS, FRAME_QUAT_WXYZ)
    assert env._check_frame_assembled()

    tool_joint = env.tool.joints[0]
    qvel = MOVING_TOOL_QVEL if moving else np.zeros(6)
    tool_dof_adr = _teleport_free_joint(env, tool_joint, TOOL_POS, TOOL_QUAT_WXYZ, qvel)

    # Guard the test setup itself: all pre-existing geometric criteria pass.
    assert env._check_frame_assembled()
    assert env._check_tool_on_frame()
    return tool_dof_adr


def test_fast_moving_transient_credit_is_not_success():
    """A wrench still dropping through the 5% insertion point must not count."""
    env = _make_env()
    try:
        tool_dof_adr = _prepare_credited_pose(env, moving=True)
        linear_speed = float(np.linalg.norm(env.sim.data.qvel[tool_dof_adr : tool_dof_adr + 3]))
        assert linear_speed > 0.10

        assert not env._check_success()
    finally:
        env.close()


def test_stationary_hanging_tool_is_success():
    """The same contact/geometry state counts once the wrench is stationary."""
    env = _make_env()
    try:
        _prepare_credited_pose(env, moving=False)

        assert env._check_success()
    finally:
        env.close()
