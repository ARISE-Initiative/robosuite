"""
Regression tests for NutAssembly task success checking (issue #883).

A nut sitting on its peg must NOT be counted as placed while the robot
gripper is still grasping its handle. Prior to the fix, "released" was
proxied by gripper-to-nut-center distance (``r_reach < 0.6``, i.e. gripper
more than ~4.24 cm away), but the handle sits ~5.4 cm from the nut center,
so a gripper still holding the handle satisfies the proxy and inflates
``objects_on_pegs`` (and therefore sparse reward and task success).

The tests below build a held-on-peg state headlessly by:
  1. teleporting the square nut onto its peg with the handle facing the
     robot, via its free joint,
  2. servoing the (open) gripper to the handle with the default OSC
     position servo, re-pinning the nut each step,
  3. closing the finger joints slightly so both fingerpads statically
     touch the handle (contacts are computed by ``sim.forward()``).

Run with:
    python -m pytest tests/test_environments/test_nut_assembly_success.py -q
"""

import numpy as np

import robosuite as suite
from robosuite.utils import transform_utils as T

# Nut height when resting on the peg, and how far above the handle site the
# gripper site servos to so the fingerpads surround the handle.
NUT_ON_PEG_Z = 0.845
GRASP_Z_OFFSET = 0.01

# Finger joint angles: squeeze for the static grasp (both fingerpads touching
# the handle), fully open for the released case (Panda finger joint range is
# [0, 0.04] / [-0.04, 0]).
SQUEEZE_Q = 0.012
OPEN_Q = 0.04

# Convergence tolerance (m) for the gripper servo.
SERVO_TOL = 0.003


def _make_env():
    """Create a headless NutAssemblySquare environment."""
    return suite.make(
        env_name="NutAssemblySquare",
        robots="Panda",
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        control_freq=20,
        horizon=1000,
        ignore_done=True,
        hard_reset=False,
        seed=42,
    )


def _pin_nut_on_peg(env):
    """Teleport the square nut onto its peg, handle facing the robot."""
    nut = env.nuts[0]
    peg_pos = np.array(env.sim.data.body_xpos[env.peg1_body_id])
    joint = nut.joints[0]
    qpos = env.sim.data.get_joint_qpos(joint).copy()
    qpos[:3] = [peg_pos[0], peg_pos[1], NUT_ON_PEG_Z]
    qpos[3:7] = [0.0, 0.0, 0.0, 1.0]  # 180 degrees about z, (w, x, y, z)
    env.sim.data.set_joint_qpos(joint, qpos)
    joint_id = env.sim.model.joint_name2id(joint)
    dof_adr = env.sim.model.jnt_dofadr[joint_id]
    env.sim.data.qvel[dof_adr : dof_adr + 6] = 0.0
    env.sim.forward()
    return nut


def _servo_gripper_to_handle(env):
    """Servo the gripper site to the nut handle, keeping the nut pinned."""
    nut = _pin_nut_on_peg(env)
    handle_pos = np.array(env.sim.data.site_xpos[env.sim.model.site_name2id(nut.important_sites["handle"])])
    target_pos = handle_pos + np.array([0.0, 0.0, GRASP_Z_OFFSET])
    arm = env.robots[0].arms[0]

    def eef_pos():
        return np.array(env.sim.data.site_xpos[env.robots[0].eef_site_id[arm]])

    for _ in range(300):
        err_world = target_pos - eef_pos()
        if np.linalg.norm(err_world) < SERVO_TOL:
            break
        # The default OSC takes deltas in the robot base frame; rotate the
        # world-frame error into the base frame. Actions are normalized to
        # [-1, 1] and scaled by the controller's output_max (~5 cm/step).
        root_body = env.robots[0].robot_model.root_body
        base_quat = np.array(env.sim.model.body_quat[env.sim.model.body_name2id(root_body)])
        base_rot_mat = T.quat2mat(T.convert_quat(base_quat, to="xyzw"))
        dpos = np.clip(2.0 * (base_rot_mat.T @ err_world), -1.0, 1.0)
        env.step(np.concatenate([dpos, [0.0, 0.0, 0.0, 1.0]]))  # keep gripper open
        _pin_nut_on_peg(env)

    residual = np.linalg.norm(target_pos - eef_pos())
    assert residual < 0.01, "gripper servo did not converge (residual {:.4f} m)".format(residual)
    return nut


def _set_finger_qpos(env, q):
    """Set both gripper finger joints to +-q and refresh derived quantities."""
    arm = env.robots[0].arms[0]
    finger_joints = sorted(env.robots[0].gripper[arm].joints)
    assert len(finger_joints) == 2, "expected two finger joints, got {}".format(finger_joints)
    env.sim.data.set_joint_qpos(finger_joints[0], q)
    env.sim.data.set_joint_qpos(finger_joints[1], -q)
    env.sim.forward()


def test_held_on_peg_nut_is_not_counted_as_placed():
    """A nut grasped by its handle on the peg must not count as placed (#883)."""
    env = _make_env()
    try:
        env.reset()
        nut = _servo_gripper_to_handle(env)
        _set_finger_qpos(env, SQUEEZE_Q)

        obj_pos = np.array(env.sim.data.body_xpos[env.obj_body_id[nut.name]])
        arm = env.robots[0].arms[0]
        dist = np.linalg.norm(np.array(env.sim.data.site_xpos[env.robots[0].eef_site_id[arm]]) - obj_pos)
        # Preconditions: the nut is on its peg, both fingerpads touch it, and
        # the gripper is far enough from the nut center that the old
        # distance-only release proxy (r_reach < 0.6) is satisfied.
        assert env.on_peg(obj_pos, 0)
        assert env._check_grasp(gripper=env.robots[0].gripper, object_geoms=nut.contact_geoms)
        assert 1 - np.tanh(10.0 * dist) < 0.6

        assert not env._check_success()
        assert env.objects_on_pegs[0] == 0
    finally:
        env.close()


def test_released_on_peg_nut_is_counted_as_placed():
    """The same nut on the peg counts once the gripper lets go of the handle."""
    env = _make_env()
    try:
        env.reset()
        nut = _servo_gripper_to_handle(env)
        _set_finger_qpos(env, OPEN_Q)

        assert not env._check_grasp(gripper=env.robots[0].gripper, object_geoms=nut.contact_geoms)
        assert env._check_success()
        assert env.objects_on_pegs[0] == 1
    finally:
        env.close()
