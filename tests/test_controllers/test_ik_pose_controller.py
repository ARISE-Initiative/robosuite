"""
Tests that InverseKinematicsController (IK_POSE) forwards absolute joint targets via set_qpos
and keeps the robot stationary on zero action.
"""

import ctypes
import importlib.util
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np


def _ensure_stub_deps(monkeypatch):
    """Install lightweight stubs for optional runtime packages and mock MuJoCo kinematics helpers."""
    for mod_name in ("termcolor", "cv2", "h5py", "pynput", "hid", "numba"):
        if mod_name not in sys.modules and importlib.util.find_spec(mod_name) is None:
            stub = types.ModuleType(mod_name)
            if mod_name == "termcolor":
                stub.colored = lambda text, *args, **kwargs: text
            elif mod_name == "numba":
                stub.jit = lambda *args, **kwargs: lambda fn: fn
            monkeypatch.setitem(sys.modules, mod_name, stub)

    if "mujoco" not in sys.modules and importlib.util.find_spec("mujoco") is None:
        mujoco_mod = types.ModuleType("mujoco")
        mujoco_mod.__file__ = ""
        mujoco_mod.MjModel = MagicMock
        mujoco_mod.MjData = MagicMock
        mujoco_viewer_mod = types.ModuleType("mujoco.viewer")
        mujoco_mod.viewer = mujoco_viewer_mod
        monkeypatch.setitem(sys.modules, "mujoco", mujoco_mod)
        monkeypatch.setitem(sys.modules, "mujoco.viewer", mujoco_viewer_mod)
        monkeypatch.setattr(ctypes, "WinDLL", MagicMock())

    import mujoco
    import robosuite.controllers.parts.arm.ik as ik_mod
    import robosuite.controllers.parts.controller as controller_mod

    def mj_fullM(_model, dst, _src):
        dst[:] = np.eye(dst.shape[0])

    def mj_jacSite(_model, _data, jacp, jacr, _site_id):
        jacp[:] = np.eye(3, jacp.shape[1])
        jacr[:] = np.eye(3, jacr.shape[1], k=3)

    def mju_mat2Quat(quat, _mat):
        quat[:] = np.array([1.0, 0.0, 0.0, 0.0])

    def mju_quat2Vel(vel, quat, _dt):
        vel[:] = 2.0 * quat[1:4]

    for target_mj in {mujoco, controller_mod.mujoco, ik_mod.mujoco}:
        monkeypatch.setattr(target_mj, "mj_fullM", mj_fullM, raising=False)
        monkeypatch.setattr(target_mj, "mj_jacSite", mj_jacSite, raising=False)
        monkeypatch.setattr(target_mj, "mju_mat2Quat", mju_mat2Quat, raising=False)
        monkeypatch.setattr(target_mj, "mju_quat2Vel", mju_quat2Vel, raising=False)


def _make_mock_sim(qpos):
    """Construct a minimal MjSim-like object for InverseKinematicsController tests."""
    dof = len(qpos)
    model = SimpleNamespace(
        nv=dof,
        _model=MagicMock(),
        joint_id2name=lambda idx: f"robot0_joint{idx}",
        site_name2id=lambda _name: 0,
    )
    data = SimpleNamespace(
        _data=MagicMock(),
        qpos=qpos.copy(),
        qvel=np.zeros(dof),
        qM=np.eye(dof),
        qfrc_bias=np.zeros(dof),
        site_xpos=np.zeros((1, 3)),
        site_xmat=np.eye(3).reshape(1, 9),
        get_site_xvelp=lambda _name: np.zeros(3),
        get_site_xvelr=lambda _name: np.zeros(3),
        get_site_jacp=lambda _name: np.eye(3, dof),
        get_site_jacr=lambda _name: np.eye(3, dof, k=3),
        site=lambda _name: SimpleNamespace(id=0),
    )
    return SimpleNamespace(model=model, data=data, forward=lambda: None)


def test_ik_pose_stays_stationary_on_zero_delta(monkeypatch):
    """Zero delta EEF command must keep goal_qpos at current joint positions and output zero torque."""
    _ensure_stub_deps(monkeypatch)
    from robosuite.controllers.parts.arm.ik import InverseKinematicsController

    q0 = np.array([0.0, np.pi / 16.0, 0.0, -np.pi / 2.0 - np.pi / 3.0, 0.0, np.pi - 0.2, np.pi / 4.0])
    sim = _make_mock_sim(q0)
    joint_indexes = {"joints": list(range(7)), "qpos": list(range(7)), "qvel": list(range(7))}
    actuator_range = (-87.0 * np.ones(7), 87.0 * np.ones(7))

    controller = InverseKinematicsController(
        sim=sim,
        ref_name="gripper0_right_grip_site",
        joint_indexes=joint_indexes,
        robot_name="Panda",
        actuator_range=actuator_range,
        ik_pos_limit=0.02,
        ik_ori_limit=0.05,
        lite_physics=False,
    )

    controller.set_goal(np.zeros(6))
    np.testing.assert_allclose(controller.goal_qpos, q0, atol=1e-6)

    torques = controller.run_controller()
    np.testing.assert_allclose(torques, np.zeros(7), atol=1e-6)


def test_ik_pose_interpolator_sets_absolute_joint_goal(monkeypatch):
    """Interpolated IK updates in run_controller must set absolute goal_qpos via set_qpos."""
    _ensure_stub_deps(monkeypatch)
    from robosuite.controllers.parts.arm.ik import InverseKinematicsController
    from robosuite.utils.traj_utils import LinearInterpolator

    q0 = np.array([0.0, 0.5, 0.0, -2.0, 0.0, 2.5, 0.785])
    sim = _make_mock_sim(q0)
    joint_indexes = {"joints": list(range(7)), "qpos": list(range(7)), "qvel": list(range(7))}
    actuator_range = (-87.0 * np.ones(7), 87.0 * np.ones(7))

    interp_pos = LinearInterpolator(ndim=3, controller_freq=20, policy_freq=20, ramp_ratio=1.0)
    interp_ori = LinearInterpolator(ndim=4, controller_freq=20, policy_freq=20, ramp_ratio=1.0, ori_interpolate="quat")

    controller = InverseKinematicsController(
        sim=sim,
        ref_name="gripper0_right_grip_site",
        joint_indexes=joint_indexes,
        robot_name="Panda",
        actuator_range=actuator_range,
        ik_pos_limit=0.02,
        ik_ori_limit=0.05,
        interpolator_pos=interp_pos,
        interpolator_ori=interp_ori,
        lite_physics=False,
    )

    controller.set_goal(np.zeros(6))
    controller.run_controller()
    np.testing.assert_allclose(controller.goal_qpos, q0, atol=1e-6)
