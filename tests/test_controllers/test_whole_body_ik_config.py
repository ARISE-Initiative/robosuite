"""
Tests WholeBodyIK configuration forwarding to IKSolver.
"""

import ctypes
import importlib.util
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


def _ensure_stub_deps(monkeypatch):
    """Install lightweight stubs for optional runtime packages if unavailable."""
    for mod_name in ("termcolor", "cv2", "h5py", "pynput", "hid", "numba"):
        if importlib.util.find_spec(mod_name) is None and mod_name not in sys.modules:
            stub = types.ModuleType(mod_name)
            if mod_name == "termcolor":
                stub.colored = lambda text, *args, **kwargs: text
            elif mod_name == "numba":
                stub.jit = lambda *args, **kwargs: lambda fn: fn
            monkeypatch.setitem(sys.modules, mod_name, stub)

    if importlib.util.find_spec("mujoco") is None and "mujoco" not in sys.modules:
        mujoco_mod = types.ModuleType("mujoco")
        mujoco_mod.MjModel = MagicMock
        mujoco_mod.MjData = MagicMock
        mujoco_mod.__file__ = ""
        mujoco_viewer_mod = types.ModuleType("mujoco.viewer")
        mujoco_mod.viewer = mujoco_viewer_mod
        monkeypatch.setitem(sys.modules, "mujoco", mujoco_mod)
        monkeypatch.setitem(sys.modules, "mujoco.viewer", mujoco_viewer_mod)
        monkeypatch.setattr(ctypes, "WinDLL", MagicMock())


@pytest.mark.parametrize(
    "ik_config, expected_repr, expected_type",
    [
        ({"ik_input_type": "relative"}, "relative", "relative"),
        ({"ik_input_type": "delta"}, "relative", "delta"),
        ({"ik_input_action_repr": "relative_pose", "ik_input_type": "relative"}, "relative_pose", "relative"),
        ({}, "absolute", "absolute"),
    ],
)
def test_whole_body_ik_forwards_input_action_repr(monkeypatch, ik_config, expected_repr, expected_type):
    """Verify WholeBodyIK forwards input_action_repr and defaults input_type to absolute."""
    _ensure_stub_deps(monkeypatch)
    from robosuite.controllers.composite.composite_controller import WholeBodyIK

    model = MagicMock()
    model.nv = 7
    model.site.side_effect = lambda name: SimpleNamespace(id=0)
    model.joint.side_effect = lambda name: SimpleNamespace(id=0)

    sim = SimpleNamespace(
        model=SimpleNamespace(_model=model),
        data=SimpleNamespace(_data=MagicMock()),
    )
    robot_model = SimpleNamespace(arms=["right"])

    controller = WholeBodyIK(sim=sim, robot_model=robot_model, grippers={})
    controller.part_controllers = {
        "right": SimpleNamespace(joint_names=["robot0_joint1"]),
    }
    controller.composite_controller_specific_config = {
        "actuation_part_names": ["right"],
        "nullspace_joint_weights": {},
        "ref_name": ["gripper0_right_grip_site"],
        **ik_config,
    }

    controller._init_joint_action_policy()

    assert controller.joint_action_policy.input_action_repr == expected_repr
    assert controller.joint_action_policy.input_type == expected_type
