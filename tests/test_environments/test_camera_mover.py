"""Regression tests for preserving camera calibration when attaching a mocap body."""

import numpy as np
import pytest

import robosuite
from robosuite.controllers import load_composite_controller_config
from robosuite.utils.binding_utils import MjSim
from robosuite.utils.camera_utils import CameraMover, get_camera_intrinsic_matrix


@pytest.mark.parametrize(
    "defaults, camera_params",
    [
        ("", 'pos="0 0 2" quat="0.70710678 0.70710678 0 0" fovy="75" ipd="0.08"'),
        (
            "",
            'pos="0 0 2" quat="0.70710678 0.70710678 0 0" resolution="640 480" '
            'sensorsize="0.0064 0.0048" focal="0.004 0.0042" principal="0.0003 -0.0002"',
        ),
        (
            '<default><default class="wide"><camera fovy="80"/></default></default>',
            'class="wide" pos="1 2 3" quat="0.70710678 0.70710678 0 0"',
        ),
        ("", 'fovy="65"'),
        ("", 'pos="0 0 2" quat="0.70710678 0.70710678 0 0"'),
    ],
    ids=["fovy", "calibrated_sensor", "defaults_class", "identity_pose", "default_fovy"],
)
def test_movable_camera_preserves_calibration(defaults, camera_params):
    xml = f'<mujoco>{defaults}<worldbody><camera name="cam" {camera_params}/></worldbody></mujoco>'
    sim = MjSim.from_xml_string(xml)
    sim.forward()
    original_pos = sim.data.cam_xpos[0].copy()
    original_mat = sim.data.cam_xmat[0].copy()
    fields = ("cam_fovy", "cam_ipd", "cam_resolution", "cam_sensorsize", "cam_intrinsic")
    original_calibration = {field: getattr(sim.model._model, field).copy() for field in fields}

    # This is the same canonical MJCF used by CameraMover.__init__.
    mover = CameraMover.__new__(CameraMover)
    mover.mover_body_name = "cam_cameramover"
    modified = mover.modify_xml_for_camera_movement(sim.model.get_xml(), "cam")
    moved_sim = MjSim.from_xml_string(modified)
    moved_sim.forward()

    np.testing.assert_allclose(moved_sim.data.cam_xpos[0], original_pos, atol=1e-6)
    np.testing.assert_allclose(moved_sim.data.cam_xmat[0], original_mat, atol=1e-6)
    for field in fields:
        np.testing.assert_allclose(getattr(moved_sim.model._model, field), original_calibration[field])

    offset = np.array([0.1, -0.2, 0.3])
    moved_sim.data.set_mocap_pos(mover.mover_body_name, original_pos + offset)
    moved_sim.forward()
    np.testing.assert_allclose(moved_sim.data.cam_xpos[0], original_pos + offset, atol=1e-6)
    np.testing.assert_allclose(moved_sim.data.cam_xmat[0], original_mat, atol=1e-6)
    for field in fields:
        np.testing.assert_allclose(getattr(moved_sim.model._model, field), original_calibration[field])


def test_camera_mover_preserves_lift_camera_intrinsics():
    env = robosuite.make(
        "Lift",
        robots=["Panda"],
        controller_configs=load_composite_controller_config(controller="BASIC"),
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
    )
    try:
        env.reset()
        camera_name = "agentview"
        cam_id = env.sim.model.camera_name2id(camera_name)
        env.sim.model.cam_fovy[cam_id] = 75.0
        intrinsics = get_camera_intrinsic_matrix(env.sim, camera_name, 480, 640)

        mover = CameraMover(env, camera=camera_name)
        cam_id = env.sim.model.camera_name2id(camera_name)
        np.testing.assert_allclose(get_camera_intrinsic_matrix(env.sim, camera_name, 480, 640), intrinsics)

        pos, _ = mover.get_camera_pose()
        target = pos.copy() + np.array([0.1, 0.0, 0.0])
        mover.set_camera_pose(pos=target)
        np.testing.assert_allclose(env.sim.data.cam_xpos[cam_id], target)
    finally:
        env.close()
