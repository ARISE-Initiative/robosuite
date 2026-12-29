"""Check camera projection against MuJoCo's native perspective frustum."""

import mujoco
import numpy as np
import pytest

from robosuite.utils.binding_utils import MjSim
from robosuite.utils.camera_utils import (
    get_camera_intrinsic_matrix,
    get_camera_transform_matrix,
    project_points_from_world_to_camera,
)


@pytest.fixture
def camera_sim():
    sim = MjSim.from_xml_string(
        """
        <mujoco>
          <worldbody>
            <camera name="fov" fovy="60" resolution="320 240"/>
            <camera name="physical" resolution="320 240" sensorsize=".032 .024"
                    focal=".025 .018" principal=".0025 -.0015"/>
            <camera name="pixels" resolution="320 240" sensorsize=".032 .024"
                    focalpixel="250 180" principalpixel="25 -15"/>
            <geom type="sphere" pos="0 0 -2" size=".1"/>
          </worldbody>
        </mujoco>
        """
    )
    sim.forward()
    return sim


@pytest.mark.parametrize("camera_name", ["fov", "physical", "pixels"])
@pytest.mark.parametrize("width,height", [(320, 240), (640, 480), (400, 200)])
def test_intrinsics_match_mujoco_frustum(camera_sim, camera_name, width, height):
    model, data = camera_sim.model._model, camera_sim.data._data
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
    camera.fixedcamid = camera_sim.model.camera_name2id(camera_name)
    scene = mujoco.MjvScene(model, maxgeom=100)
    mujoco.mjv_updateScene(
        model,
        data,
        mujoco.MjvOption(),
        mujoco.MjvPerturb(),
        camera,
        mujoco.mjtCatBit.mjCAT_ALL,
        scene,
    )
    frustum = scene.camera[0]
    half_width = frustum.frustum_width or (frustum.frustum_top - frustum.frustum_bottom) * width / (2 * height)
    left = frustum.frustum_center - half_width
    right = frustum.frustum_center + half_width
    top, bottom = frustum.frustum_top, frustum.frustum_bottom

    # Camera looks down -Z; native frustum coordinates point right and up.
    # Convert near-plane intersections to top-left-origin image coordinates.
    points = np.array([[0.0, 0.0, -2.0], [0.25, 0.1, -2.0], [-0.2, -0.2, -2.0]])
    near_xy = points[:, :2] * frustum.frustum_near / -points[:, 2:]
    expected = np.column_stack(
        (width * (near_xy[:, 0] - left) / (right - left), height * (top - near_xy[:, 1]) / (top - bottom))
    )

    transform = get_camera_transform_matrix(camera_sim, camera_name, height, width)
    projected = np.column_stack((points, np.ones(len(points)))) @ transform.T
    projected = projected[:, :2] / projected[:, 2:3]
    np.testing.assert_allclose(projected, expected, atol=1e-4)
    # The public point-projection helper returns rounded (row, column) pixels.
    pixels = project_points_from_world_to_camera(points, transform, height, width)
    np.testing.assert_allclose(pixels, expected[:, ::-1], atol=0.5001, rtol=0)


def test_intrinsics_keep_default_fov(camera_sim):
    f = 240 / (2 * np.tan(np.deg2rad(60) / 2))
    np.testing.assert_allclose(
        get_camera_intrinsic_matrix(camera_sim, "fov", 240, 400),
        [[f, 0, 200], [0, f, 120], [0, 0, 1]],
    )
