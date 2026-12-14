"""Check Tiago arm mass properties and their compiled body-frame orientation."""

import mujoco
import numpy as np

from robosuite.models.robots import Tiago

# PAL tiago_robot 734095ca1844d989c50033833b90c44f6a9264b1, reflect=+1,
# wrist-2017. Order: Ixx, Iyy, Izz, Ixy, Ixz, Iyz. See docs/modeling/tiago_inertia.md.
ARM_PROPERTIES = [
    (1.563428, [0.061191, -0.022397, -0.012835], [0.002471, 0.006132, 0.006704, 0.001809, -0.001202, 0.000494]),
    (1.800397, [0.030432, 0.000229, -0.005942], [0.001809, 0.004333, 0.004341, 0.000015, 0.000254, 0.000014]),
    (1.8, [0.007418, -0.004361, -0.134194], [0.019541, 0.019936, 0.002864, -0.000105, -0.001717, 0.000852]),
    (1.432697, [-0.095658, 0.014666, 0.018133], [0.002040, 0.008424, 0.008686, 0.000725, -0.001150, -0.000204]),
    (
        0.9359143689,
        [0.001078, -0.000151, -0.077173],
        [0.001036187977, 0.000794527176366096, 0.000439831229979178, 1.0622321e-7, 1.9920336e-6, -2.56396106998404e-7],
    ),
    (
        0.30275767222,
        [-0.000153, -0.003122, 0.000183],
        [
            3.29233557e-5,
            3.85334410118923e-5,
            3.33282849168039e-5,
            6.31537395e-8,
            -4.567124912e-11,
            -2.01613082836742e-7,
        ],
    ),
]
LEFT_AXES = [[1, -1, -1], [1, 1, -1], [1, 1, -1], [-1, -1, -1], [-1, -1, -1], [-1, 1, 1]]


def test_tiago_arm_inertias_in_body_frames():
    robot = Tiago()
    model = robot.get_model(mode="mujoco")
    for link, (mass, com, values) in enumerate(ARM_PROPERTIES, start=1):
        xx, yy, zz, xy, xz, yz = values
        reference = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
        for side in ("right", "left"):
            axes = np.ones(3) if side == "right" else np.array(LEFT_AXES[link - 1])
            transform = np.diag(axes)
            body = model.body(f"{robot.naming_prefix}arm_{side}_{link}_link")
            np.testing.assert_allclose(body.mass, mass, rtol=1e-12)
            np.testing.assert_allclose(body.ipos, transform @ com, rtol=1e-12, atol=1e-12)
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, body.iquat)
            rotation = rotation.reshape(3, 3)
            # Principal moments alone cannot detect incorrect products of inertia.
            tensor = rotation @ np.diag(body.inertia) @ rotation.T
            np.testing.assert_allclose(tensor, transform @ reference @ transform.T, rtol=1e-5, atol=1e-9)
            node = robot.root.find(f".//body[@name='{body.name}']")
            mesh = robot.root.find(f"./asset/mesh[@name='{node.find('geom').get('mesh')}']")
            np.testing.assert_array_equal(np.fromstring(mesh.get("scale", "1 1 1"), sep=" "), axes)
