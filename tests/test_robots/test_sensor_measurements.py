"""Check named sensor readings in a MuJoCo model with mixed sensor widths."""

import numpy as np
import pytest

from robosuite.robots import FixedBaseRobot
from robosuite.utils.binding_utils import MjSim


@pytest.fixture
def sim():
    sim = MjSim.from_xml_string(
        """
        <mujoco>
            <worldbody>
                <body name="link" pos="1 2 3">
                    <joint name="slide" type="slide" axis="0 0 1"/>
                    <geom type="sphere" size="0.02"/>
                </body>
            </worldbody>
            <sensor>
                <framepos name="position" objtype="body" objname="link"/>
                <jointpos name="displacement" joint="slide"/>
                <framequat name="orientation" objtype="body" objname="link"/>
            </sensor>
        </mujoco>
        """
    )
    sim.data.qpos[0] = 0.25
    sim.forward()
    return sim


def test_named_sensors_use_data_addresses(sim):
    np.testing.assert_array_equal(sim.data.get_sensor("position"), [1, 2, 3.25])
    displacement = sim.data.get_sensor("displacement")
    assert np.isscalar(displacement)
    assert displacement == 0.25
    np.testing.assert_array_equal(sim.data.get_sensor("orientation"), [1, 0, 0, 0])
    with pytest.raises(ValueError, match="missing"):
        sim.data.get_sensor("missing")


def test_robot_sensor_measurements_are_independent_vectors(sim):
    robot = FixedBaseRobot("Panda")
    robot.reset_sim(sim)
    position = robot.get_sensor_measurement("position")
    displacement = robot.get_sensor_measurement("displacement")

    sim.data.qpos[0] = 0.5
    sim.forward()
    np.testing.assert_array_equal(position, [1, 2, 3.25])
    np.testing.assert_array_equal(displacement, [0.25])
    np.testing.assert_array_equal(robot.get_sensor_measurement("position"), [1, 2, 3.5])
