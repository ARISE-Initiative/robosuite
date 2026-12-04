import numpy as np

from robosuite.models.robots.manipulators.manipulator_model import ManipulatorModel
from robosuite.utils.mjcf_utils import xml_path_completion


class SO101(ManipulatorModel):
    """
    SO-101 is a low-cost, 3D-printed 5-DOF arm designed by TheRobotStudio and Hugging Face.

    The model is adapted from the MuJoCo model in https://github.com/TheRobotStudio/SO-ARM100 (Apache-2.0)
    and uses the same joint names and zero positions as LeRobot ("new calibration"). The arm is meant to be
    clamped to the table it works on, so it has no mount and stands on the table top.

    Args:
        idn (int or str): Number or some other unique identification string for this robot instance
    """

    arms = ["right"]

    def __init__(self, idn=0):
        super().__init__(xml_path_completion("robots/so101/robot.xml"), idn=idn)

    @property
    def default_base(self):
        return "NullMount"

    @property
    def default_gripper(self):
        return {"right": "SO101Gripper"}

    @property
    def default_controller_config(self):
        return {"right": "default_so101"}

    @property
    def init_qpos(self):
        # Jaws pointing straight down, 6 cm above the table and 20 cm in front of the base
        return np.array([0.0, -0.38, 0.51, 1.44, 0.0])

    @property
    def base_xpos_offset(self):
        # The arm reaches about 0.3 m, so on tables it stands on the table top (0.8 m high in the table
        # environments), 0.2 m behind the table center where these environments place their objects.
        return {
            "bins": (-0.2, -0.1, 0.8),
            "empty": (-0.6, 0, 0),
            "table": lambda table_length: (-0.2, 0, 0.8),
        }

    @property
    def top_offset(self):
        return np.array((0, 0, 0.3))

    @property
    def _horizontal_radius(self):
        return 0.4

    @property
    def arm_type(self):
        return "single"
