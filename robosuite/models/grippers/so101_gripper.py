"""
Gripper for the SO-101 arm (one fixed jaw and one moving jaw driven by an STS3215 servo).
"""
import numpy as np

from robosuite.models.grippers.gripper_model import GripperModel
from robosuite.utils.mjcf_utils import xml_path_completion


class SO101GripperBase(GripperModel):
    """
    Jaw assembly of the SO-101 arm from TheRobotStudio and Hugging Face.

    Args:
        idn (int or str): Number or some other unique identification string for this gripper instance
    """

    def __init__(self, idn=0):
        super().__init__(xml_path_completion("grippers/so101_gripper.xml"), idn=idn)

    def format_action(self, action):
        return action

    @property
    def init_qpos(self):
        # Halfway between the closed (-0.17 rad) and fully open (1.75 rad) jaw positions
        return np.array([0.785])

    @property
    def _important_geoms(self):
        return {
            "left_finger": ["fixed_jaw_collision", "fixed_jaw_tip_collision"],
            "right_finger": ["moving_jaw_collision"],
            "left_fingerpad": ["fixed_jaw_tip_collision"],
            "right_fingerpad": ["moving_jaw_collision"],
        }


class SO101Gripper(SO101GripperBase):
    """
    Modifies SO101GripperBase to only take one action.
    """

    def format_action(self, action):
        """
        Maps continuous action into binary output
        -1 => open, 1 => closed

        The jaw actuator's control range goes from closed (low) to open (high), so closing moves the
        command towards -1.

        Args:
            action (np.array): gripper-specific action

        Raises:
            AssertionError: [Invalid action dimension size]
        """
        assert len(action) == self.dof
        self.current_action = np.clip(self.current_action - self.speed * np.sign(action), -1.0, 1.0)
        return self.current_action

    @property
    def speed(self):
        return 0.2

    @property
    def dof(self):
        return 1
