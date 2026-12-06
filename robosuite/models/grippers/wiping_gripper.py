"""
Gripper without fingers to wipe a surface
"""
import mujoco

from robosuite.models.grippers.gripper_model import GripperModel
from robosuite.utils.mjcf_utils import xml_path_completion


class WipingGripper(GripperModel):
    """
    A Wiping Gripper with no actuation and enabled with sensors to detect contact forces

    Args:
        idn (int or str): Number or some other unique identification string for this gripper instance
    """

    def __init__(self, idn=0):
        super().__init__(xml_path_completion("grippers/wiping_gripper.xml"), idn=idn)

        if tuple(map(int, mujoco.__version__.split(".")[:2])) >= (4, 1):
            # Per-geom solmix was removed in 4.1. Use the engine's default
            # solver mixing while retaining pad friction and contact priority.
            for geom in self.worldbody.iterfind(".//geom[@solmix]"):
                del geom.attrib["solmix"]

    def format_action(self, action):
        return action

    @property
    def init_qpos(self):
        return None

    @property
    def _important_geoms(self):
        return {
            "left_finger": [],
            "right_finger": [],
            "left_fingerpad": [],
            "right_fingerpad": [],
            "corners": ["wiping_corner1", "wiping_corner2", "wiping_corner3", "wiping_corner4"],
        }
