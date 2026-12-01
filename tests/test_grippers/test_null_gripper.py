"""
Tests that the NullGripper MJCF model has zero mass and inertia.
"""

import pathlib
import xml.etree.ElementTree as ET


def test_null_gripper_zero_inertial():
    """Verify NullGripper XML defines zero mass and zero diagonal inertia."""
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    grippers_dir = repo_root / "robosuite" / "models" / "assets" / "grippers"
    xml_path = grippers_dir / "null_gripper.xml"
    tree = ET.parse(xml_path)
    root = tree.getroot()

    inertials = root.findall(".//inertial")
    assert len(inertials) > 0
    for inertial in inertials:
        mass = float(inertial.get("mass"))
        diaginertia = [float(x) for x in inertial.get("diaginertia").split()]
        assert mass == 0.0
        assert diaginertia == [0.0, 0.0, 0.0]
