"""
Tests that the Tiago model's base, torso and head links have physically plausible inertias.

Every link used to carry the placeholder ``diaginertia="0.4 0.4 0.4"`` whatever its mass, so a
0.05 kg caster had 0.4 kg*m^2, as if its mass sat about three metres from its centre. The base,
torso and head inertias now come from PAL Robotics' TIAGo++ description, and each of these links'
radius of gyration is well under the robot's size. The arm links (arm_{left,right}_1..6) are left
out here: their left-arm frames are mirrored relative to the right arm, so they need their own
treatment.
"""

import re

import numpy as np

from robosuite.models.robots import Tiago

ARM_LINK = re.compile(r"arm_(left|right)_[1-6]_link$")


def test_tiago_body_inertias_are_plausible():
    model = Tiago().get_model(mode="mujoco")
    checked = 0
    for b in range(1, model.nbody):
        mass = model.body_mass[b]
        name = model.body(b).name
        if mass < 0.01 or ARM_LINK.search(name):
            continue
        inertia = model.body_inertia[b]
        assert not np.allclose(inertia, 0.4), f"{name}: placeholder inertia"
        # radius of gyration about the largest principal axis
        radius = np.sqrt(inertia.max() / mass)
        assert radius < 0.3, f"{name}: {mass:.3f} kg with inertia {inertia} (radius of gyration {radius:.2f} m)"
        checked += 1
    assert checked >= 10, f"only {checked} links checked"


if __name__ == "__main__":
    test_tiago_body_inertias_are_plausible()
    print("Tiago body inertia test completed.")
