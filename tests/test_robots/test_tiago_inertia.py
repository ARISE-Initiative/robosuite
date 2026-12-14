"""
Tests that the Tiago model's links have physically plausible inertias.

Every link used to carry the placeholder ``diaginertia="0.4 0.4 0.4"`` whatever its mass, so a
0.05 kg caster or the 0.37 kg wrist had 0.4 kg*m^2, as if its mass sat about a metre or more from
its centre. The inertias now come from PAL Robotics' TIAGo++ description, and every link's
radius of gyration is well under the robot's size.
"""

import numpy as np

from robosuite.models.robots import Tiago


def test_tiago_link_inertias_are_plausible():
    model = Tiago().get_model(mode="mujoco")
    for b in range(1, model.nbody):
        mass = model.body_mass[b]
        if mass < 0.01:
            continue
        name = model.body(b).name
        inertia = model.body_inertia[b]
        assert not np.allclose(inertia, 0.4), f"{name}: placeholder inertia"
        # radius of gyration about the largest principal axis
        radius = np.sqrt(inertia.max() / mass)
        assert radius < 0.3, f"{name}: {mass:.3f} kg with inertia {inertia} (radius of gyration {radius:.2f} m)"


if __name__ == "__main__":
    test_tiago_link_inertias_are_plausible()
    print("Tiago inertia test completed.")
