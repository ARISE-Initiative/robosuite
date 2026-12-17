"""
Tests that the Panda arm and the Panda gripper have physically possible inertials.

Every mass element of a rigid body lies within the body's own geometry, so its radius of gyration
sqrt(I_max / m) cannot exceed the largest distance from its center of mass to its geoms. Placeholder
inertias break this (e.g. a 10 g fingertip with 0.01 kg m^2 has a 1 m radius of gyration), and MuJoCo's
fluid model then turns them into meter-sized drag boxes.
"""
import numpy as np

from robosuite.models.grippers import PandaGripper
from robosuite.models.robots import Panda


def _check_radius_of_gyration(model):
    m = model.get_model(mode="mujoco")
    for b in range(1, m.nbody):
        geoms = np.flatnonzero(m.geom_bodyid == b)
        if m.body_mass[b] <= 0 or geoms.size == 0:
            continue
        k = np.sqrt(m.body_inertia[b].max() / m.body_mass[b])
        r = max(np.linalg.norm(m.geom_pos[g] - m.body_ipos[b]) + m.geom_rbound[g] for g in geoms)
        assert k <= r, f"{m.body(b).name}: radius of gyration {k:.3f} m exceeds body extent {r:.3f} m"


def test_panda_inertials():
    _check_radius_of_gyration(Panda())
    _check_radius_of_gyration(PandaGripper())


if __name__ == "__main__":
    test_panda_inertials()
    print("Panda inertial tests completed.")
