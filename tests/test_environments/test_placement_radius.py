"""Check upright placement bounds against the compiled collision meshes."""

import mujoco
import numpy as np
import pytest

from robosuite.utils.mjcf_utils import xml_path_completion


@pytest.mark.parametrize("name", ["bottle", "bread", "can", "cereal", "lemon", "milk"])
def test_placement_radius(name):
    model = mujoco.MjModel.from_xml_path(xml_path_completion(f"objects/{name}.xml"))
    radius = model.site("horizontal_radius_site").pos[0]
    for geom in np.flatnonzero(model.geom_group == 0):
        mesh = model.geom_dataid[geom]
        start = model.mesh_vertadr[mesh]
        vertices = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
        # Undo the compiler's mesh centering and alignment using the geom pose.
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, model.geom_quat[geom])
        points = vertices @ rotation.reshape(3, 3).T + model.geom_pos[geom]
        assert np.linalg.norm(points[:, :2], axis=1).max() <= radius
