"""
Checks that no object or gripper resists twisting more strongly than its own size allows.

MuJoCo's torsional friction coefficient is a length, the size of the contact patch. The torque that sliding friction can
give about a contact normal is at most (sliding coefficient) x (normal force) x (radius of the patch), and the radius of
the patch is at most the bounding radius of the geom. MuJoCo's own default (0.005 m) is always accepted.
"""

import inspect

import pytest

import robosuite as suite
from robosuite.models.grippers import ALL_GRIPPERS, gripper_factory
from robosuite.models.objects import MujocoXMLObject, xml_objects
from robosuite.models.world import MujocoWorldBase

MUJOCO_DEFAULT = 0.005  # torsional friction (m)

XML_OBJECTS = [
    cls
    for _, cls in inspect.getmembers(xml_objects, inspect.isclass)
    if issubclass(cls, MujocoXMLObject) and cls.__module__ == xml_objects.__name__
]


def check_torsional_friction(model):
    for i in range(model.ngeom):
        if model.geom_contype[i] == 0 and model.geom_conaffinity[i] == 0:
            continue  # visual geom
        sliding, torsional, _ = model.geom_friction[i]
        limit = max(MUJOCO_DEFAULT, sliding * model.geom_rbound[i])
        assert torsional <= limit, f"{model.geom(i).name}: torsional friction {torsional} m is above {limit:.3f} m"


@pytest.mark.parametrize("cls", XML_OBJECTS)
def test_xml_objects(cls):
    world, obj = MujocoWorldBase(), cls(name="object")
    world.merge_assets(obj)
    world.worldbody.append(obj.get_obj())
    check_torsional_friction(world.get_model(mode="mujoco"))


@pytest.mark.parametrize("name", sorted(name for name in ALL_GRIPPERS if name is not None))
def test_grippers(name):
    world = MujocoWorldBase()
    world.merge(gripper_factory(name))
    check_torsional_friction(world.get_model(mode="mujoco"))


def test_tool_hang():
    env = suite.make("ToolHang", robots="Panda", has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
    check_torsional_friction(env.sim.model._model)
    env.close()
