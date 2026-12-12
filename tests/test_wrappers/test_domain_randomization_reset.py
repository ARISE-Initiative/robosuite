"""Check that domain randomization uses the hard-reset model's camera defaults."""

from xml.etree import ElementTree

import pytest

import robosuite
from robosuite.wrappers import DomainRandomizationWrapper


def test_hard_reset_saves_new_camera_defaults():
    env = robosuite.make(
        "Lift",
        robots="Panda",
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        hard_reset=True,
    )
    try:
        camera_name = "agentview"
        reset_fovy = float(env.sim.model.cam_fovy[env.sim.model.camera_name2id(camera_name)]) + 15

        def change_camera_fovy(xml):
            root = ElementTree.fromstring(xml)
            root.find(f".//camera[@name='{camera_name}']").set("fovy", str(reset_fovy))
            return ElementTree.tostring(root, encoding="unicode")

        env.set_xml_processor(change_camera_fovy)
        wrapper = DomainRandomizationWrapper(
            env,
            seed=0,
            randomize_color=False,
            randomize_lighting=False,
            randomize_dynamics=False,
            camera_randomization_args={
                "camera_names": [camera_name],
                "randomize_position": False,
                "randomize_rotation": False,
                "fovy_perturbation_size": 5,
            },
        )

        wrapper.reset()
        assert abs(wrapper.camera_modder.get_fovy(camera_name) - reset_fovy) <= 5
        wrapper.restore_default_domain()
        assert wrapper.camera_modder.get_fovy(camera_name) == pytest.approx(reset_fovy)
    finally:
        env.close()
