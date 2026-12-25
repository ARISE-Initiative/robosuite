"""
Tests the basic interface of all robots.

This runs some basic sanity checks on the robots, namely, checking that:
    - Verifies that all single-arm robots have properly defined contact geoms.
    - Verifies that no fixed-base arm collides with itself in its initial pose.

Obviously, if an environment crashes during runtime, that is considered a failure as well.
"""
import pytest

import robosuite as suite
from robosuite.robots import ROBOT_CLASS_MAPPING, FixedBaseRobot, LeggedRobot, WheeledRobot


def test_all_robots():
    for name, robot in ROBOT_CLASS_MAPPING.items():
        print(f"Testing {name}")
        if robot not in [FixedBaseRobot, WheeledRobot, LeggedRobot]:
            raise ValueError(f"Invalid robot type: {robot}")
        else:
            _test_contact_geoms(robot(name))


def _test_contact_geoms(robot):
    robot.load_model()
    contact_geoms = robot.robot_model._contact_geoms
    for geom in contact_geoms:
        assert isinstance(geom, str), f"The geom {geom} is of type {type(geom)}, but should be {type('placeholder')}"


@pytest.mark.parametrize("robot", ["Baxter", "IIWA", "Jaco", "Kinova3", "Panda", "Sawyer", "UR5e", "XArm7"])
def test_no_arm_self_collision(robot):
    env = suite.make("Lift", robots=robot, has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
    env.reset()
    arm_geoms = set(env.robots[0].robot_model.contact_geoms)
    contacts = [
        (env.sim.model.geom_id2name(contact.geom1), env.sim.model.geom_id2name(contact.geom2))
        for contact in env.sim.data.contact[: env.sim.data.ncon]
    ]
    env.close()
    self_collisions = [pair for pair in contacts if arm_geoms.issuperset(pair)]
    assert not self_collisions, f"{robot} collides with itself: {self_collisions}"


if __name__ == "__main__":
    # test_single_arm_robots()
    test_all_robots()
    print("Robot tests completed.")
