"""Check OSC pose interpolation with translated and rotated robot bases."""

import numpy as np
import pytest

import robosuite as suite
from robosuite.controllers import load_composite_controller_config, load_part_controller_config


def make_env(input_ref_frame, interpolation, controller="OSC_POSE", mobile=False):
    robot = "PandaOmron" if mobile else "Panda"
    config = load_composite_controller_config(robot=robot)
    arm = config["body_parts"]["right"]
    arm.update(load_part_controller_config(default_controller=controller))
    arm.update(interpolation=interpolation, input_ref_frame=input_ref_frame)
    return suite.make(
        "Lift" if mobile else "TwoArmLift",
        robots=robot if mobile else [robot, robot],
        controller_configs=config,
        initialization_noise=None,
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
    )


def command_torques(controller, action):
    controller.update(force=True)
    controller.set_goal(action)
    interpolator = controller.interpolator_pos
    steps = int(interpolator.total_steps) if interpolator is not None else 1
    return np.stack([controller.run_controller().copy() for _ in range(steps)])


@pytest.mark.parametrize(
    "controller, interpolation, update_mode",
    [("OSC_POSITION", "linear", "achieved"), ("OSC_POSE", "linear", "achieved"), ("OSC_POSE", None, "desired")],
)
def test_osc_holds_pose_on_zero_delta_after_reset(controller, interpolation, update_mode):
    env = make_env("base", interpolation, controller)
    try:
        initial = env.reset()
        for robot in env.robots:
            robot.part_controllers["right"].set_goal_update_mode(update_mode)
        obs, _, _, _ = env.step(np.zeros(env.action_dim))
        for arm in ("robot0", "robot1"):
            for field in ("pos", "quat"):
                key = f"{arm}_eef_{field}"
                np.testing.assert_allclose(obs[key], initial[key], atol=1e-6, err_msg=key)
    finally:
        env.close()


def test_osc_interpolation_matches_equivalent_world_command():
    torques = {}
    for frame, interpolation in (("base", "linear"), ("world", "linear"), ("world", None)):
        env = make_env(frame, interpolation)
        try:
            env.reset()
            controller = env.robots[0].part_controllers["right"]
            translation = np.array([0.2, -0.1, 0.3])
            rotation = np.array([0.6, -0.2, 0.4])
            if frame == "base":
                translation = controller.origin_ori.T @ translation
                rotation = controller.origin_ori.T @ rotation
            torques[frame, interpolation] = command_torques(controller, np.concatenate([translation, rotation]))
        finally:
            env.close()

    base = torques["base", "linear"]
    assert not np.allclose(base[0], base[-1])
    np.testing.assert_allclose(base, torques["world", "linear"], atol=1e-6)
    np.testing.assert_allclose(base[-1], torques["world", None][-1], atol=1e-6)


def test_osc_repeated_command_after_base_rotation():
    env = make_env("base", "linear", mobile=True)
    try:
        env.reset()
        robot = env.robots[0]
        controller = robot.part_controllers["right"]
        action = np.array([0, 0, 0, 0.6, -0.2, 0.4])
        torques = command_torques(controller, action)[-1]

        # Rotate the base and arm together without changing the arm joints.
        env.sim.data.set_joint_qpos("mobilebase0_joint_mobile_yaw", np.pi / 2)
        env.sim.forward()
        robot.composite_controller.update_state()
        np.testing.assert_allclose(controller.run_controller(), torques, atol=1e-6)
        np.testing.assert_allclose(command_torques(controller, action)[0], torques, atol=1e-6)

        new_action = np.array([0, 0, 0, 0.6, 0.6, 0])
        command_torques(controller, np.zeros(6))
        expected = command_torques(controller, new_action)
        for _ in range(2):
            controller.reset_goal()
            np.testing.assert_allclose(command_torques(controller, new_action), expected, atol=1e-6)
    finally:
        env.close()
