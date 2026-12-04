"""
Tests the SO-101 arm in the Lift environment:
    - the arm stands on the table and starts with its jaws pointing down above the table
    - OSC_POSE reaches table-top targets in front of the arm with the jaws pointing down
    - JOINT_POSITION tracks absolute joint targets
    - the jaw opens and closes
    - a scripted top-down grasp lifts the cube

$ pytest -s tests/test_robots/test_so101.py
"""
import numpy as np
from scipy.spatial.transform import Rotation

import robosuite as suite
from robosuite.controllers import load_composite_controller_config, load_part_controller_config

# Jaws pointing straight down (eef z-axis along -z), closing along the world x-axis
DOWN = Rotation.from_matrix(np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]))


def make_env(arm_config=None, **kwargs):
    controller_config = load_composite_controller_config(robot="SO101")
    if arm_config is not None:
        controller_config["body_parts"]["right"] = arm_config
    return suite.make(
        "Lift",
        robots="SO101",
        controller_configs=controller_config,
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        ignore_done=True,
        **kwargs,
    )


def absolute_osc_config():
    arm_config = load_composite_controller_config(robot="SO101")["body_parts"]["right"]
    arm_config["input_type"] = "absolute"
    return arm_config


def eef_pose(env):
    robot = env.robots[0]
    site_id = robot.eef_site_id["right"]
    return env.sim.data.site_xpos[site_id].copy(), env.sim.data.site_xmat[site_id].reshape(3, 3).copy()


def base_pos(env):
    robot = env.robots[0]
    return env.sim.data.body_xpos[env.sim.model.body_name2id(robot.robot_model.root_body)].copy()


def reset_without_cube(env):
    env.reset()
    # Move the cube out of the arm's reach
    env.sim.data.set_joint_qpos(env.cube.joints[0], np.array([0.35, 0.35, 0.83, 1, 0, 0, 0]))
    env.sim.forward()


def test_so101_initial_pose():
    env = make_env(initialization_noise=None)
    env.reset()
    robot = env.robots[0]
    assert robot.robot_model.dof == 5
    assert env.action_dim == 7  # OSC_POSE (6) + gripper (1)

    # The base stands on the table top
    assert np.allclose(base_pos(env), [-0.2, 0.0, env.table_offset[2]])

    # Jaws point straight down, a few centimeters above the table
    pos, rot = eef_pose(env)
    assert rot[2, 2] < -np.cos(np.radians(2))
    assert 0.04 < pos[2] - env.table_offset[2] < 0.08
    env.close()


def test_so101_osc_reaches_table_workspace():
    env = make_env(absolute_osc_config(), initialization_noise=None)
    for offset in ([0.15, 0.0, 0.02], [0.2, 0.1, 0.02], [0.25, -0.1, 0.05], [0.2, 0.0, 0.08]):
        reset_without_cube(env)
        target = base_pos(env) + np.array(offset)
        target[2] = env.table_offset[2] + offset[2]
        action = np.concatenate([target - base_pos(env), DOWN.as_rotvec(), [-1]])
        for _ in range(60):
            env.step(action)
        pos, rot = eef_pose(env)
        assert np.linalg.norm(pos - target) < 0.015, "eef is {} away from {}".format(pos - target, offset)
        assert rot[2, 2] < -np.cos(np.radians(5))
    env.close()


def test_so101_joint_position_tracking():
    arm_config = load_part_controller_config(default_controller="JOINT_POSITION")
    arm_config.update(input_type="absolute", input_max=3.0, input_min=-3.0, output_max=3.0, output_min=-3.0)
    arm_config["gripper"] = {"type": "GRIP"}
    env = make_env(arm_config, initialization_noise=None)
    reset_without_cube(env)
    assert env.action_dim == 6  # 5 joints + gripper
    for target in ([-0.6, -0.3, 0.6, 0.9, 1.0], [0.8, -0.6, 0.4, 0.8, -1.2]):
        for _ in range(200):
            obs, _, _, _ = env.step(np.concatenate([target, [-1]]))
        assert np.max(np.abs(obs["robot0_joint_pos"] - target)) < np.radians(1)
    env.close()


def test_so101_gripper_open_close():
    env = make_env(initialization_noise=None)
    reset_without_cube(env)
    jaw = env.sim.model.joint_name2id(env.robots[0].gripper["right"].joints[0])
    jaw_range = env.sim.model.jnt_range[jaw]
    for grip, expected in ((-1, jaw_range[1]), (1, jaw_range[0])):
        for _ in range(20):
            env.step(np.concatenate([np.zeros(6), [grip]]))
        assert abs(env.sim.data.qpos[env.sim.model.jnt_qposadr[jaw]] - expected) < 0.05
    env.close()


def test_so101_lift_cube():
    env = make_env(absolute_osc_config(), seed=0)
    obs = env.reset()
    base = base_pos(env)

    def move(target, grip, steps):
        nonlocal obs
        for _ in range(steps):
            obs, _, _, _ = env.step(np.concatenate([target - base, rotvec, [grip]]))

    # Let the cube settle while hovering, then turn the jaws to close on two opposite faces of the cube
    rotvec = DOWN.as_rotvec()
    move(obs["cube_pos"] + [0, 0, 0.06], -1, 40)
    cube = obs["cube_pos"].copy()
    cube_yaw = Rotation.from_quat(obs["cube_quat"]).as_euler("xyz")[2]
    yaw = cube_yaw - np.round(cube_yaw / (np.pi / 2)) * (np.pi / 2)
    rotvec = (Rotation.from_euler("z", yaw) * DOWN).as_rotvec()

    move(cube + [0, 0, 0.06], -1, 20)
    move(cube, -1, 40)
    move(cube, 1, 15)
    assert env._check_grasp(gripper=env.robots[0].gripper["right"], object_geoms=env.cube)
    move(cube + [0, 0, 0.1], 1, 40)
    assert env._check_success()
    env.close()
