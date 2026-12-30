"""
Tests that OSC.reset_goal() stores the goal in the controller's input reference frame.
"""

import numpy as np

import robosuite as suite


def test_reset_goal_uses_base_frame():
    env = suite.make(
        "Lift",
        robots="PandaOmron",
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
    )
    env.reset()
    osc = env.robots[0].composite_controller.part_controllers["right"]
    assert osc.input_ref_frame == "base"

    eef_pose_in_base = osc.goal_origin_to_eef_pose()
    np.testing.assert_allclose(osc.goal_pos, eef_pose_in_base[:3, 3], atol=1e-6)
    np.testing.assert_allclose(osc.goal_ori, eef_pose_in_base[:3, :3], atol=1e-6)

    # in mobile base mode the arm holds its desired goal, so it should stay where it is
    action = np.zeros(env.action_dim)
    action[-1] = 1.0
    for _ in range(10):
        env.step(action)
    drift = np.linalg.norm(osc.goal_origin_to_eef_pose()[:3, 3] - eef_pose_in_base[:3, 3])
    assert drift < 0.05
    env.close()
