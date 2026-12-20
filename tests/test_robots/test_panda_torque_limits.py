"""
Checks that the Panda arm's joint torque limits do not exceed Franka's rated maximum joint torques.

Franka specifies tau_max = 87, 87, 87, 87, 12, 12, 12 Nm for joints 1-7 (FER and FR3), see
https://frankarobotics.github.io/docs/robot_specifications.html and franka_description's joint_limits.yaml.

$ pytest -s tests/test_robots/test_panda_torque_limits.py
"""
from robosuite.models.robots import Panda

FRANKA_TAU_MAX = {
    "joint1": 87.0,
    "joint2": 87.0,
    "joint3": 87.0,
    "joint4": 87.0,
    "joint5": 12.0,
    "joint6": 12.0,
    "joint7": 12.0,
}


def test_panda_torque_limits():
    model = Panda().get_model(mode="mujoco")
    for i in range(model.nu):
        joint = model.joint(model.actuator_trnid[i, 0]).name.split("_", 1)[-1]
        if joint not in FRANKA_TAU_MAX:
            continue
        lo, hi = model.actuator_ctrlrange[i]
        tau_max = FRANKA_TAU_MAX[joint]
        assert model.actuator_ctrllimited[i], f"{joint}: torque is not limited"
        assert -tau_max <= lo and hi <= tau_max, f"{joint}: ctrlrange [{lo}, {hi}] exceeds Franka's {tau_max} Nm"


if __name__ == "__main__":
    test_panda_torque_limits()
    print("Panda torque limit test completed.")
