# Tiago arm inertial model

The twelve arm inertias use full tensors derived from PAL Robotics
[`tiago_robot` revision 734095ca1844d989c50033833b90c44f6a9264b1](https://github.com/pal-robotics/tiago_robot/tree/734095ca1844d989c50033833b90c44f6a9264b1):

- Links 1–4: [`arm.urdf.xacro`](https://github.com/pal-robotics/tiago_robot/blob/734095ca1844d989c50033833b90c44f6a9264b1/tiago_description/urdf/arm/arm.urdf.xacro), evaluated with `reflect=+1`.
- Links 5–6: [`wrist.urdf.xacro`](https://github.com/pal-robotics/tiago_robot/blob/734095ca1844d989c50033833b90c44f6a9264b1/tiago_description/urdf/arm/wrist.urdf.xacro), `wrist-2017`, evaluated with `reflect=+1`. Both arms already reference wrist-2017 meshes.

These source inertial origins have zero rotation. Their tensors are therefore
already expressed in the right-link body axes. MuJoCo `fullinertia` stores
`Ixx Iyy Izz Ixy Ixz Iyz`, in kg m². COM positions are in metres; masses are in kg.

## Left-arm convention

The existing left meshes reuse right-arm STL files with the following axis
transforms. We explicitly model the left mass distribution as the same right
mass distribution transformed by those mesh transforms:

| Link | Diagonal of transform S | Off-diagonal terms that change sign |
| --- | --- | --- |
| 1 | 1, -1, -1 | Ixy, Ixz |
| 2 | 1, 1, -1 | Ixz, Iyz |
| 3 | 1, 1, -1 | Ixz, Iyz |
| 4 | -1, -1, -1 | None |
| 5 | -1, -1, -1 | None |
| 6 | -1, 1, 1 | Ixy, Ixz |

For each link, `COM_left = S COM_right` and `I_left = S I_right Sᵀ`, with
unchanged mass. In particular, inversion of all three axes leaves the tensor
unchanged but reverses the COM. Body/joint rotations remain unchanged; these
transforms describe the geometry *within* each body, not a world-frame rotation.

This is an explicit modeling assumption, not a verbatim expansion of PAL's
left-arm xacro. PAL's `reflect=-1` COM/tensor expressions do not consistently
follow these mesh transforms (for example, link 2 also changes Ixy, and link 3
does not change Ixz). Their left-arm expressions and the existing right-arm
properties cannot both be reproduced by these geometric reflections. We retain
the right-arm source properties and use one consistent transformation rule for
the left arm. Actual left/right hardware mass distributions remain unverified.

## Mass changes and limits

Compared with the old placeholder model, on each arm:

- Link 3 changes from 2.343502 kg to PAL's 1.8 kg; no unverified tensor scaling.
- Link 5 changes from the wrist-2010 mass 1.655819 kg to wrist-2017's 0.9359143689 kg.
- Link 6 changes from 0.370063 kg to wrist-2017's 0.30275767222 kg.
- Left COMs follow the transforms above rather than duplicating right COMs.

This reduces modeled mass by approximately 2.66 kg across the two arms and
changes gravity compensation. Previously recorded motor commands will not
reproduce their original trajectories. This is a source-based arm model, not
hardware calibration or a complete PAL robot conversion. Non-arm placeholder
inertias, simplified hands, mesh geometry, kinematics, armature, damping and
controller gains are outside this change. Selecting wrist-2017 does not verify
the supplied PAL COMs against physical CAD or measured hardware.

## Validation

`python -m pytest tests/test_robots/test_tiago_inertia.py tests/test_robots/test_all_robots.py`
checks the compiled masses, COMs, mesh transforms and body-frame full tensors.
It reconstructs each tensor from MuJoCo's principal moments and inertial
quaternion; eigenvalue-only plausibility checks cannot detect reflection errors.

Local MuJoCo 3.3.7 comparisons used five-second Lift runs, gravity/contacts on,
seed 42, no initialization noise, default gains and armature, OSC at 20 Hz with
feedback every physics step, and 2 ms/1 ms physics timesteps. Both hands hold
for 1 s, move +5 cm world X and +2 cm world Z at fixed orientation, and return
at 3 s. All ten runs remained finite with no MuJoCo warnings.

| Model | Right hold error (mm) | Left hold error (mm) |
| --- | ---: | ---: |
| Original placeholders | 3.71 | 4.32 |
| PAL proposal #872, revision 92dcbd1 | 7.98 | 10.31 |
| This corrected arm model | 8.09 | 11.28 |

Errors are means over 2.8–3.0 s at a 2 ms timestep, not asymptotic errors.
Peak corrected/original separation with OSC was 6.42/9.10 mm (right/left).
Replaying identical original motor commands into the corrected model produced
278.08/263.91 mm peak separation: this experiment now changes mass and COM as
well as inertia, and must not be interpreted as an inertia-only comparison.
Original-to-original replay reproduced positions within 1e-10. Changing the
timestep from 2 ms to 1 ms changed matched end-effector trajectories by at most
0.202 mm. Stable short rollouts do not demonstrate hardware accuracy or precise
insertion performance.
