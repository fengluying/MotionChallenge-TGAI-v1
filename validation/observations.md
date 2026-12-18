# TGAI-v1 observation and action contract

Control runs at 50 Hz. All quaternions are XYZW. The network has two float32 inputs, obs [1,1607] and z_in [1,128]. Its float32 outputs are action [1,29], joint_target [1,29] and z_out [1,128]. This adapter runs independent instances with a shared batch axis.

## Observation packing

Joint arrays follow policy_joint_names in policy.json. The original ONNX expects the following contiguous half-open ranges. Within each history term, time runs from oldest to newest.

| Indices in obs | Source |
|---|---|
| [0,30) | Ten projected gravity vectors in the base frame |
| [30,60) | Ten base angular velocity vectors in the base frame |
| [60,350) | Ten joint positions relative to the policy's default pose |
| [350,640) | Ten joint velocity vectors |
| [640,930) | Ten previous raw action vectors |
| [930,1510) | Ten reference frames, each with 29 joint positions followed by 29 velocities |
| [1510,1570) | First two columns of each heading-aligned relative reference rotation matrix, flattened in row-major order |
| [1570,1597) | Nine translations relative to the first reference root, in that root frame |
| [1597,1607) | Ten reference root heights |

At reset, clear action and recurrent state for selected slots. Their next measurement fills all history frames and sets the initial heading offset. Other slots continue unchanged. Pass z_out to the next tick as z_in. The batched implementation supplies [N,10,93] and [N,677] directly at the outputs of the original observation unpacking nodes. Validation packs the term-major input independently and runs the full unmodified ONNX.

Reference offsets in seconds are 0, 0.04, 0.12, 0.24, 0.40, 0.60, 0.84, 1.12, 1.44 and 1.80. Zero reference joint velocities at repeated endpoint samples and the held final preview. The reference is the only source of root translation. The policy receives no actual root position, actual linear velocity, explicit velocity estimate, private scoring features or clip identifiers.

## Output

Use joint_target directly in radians. The ONNX already applies the scale and offset. Preserve raw action for history. Return [N,5,29] in the simulator's joint order with position target, zero velocity target, proportional gain, derivative gain and zero feedforward torque. This is a simulation adapter.
