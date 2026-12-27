import time
from pathlib import Path
import mujoco, mujoco.viewer
import numpy as np

scene = Path(__file__).resolve().parent / "unitree_g1" / "scene_ball.xml"
model = mujoco.MjModel.from_xml_path(str(scene))
data = mujoco.MjData(model)

shoulder_pitch = model.joint("left_shoulder_pitch_joint").qposadr[0]
shoulder_roll  = model.joint("left_shoulder_roll_joint").qposadr[0]
shoulder_yaw   = model.joint("left_shoulder_yaw_joint").qposadr[0]
elbow = model.joint("left_elbow_joint").qposadr[0]
wrist_roll = model.joint("left_wrist_roll_joint").qposadr[0]
wrist_yaw  = model.joint("left_wrist_yaw_joint").qposadr[0]
wrist_pitch = model.joint("left_wrist_pitch_joint").qposadr[0]

hand = model.body("left_wrist_yaw_link").id
ball = model.body("ball").id

angles = {
    shoulder_pitch: 0.0,
    shoulder_roll:  1.56,
    shoulder_yaw:   0.0262,
    elbow:         -0.0262,
    wrist_roll:     0.118,
    wrist_pitch:   -0.387,
    wrist_yaw:      0.0807,
}


with mujoco.viewer.launch_passive(model, data) as viewer:
    t = 0.0
    last_print = 0.0
    while viewer.is_running():

        for joint, angle in angles.items():
            data.qpos[joint] = angle
        
        mujoco.mj_forward(model, data)    # FK: angles → positions
        viewer.sync()

        if t - last_print > 1.0:
            hand_pos = data.xpos[hand]
            ball_pos = data.xpos[ball]
            print(f"hand: {hand_pos}, ball: {ball_pos}", f"dist: {np.linalg.norm(hand_pos - ball_pos)}")
            last_print = t

        t += 0.01
        time.sleep(0.01)