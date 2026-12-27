import time
from pathlib import Path
import mujoco, mujoco.viewer
import numpy as np

scene = Path(__file__).resolve().parent / "unitree_g1" / "scene_ball.xml"
model = mujoco.MjModel.from_xml_path(str(scene))
data = mujoco.MjData(model)

# motors (same as Tpose.py)
left_shoulder_pitch = model.actuator("left_shoulder_pitch_joint").id
left_shoulder_roll  = model.actuator("left_shoulder_roll_joint").id
left_shoulder_yaw   = model.actuator("left_shoulder_yaw_joint").id
left_elbow          = model.actuator("left_elbow_joint").id
left_wrist_roll     = model.actuator("left_wrist_roll_joint").id
left_wrist_pitch    = model.actuator("left_wrist_pitch_joint").id
left_wrist_yaw      = model.actuator("left_wrist_yaw_joint").id

# bodies, for checking where the hand ended up
hand = model.body("left_wrist_yaw_link").id
ball = model.body("ball").id

with mujoco.viewer.launch_passive(model, data) as viewer:
    t = 0.0
    last_print = 0.0
    while viewer.is_running():
        data.ctrl[:] = 0.0

        # reach for the ball (your slider angles)
        data.ctrl[left_shoulder_pitch] = 0.0
        data.ctrl[left_shoulder_roll]  = 1.56
        data.ctrl[left_shoulder_yaw]   = 0.0262
        data.ctrl[left_elbow]          = -0.0262
        data.ctrl[left_wrist_roll]     = 0.118
        data.ctrl[left_wrist_pitch]    = -0.387
        data.ctrl[left_wrist_yaw]      = 0.0807

        mujoco.mj_step(model, data)
        viewer.sync()

        if t - last_print > 1.0:
            hand_pos = data.xpos[hand]
            ball_pos = data.xpos[ball]
            print(f"hand: {hand_pos}, ball: {ball_pos}", f"dist: {np.linalg.norm(hand_pos - ball_pos)}")
            last_print = t
    
        

        t += model.opt.timestep
        time.sleep(model.opt.timestep)