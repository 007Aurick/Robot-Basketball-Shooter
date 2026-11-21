import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

scene = Path(__file__).resolve().parent / "unitree_g1" / "scene.xml"
model = mujoco.MjModel.from_xml_path(str(scene))
data = mujoco.MjData(model)

right_elbow = model.actuator("right_elbow_joint").id
left_elbow = model.actuator("left_elbow_joint").id
right_shoulder = model.actuator("right_shoulder_roll_joint").id
left_shoulder = model.actuator("left_shoulder_roll_joint").id
left_shoulder_roll = model.actuator("left_shoulder_roll_joint").id
left_shoulder_pitch = model.actuator("left_shoulder_pitch_joint").id
left_shoulder_yaw = model.actuator("left_shoulder_yaw_joint").id
left_wrist_roll = model.actuator("left_wrist_roll_joint").id

    


with mujoco.viewer.launch_passive(model, data) as viewer:
    t = 0.0
    while viewer.is_running():
        phase = t % 4
        #resets all the actuators back to 0.0
        data.ctrl[:] = 0.0
        if phase < 1:
            data.ctrl[right_elbow] = 1.17
            data.ctrl[left_elbow] = 1.17
            data.ctrl[right_shoulder] = -1.46
            data.ctrl[left_shoulder] = 1.46
        elif phase < 2:
            pass
        else:
            data.ctrl[left_shoulder_pitch] = -1.74
            data.ctrl[left_shoulder_roll] = 0.447
            data.ctrl[left_wrist_roll] = 1.44
            data.ctrl[left_shoulder_yaw] = 0.4 * np.sin(2 * np.pi * 1.5 * t)
 
            
        mujoco.mj_step(model, data)
        viewer.sync()
        t += model.opt.timestep
        time.sleep(model.opt.timestep)

    
