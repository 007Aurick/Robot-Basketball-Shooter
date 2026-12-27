import time
from pathlib import Path
import mujoco, mujoco.viewer
import numpy as np

scene = Path(__file__).resolve().parent / "unitree_g1" / "scene.xml"
model = mujoco.MjModel.from_xml_path(str(scene))
data = mujoco.MjData(model)

shoulder_q = model.joint("left_shoulder_pitch_joint").qposadr[0]
elbow_q    = model.joint("left_elbow_joint").qposadr[0]
hand       = model.body("left_wrist_yaw_link").id

with mujoco.viewer.launch_passive(model, data) as viewer:
    t = 0.0
    last_print = 0.0
    while viewer.is_running():
        data.qpos[shoulder_q] = -1.0 * (0.5 - 0.5 * np.cos(t))   # swing arm forward and back
        data.qpos[elbow_q]    = 1.57 * (0.5 - 0.5 * np.cos(t))   # bend and unbend elbow

        mujoco.mj_forward(model, data)    # FK: angles → positions
        viewer.sync()

        if t - last_print > 0.5:          # print twice a second
            print("hand at:", np.round(data.xpos[hand], 2))
            last_print = t

        t += 0.01
        time.sleep(0.01)