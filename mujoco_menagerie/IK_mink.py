import time
from pathlib import Path
import mujoco, mujoco.viewer
import numpy as np
import mink

scene = Path(__file__).resolve().parent / "unitree_g1" / "scene_ball.xml"
model = mujoco.MjModel.from_xml_path(str(scene))
data = mujoco.MjData(model)

names = ["left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
         "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint"]
arm_dofs = [model.joint(n).dofadr[0] for n in names]
arm_qpos = [model.joint(n).qposadr[0] for n in names]
motors   = [model.actuator(n).id for n in names]

# where's the ball?
mujoco.mj_forward(model, data)
ball_pos = data.xpos[model.body("ball").id].copy()

# ---------------- IK with mink ----------------
# ---------------- IK with mink ----------------
config = mink.Configuration(model)

# goal 1: put the hand at the ball
hand_task = mink.FrameTask("left_wrist_yaw_link", "body",
                           position_cost=1.0, orientation_cost=0.0)
hand_task.set_target(mink.SE3.from_translation(ball_pos))

# goal 2: keep the pelvis exactly where it is (so mink moves the ARM, not the whole body)
pelvis_task = mink.FrameTask("pelvis", "body", position_cost=100.0, orientation_cost=100.0)
pelvis_task.set_target_from_configuration(config)

# goal 3: stay close to the starting pose
posture_task = mink.PostureTask(model, cost=1e-2)
posture_task.set_target_from_configuration(config)

dt = 0.01
for _ in range(1000):
    vel = mink.solve_ik(config, [hand_task, pelvis_task, posture_task], dt, "daqp")
    keep = np.zeros(model.nv)
    keep[arm_dofs] = vel[arm_dofs]               # only apply the left arm's motion
    config.integrate_inplace(keep, dt)

solved = [config.q[s] for s in arm_qpos]
for n, a in zip(names, solved):
    print(f"{n}: {a:.3f}")

# check: how close did the hand get?
for s, a in zip(arm_qpos, solved):
    data.qpos[s] = a
mujoco.mj_forward(model, data)
hand_pos = data.xpos[model.body("left_wrist_yaw_link").id]
print(f"distance: {np.linalg.norm(hand_pos - ball_pos)*100:.1f} cm")
mujoco.mj_resetData(model, data)               # reset before the motor part

# ---------------- move there with the motors ----------------
with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        data.ctrl[:] = 0.0
        for m, a in zip(motors, solved):
            data.ctrl[m] = a
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)