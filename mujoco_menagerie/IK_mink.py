# IK_mink.py
# Automatic IK with the mink library: the code finds the left-arm joint angles
# that put the hand on the ball. No sliders.
#
# Two parts:
#   1. SOLVE: mink works out the 7 arm angles (pure math, no physics)
#   2. MOVE:  send those angles to the motors (ctrl + mj_step) so the arm
#             actually reaches there with physics
#
# What mink does inside is the same loop as the hand-written Jacobian version:
#   FK -> error -> Jacobian -> solve for a small nudge -> nudge -> repeat
# You just describe GOALS ("tasks") and mink handles the math.
#
# Setup (in WSL): mink needs a newer numpy than ROS2's system Python, so run
# it inside the venv:
#   source ~/mjenv/bin/activate
#   python IK_mink.py

import time
from pathlib import Path
import mujoco, mujoco.viewer
import numpy as np
import mink                                   # the IK library

scene = Path(__file__).resolve().parent / "unitree_g1" / "scene_ball.xml"
model = mujoco.MjModel.from_xml_path(str(scene))
data = mujoco.MjData(model)

# ---------------------------------------------------------------------------
# The 7 left-arm joints, and three different "addresses" for each one
# ---------------------------------------------------------------------------
names = ["left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
         "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint"]

# dofadr  = slot in the VELOCITY list (qvel, length nv = 35). mink's output is
#           a velocity for every joint, so we use this to pick out the arm's part.
#           (Different from qposadr because the floating base takes 7 slots in
#           qpos but only 6 in qvel.)
arm_dofs = [model.joint(n).dofadr[0] for n in names]
# qposadr = slot in the ANGLE list (qpos, length nq = 36). Used to read the answer.
arm_qpos = [model.joint(n).qposadr[0] for n in names]
# actuator id = slot in the MOTOR list (ctrl, length nu = 29). Used to move the arm.
motors   = [model.actuator(n).id for n in names]

# where's the ball?
# mj_forward computes every body's position; then grab the ball's (x, y, z).
# .copy() so this stays fixed even after data changes later.
mujoco.mj_forward(model, data)
ball_pos = data.xpos[model.body("ball").id].copy()

# ---------------- IK with mink ----------------
# ---------------------------------------------------------------------------
# PART 1: SOLVE for the angles
# ---------------------------------------------------------------------------

# mink keeps its OWN copy of the robot's joint angles (config.q, same layout
# as qpos). It changes that copy while solving; data isn't touched.
config = mink.Configuration(model)

# Each "task" is one goal. cost = how much mink cares about it (higher = more important).

# goal 1: put the hand at the ball
#   FrameTask = "move this frame (a body or site) to a target pose".
#   position_cost=1.0     -> care about WHERE the hand is
#   orientation_cost=0.0  -> don't care which way the palm faces (for now)
#   SE3 = a position + rotation; from_translation = just a position, no rotation.
#   NOTE: left_wrist_yaw_link's origin is at the WRIST, so mink puts the wrist
#   on the ball's center and the hand sticks out past it. Fix later: add a
#   <site> at the palm in g1.xml and target that instead.
hand_task = mink.FrameTask("left_wrist_yaw_link", "body",
                           position_cost=1.0, orientation_cost=0.0)
hand_task.set_target(mink.SE3.from_translation(ball_pos))

# goal 2: keep the pelvis exactly where it is (so mink moves the ARM, not the whole body)
#   Without this, mink slides the whole robot (floating base) toward the ball,
#   because that's the "cheapest" way to reach. Cost 100 makes moving the
#   pelvis very expensive, so the arm does the work.
#   set_target_from_configuration = "target = wherever it is right now".
pelvis_task = mink.FrameTask("pelvis", "body", position_cost=100.0, orientation_cost=100.0)
pelvis_task.set_target_from_configuration(config)

# goal 3: stay close to the starting pose
#   Out of the infinitely many 7-joint answers, prefer one near the start
#   pose, so the arm doesn't end up twisted. Small cost = gentle preference.
posture_task = mink.PostureTask(model, cost=1e-2)
posture_task.set_target_from_configuration(config)

# The solve loop: mink takes small steps toward satisfying all goals at once.
dt = 0.01
for _ in range(1000):
    # solve_ik returns a velocity for every joint (length nv): "move each joint
    # this fast for dt seconds to get closer to the goals".
    # "daqp" = which optimizer (QP solver) does the math.
    vel = mink.solve_ik(config, [hand_task, pelvis_task, posture_task], dt, "daqp")

    # Throw away everything except the left arm's part, so ONLY the arm moves.
    keep = np.zeros(model.nv)
    keep[arm_dofs] = vel[arm_dofs]               # only apply the left arm's motion

    # Apply that velocity for dt seconds -> updates config.q (the nudge).
    config.integrate_inplace(keep, dt)

# The answer: read the 7 arm angles out of mink's copy.
solved = [config.q[s] for s in arm_qpos]
for n, a in zip(names, solved):
    print(f"{n}: {a:.3f}")

# check: how close did the hand get?
# Teleport the arm to the solved angles (qpos + mj_forward), then measure.
for s, a in zip(arm_qpos, solved):
    data.qpos[s] = a
mujoco.mj_forward(model, data)
hand_pos = data.xpos[model.body("left_wrist_yaw_link").id]
print(f"distance: {np.linalg.norm(hand_pos - ball_pos)*100:.1f} cm")
mujoco.mj_resetData(model, data)               # reset before the motor part

# ---------------- move there with the motors ----------------
# ---------------------------------------------------------------------------
# PART 2: MOVE there for real, same pattern as Tpose.py
# ---------------------------------------------------------------------------
# ctrl = target angle for each motor (the G1's motors are position servos).
# mj_step = physics runs, and the motors push the arm toward the targets.
with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        data.ctrl[:] = 0.0                      # every other motor holds 0
        for m, a in zip(motors, solved):
            data.ctrl[m] = a                    # left arm motors -> IK answer
        mujoco.mj_step(model, data)             # physics step
        viewer.sync()                           # redraw
        time.sleep(model.opt.timestep)          # real-time speed
