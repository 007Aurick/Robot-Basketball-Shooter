# IK.py
# Checks the IK answer you found BY HAND with the viewer's Joint sliders.
#
# IK = you know where you want the hand (the ball), and you find the joint
# angles that put it there. You found those angles with the sliders. This
# script plugs them in and checks how close the hand really gets to the ball.
#
# It "teleports" the arm: sets the angles straight into qpos and calls
# mj_forward (no physics, no motors, no gravity). That way, if the hand misses,
# it's because the ANGLES are off, not because the robot fell or sagged.

import time
from pathlib import Path
import mujoco, mujoco.viewer
import numpy as np

# Load scene_ball.xml = the G1 + floor + the orange target ball.
scene = Path(__file__).resolve().parent / "unitree_g1" / "scene_ball.xml"
model = mujoco.MjModel.from_xml_path(str(scene))   # fixed robot description
data = mujoco.MjData(model)                         # everything that changes

# ---------------------------------------------------------------------------
# JOINTS (inputs): where each left-arm angle lives in data.qpos
# ---------------------------------------------------------------------------
# qposadr = "qpos address" = the slot number of that joint's angle in qpos.
# It's the address, not the angle. data.qpos[slot] is the actual angle.
shoulder_pitch = model.joint("left_shoulder_pitch_joint").qposadr[0]
shoulder_roll  = model.joint("left_shoulder_roll_joint").qposadr[0]
shoulder_yaw   = model.joint("left_shoulder_yaw_joint").qposadr[0]
elbow = model.joint("left_elbow_joint").qposadr[0]
wrist_roll = model.joint("left_wrist_roll_joint").qposadr[0]
wrist_yaw  = model.joint("left_wrist_yaw_joint").qposadr[0]
wrist_pitch = model.joint("left_wrist_pitch_joint").qposadr[0]

# ---------------------------------------------------------------------------
# BODIES (outputs): things we read the position of with data.xpos
# ---------------------------------------------------------------------------
# Rule: joint = hinge, has an ANGLE (qpos). Body = a piece, has a POSITION (xpos).
hand = model.body("left_wrist_yaw_link").id   # last link of the left arm (wrist area)
ball = model.body("ball").id                  # the ball you added in scene_ball.xml

# ---------------------------------------------------------------------------
# The IK answer you found with the sliders: {qpos slot: angle in radians}
# ---------------------------------------------------------------------------
angles = {
    shoulder_pitch: 0.0,
    shoulder_roll:  1.56,     # main move: arm rolled out ~90 degrees toward the ball
    shoulder_yaw:   0.0262,
    elbow:         -0.0262,   # arm basically straight
    wrist_roll:     0.118,
    wrist_pitch:   -0.387,
    wrist_yaw:      0.0807,
}


with mujoco.viewer.launch_passive(model, data) as viewer:
    t = 0.0
    last_print = 0.0
    while viewer.is_running():

        # 1. Teleport each joint to its angle (set qpos directly).
        for joint, angle in angles.items():
            data.qpos[joint] = angle

        # 2. FK: from these angles, compute where every body is (fills data.xpos).
        mujoco.mj_forward(model, data)    # FK: angles → positions
        viewer.sync()

        # 3. Once a second, compare hand vs ball.
        #    Nothing moves here, so it prints the same thing each time.
        #    np.linalg.norm(a - b) = straight-line distance in meters.
        #    Note: the wrist link sits a few cm behind the actual hand, and the
        #    ball's position is its center, so "touching" reads as ~10 cm, not 0.
        if t - last_print > 1.0:
            hand_pos = data.xpos[hand]
            ball_pos = data.xpos[ball]
            print(f"hand: {hand_pos}, ball: {ball_pos}", f"dist: {np.linalg.norm(hand_pos - ball_pos)}")
            last_print = t

        t += 0.01
        time.sleep(0.01)
