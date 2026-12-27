# FK.py
# Forward kinematics (FK) on the Unitree G1 in MuJoCo.
#
# FK = you know the joint angles, and you calculate where a body part ends up.
#     joint angles (qpos)  ->  mj_forward  ->  positions in the world (xpos)
#
# This script moves the left shoulder and elbow smoothly back and forth,
# and prints where the left hand is, twice a second, as the arm moves.
#
# It sets angles directly in qpos and calls mj_forward (no mj_step), so there's
# no physics: no gravity, no motors, the robot doesn't fall. It just poses the
# arm and computes positions. That's pure FK.
#
# Run from inside mujoco_menagerie (in WSL, use python3, not py):
#   python3 FK.py

import time                         # for time.sleep, to slow the loop to a watchable speed
from pathlib import Path            # for building the path to scene.xml
import mujoco, mujoco.viewer        # physics engine + 3D viewer window
import numpy as np                  # math (np.cos, np.round)

# ---------------------------------------------------------------------------
# Load the robot
# ---------------------------------------------------------------------------

# Path to scene.xml, built relative to THIS file, so it works from any folder.
# scene.xml = the G1 robot (g1.xml) + floor + sky + lights.
scene = Path(__file__).resolve().parent / "unitree_g1" / "scene.xml"

# model = the robot's fixed description (bodies, joints, link lengths), read from the XML.
model = mujoco.MjModel.from_xml_path(str(scene))

# data = everything that changes: joint angles (qpos), positions (xpos), etc.
data = mujoco.MjData(model)

# ---------------------------------------------------------------------------
# Find the joints we'll SET (inputs) and the body we'll READ (output)
# ---------------------------------------------------------------------------
# data.qpos is one long list of numbers (36 on the G1) with no names:
#   qpos[0:7]  = floating base (x, y, z position + 4-number rotation quaternion)
#   qpos[7:]   = the 29 joint angles, in radians
#
# qposadr = "qpos address" = WHICH SLOT in that list belongs to a joint.
# It's the address, not the angle: data.qpos[address] is the actual angle.
# .qposadr returns a tiny array like [25]; the [0] unwraps it to just 25.
#
# (This is NOT the same as model.actuator("...").id from Tpose.py. That one is
#  a slot in data.ctrl, the motor commands. qpos has the 7 base numbers at the
#  front, so a joint's qpos slot is a different number.)

shoulder_q = model.joint("left_shoulder_pitch_joint").qposadr[0]  # slot of the left shoulder pitch angle (22)
elbow_q    = model.joint("left_elbow_joint").qposadr[0]           # slot of the left elbow angle (25)

# The "hand" = left_wrist_yaw_link, the last body in the left arm chain
# (the rubber hand mesh is attached to it in g1.xml).
# .id is its index in data.xpos, which holds each body's (x, y, z) position in meters.
hand       = model.body("left_wrist_yaw_link").id

# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
with mujoco.viewer.launch_passive(model, data) as viewer:
    t = 0.0           # our own clock, in seconds
    last_print = 0.0  # when we last printed, so we only print every 0.5 s

    while viewer.is_running():
        # --- 1. SET the joint angles (the FK input) ---
        # (0.5 - 0.5 * cos(t)) smoothly goes 0 -> 1 -> 0 over and over,
        # so each joint glides from 0 to its max angle and back.
        data.qpos[shoulder_q] = -1.0 * (0.5 - 0.5 * np.cos(t))   # swing arm forward and back (0 to -1.0 rad)
        data.qpos[elbow_q]    = 1.57 * (0.5 - 0.5 * np.cos(t))   # bend and unbend elbow (0 to 1.57 rad = 90 degrees)

        # --- 2. Do FK ---
        # mj_forward walks down the arm chain (shoulder -> upper arm -> elbow ->
        # forearm -> wrist -> hand), applying each joint angle and each link's
        # length from the XML, and fills in data.xpos for every body.
        # Same as the stick-arm recipe, done by MuJoCo for all joints in 3D.
        mujoco.mj_forward(model, data)    # FK: angles → positions
        viewer.sync()                     # redraw the viewer with the new pose

        # --- 3. READ the hand position (the FK output) ---
        if t - last_print > 0.5:          # print twice a second
            # data.xpos[hand] = (x, y, z) of the hand in meters
            #   x = forward/back, y = left/right, z = height off the floor
            print("hand at:", np.round(data.xpos[hand], 2))
            last_print = t

        t += 0.01         # advance our clock
        time.sleep(0.01)  # slow the loop down so the motion is watchable
