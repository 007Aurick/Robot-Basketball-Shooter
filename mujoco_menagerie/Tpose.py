# Tpose.py
# Scripted arm motion on the Unitree G1 in MuJoCo, looping every 4 seconds:
#   0-1 s: both arms go out into a T-pose (elbows bent)
#   1-2 s: arms drop back down (every motor command reset to 0)
#   2-4 s: left arm raises forward and waves using the shoulder yaw joint
#
# This is joint-space control: we pick the target angle for each joint
# ourselves. No forward or inverse kinematics is used here.
#
# Run from inside mujoco_menagerie (in WSL, use python3, not py):
#   python3 Tpose.py

import time                 # for time.sleep, so the sim runs at real-time speed
from pathlib import Path    # for building the path to scene.xml

import mujoco               # the physics engine
import mujoco.viewer        # the 3D viewer window
import numpy as np          # math (np.sin, np.pi)

# ---------------------------------------------------------------------------
# Load the robot
# ---------------------------------------------------------------------------

# Path to scene.xml, built relative to THIS file, so the script works no matter
# which folder you run it from. scene.xml = the G1 robot (g1.xml) + floor + sky + lights.
scene = Path(__file__).resolve().parent / "unitree_g1" / "scene.xml"

# model = the robot's fixed description: bodies, joints, motors, masses.
#         Read from the XML once and never changes.
model = mujoco.MjModel.from_xml_path(str(scene))

# data = everything that changes while the sim runs:
#        joint angles (qpos), speeds (qvel), motor commands (ctrl), positions (xpos).
data = mujoco.MjData(model)

# ---------------------------------------------------------------------------
# Look up the motors (actuators) we want to command
# ---------------------------------------------------------------------------
# model.actuator("name") finds <position name="..."> inside <actuator> in g1.xml.
# .id is that motor's index in data.ctrl, so data.ctrl[right_elbow] is the
# right elbow motor's command.
#
# On the G1 these are position servos: data.ctrl = TARGET ANGLE in radians.
# The servo (kp=500 in g1.xml) pushes the joint toward that angle through physics.
#
# Mirrored joints take opposite signs: to raise both arms out to the sides,
# the left shoulder roll goes positive and the right goes negative.

right_elbow = model.actuator("right_elbow_joint").id                  # bend/straighten right elbow
left_elbow = model.actuator("left_elbow_joint").id                    # bend/straighten left elbow
right_shoulder = model.actuator("right_shoulder_roll_joint").id       # right arm out to the side
left_shoulder = model.actuator("left_shoulder_roll_joint").id         # left arm out to the side
left_shoulder_roll = model.actuator("left_shoulder_roll_joint").id    # NOTE: same motor as left_shoulder (duplicate name)
left_shoulder_pitch = model.actuator("left_shoulder_pitch_joint").id  # left arm forward/back (negative = forward/up)
left_shoulder_yaw = model.actuator("left_shoulder_yaw_joint").id      # twists the left upper arm (used for the wave)
left_wrist_roll = model.actuator("left_wrist_roll_joint").id          # rotates the left wrist



# ---------------------------------------------------------------------------
# Main loop: open the viewer and run the sim until the window is closed
# ---------------------------------------------------------------------------
with mujoco.viewer.launch_passive(model, data) as viewer:
    t = 0.0  # sim time in seconds, which we keep track of ourselves

    while viewer.is_running():
        # t % 4 = remainder after dividing by 4, so phase counts 0 -> 4, then restarts at 0.
        # That makes the whole routine loop every 4 seconds.
        phase = t % 4

        #resets all the actuators back to 0.0
        # ctrl REMEMBERS its last value. Zeroing every motor first means any joint
        # this phase doesn't mention goes back to 0, so nothing gets stuck from an
        # earlier phase. Then each phase sets only the joints it needs.
        data.ctrl[:] = 0.0

        if phase < 1:
            # --- 0-1 s: T-pose ---
            # Elbows bent to 1.17 rad (about 67 degrees), shoulders rolled out to the sides.
            data.ctrl[right_elbow] = 1.17
            data.ctrl[left_elbow] = 1.17
            data.ctrl[right_shoulder] = -1.46   # right goes negative...
            data.ctrl[left_shoulder] = 1.46     # ...left goes positive (mirrored)
        elif phase < 2:
            # --- 1-2 s: arms down ---
            # Nothing to set: every motor is already 0 from the reset above,
            # and all-zeros = arms hanging straight down.
            pass
        else:
            # --- 2-4 s: left arm raised forward, waving ---
            data.ctrl[left_shoulder_pitch] = -1.74   # swing the left arm up in front of the body
            data.ctrl[left_shoulder_roll] = 0.447    # tilt it slightly out to the side
            data.ctrl[left_wrist_roll] = 1.44        # rotate the wrist so the palm faces forward

            # The wave: sine makes the shoulder yaw swing back and forth smoothly.
            #   0.4  = how far it swings each way (radians)
            #   1.5  = waves per second
            #   t    = time, which changes every step, so the target changes every step
            # Sine is for repeating back-and-forth motion. For going A -> B once and
            # stopping, use a glide/easing function instead.
            data.ctrl[left_shoulder_yaw] = 0.4 * np.sin(2 * np.pi * 1.5 * t)


        # Order matters: set ctrl FIRST, then step physics.
        mujoco.mj_step(model, data)    # one physics step: ctrl -> motor forces -> motion
        viewer.sync()                  # redraw the viewer with the new state
        t += model.opt.timestep        # advance our clock by one step (timestep is set in the XML)
        time.sleep(model.opt.timestep) # wait so the sim runs at roughly real-time speed

        # Note: the robot still has its floating base (freejoint), so nothing is
        # balancing it and it may fall while the arms move. That's expected here.


