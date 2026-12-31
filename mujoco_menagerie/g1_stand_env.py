"""
G1StandEnv: a Gymnasium environment for the Unitree G1 humanoid in MuJoCo.

The policy controls all 29 motors. Each episode the robot starts in the
"stand" keyframe and has to keep its pelvis at a target height while
staying upright.

  - Target fixed at 0.78 m              -> learns to STAND
  - Target = 0.68 + 0.10 * cos(...)      -> learns to SQUAT (0.78 down to 0.58)

How SB3 uses this class:
  reset()          -> robot back to standing, returns first observation
  step(action)     -> called ~500 times per episode: move, run physics, score
  (repeat until it falls or time runs out, then reset() again)

Quick reference for the arrays used below:
  qpos (36 numbers) = where things ARE
      [0:3]  pelvis x, y, z         (z = height)
      [3:7]  pelvis quaternion      (qw, qx, qy, qz) = tilt / facing
      [7:36] 29 joint angles        (legs 7-18, waist 19-21, arms 22-35)
  qvel (35 numbers) = how fast they're CHANGING
      [0:3]  pelvis linear speed    (vx, vy, vz)
      [3:6]  pelvis spin speed      (wx, wy, wz)  <- 3 numbers, not 4
      [6:35] 29 joint speeds
  ctrl (29 numbers) = what the motors are TOLD to do (target angles)
"""

import gymnasium as gym                                   # the standard RL env interface (reset/step/spaces)
from stable_baselines3 import PPO                         # RL algorithm (not used in this file, used when training)
from stable_baselines3.common.env_checker import check_env  # tests that this env follows the Gymnasium rules
import mujoco                                             # physics engine
import numpy as np                                        # math on arrays
from pathlib import Path                                  # builds file paths that work on any computer


class G1StandEnv(gym.Env):

    # ------------------------------------------------------------------
    # __init__: runs ONCE when you create the env, e.g. env = G1StandEnv()
    # Loads the robot and tells SB3 the size of the inputs and outputs.
    # ------------------------------------------------------------------
    def __init__(self):
        # Full path to scene.xml, starting from the folder THIS .py file is in.
        # Works no matter which folder you run from (including Colab).
        scene = Path(__file__).resolve().parent / "unitree_g1" / "scene.xml"

        # model = the FIXED robot description: bodies, joints, motors, masses, keyframes.
        # Never changes while the sim runs.
        self.model = mujoco.MjModel.from_xml_path(str(scene))

        # data = the LIVE state: qpos, qvel, ctrl, xpos, xmat, forces...
        # Changes every physics step.
        self.data = mujoco.MjData(self.model)

        # Episode time limit, counted in ACTIONS (not physics steps).
        # 500 actions * 10 physics steps * 0.002 s = 10 seconds.
        self.max_steps = 500

        # How many physics steps each action is held for.
        # 10 * 0.002 s = 0.02 s per action. Without this the policy would pick a
        # new action every 0.002 s, which is jittery and slow to train.
        self.frame_skip = 10

        # The 29 motor targets saved in the "stand" keyframe in g1.xml
        # (<key name="stand" ... ctrl="..."/>).
        # key_ctrl is a table: one ROW per keyframe, one COLUMN per motor.
        # [0] = row 0 = the "stand" keyframe. .copy() = our own copy.
        # This is the "neutral" pose that actions get added on top of in step().
        self.default_ctrl = self.model.key_ctrl[0].copy()

        # ID number of the pelvis body, used to look up its rotation in data.xmat.
        # The pelvis is the root body (hip block) that everything else hangs off.
        self.pelvis = self.model.body("pelvis").id

        # Action counter for the current episode. Must exist BEFORE _get_obs()
        # is called below, because _get_obs -> _target_h uses self.steps.
        self.steps = 0

        # ACTION SPACE = what the policy OUTPUTS each step.
        # model.nu = 29 (number of motors). Each number is between -1 and 1.
        # SB3 sizes the network's output layer from this.
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(self.model.nu,), dtype=np.float32)

        # Build one observation just to COUNT its numbers (70, see _get_obs).
        obs_size = len(self._get_obs())

        # OBSERVATION SPACE = what the policy SEES each step.
        # 70 numbers, no fixed limits (-inf to inf).
        # SB3 sizes the network's input layer from this.
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(obs_size,), dtype=np.float32)

    # ------------------------------------------------------------------
    # _get_obs: builds the list of numbers the policy "sees".
    # Called at the end of reset() and step().
    # ------------------------------------------------------------------
    def _get_obs(self):
        # np.concatenate glues several arrays end-to-end into ONE long array:
        #
        #   qpos[2:7]      ->  5 numbers: pelvis height z + quaternion (tilt)
        #   qpos[7:]       -> 29 numbers: joint angles
        #   qvel           -> 35 numbers: 6 pelvis speeds + 29 joint speeds
        #   [_target_h()]  ->  1 number : the height it SHOULD be at right now
        #                      (wrapped in [ ] because concatenate needs arrays)
        #   total          -> 70 numbers
        #
        # Skips qpos[0:2] (x, y) on purpose: WHERE it stands on the floor doesn't
        # matter for standing/squatting. Keeps vx, vy (in qvel) because sliding does.
        # .astype(np.float32): MuJoCo gives float64, the observation_space says float32.
        return np.concatenate([self.data.qpos[2:7], self.data.qpos[7:], self.data.qvel, [self._target_h()]]).astype(np.float32)

    # ------------------------------------------------------------------
    # _target_h: the pelvis height the robot SHOULD be at right now.
    # This is the "instructions": the policy is never told HOW to move,
    # only this target + the reward.
    # ------------------------------------------------------------------
    def _target_h(self):
        # Seconds since the episode started:
        #   steps (actions so far) * 10 physics steps/action * 0.002 s/physics step
        #   e.g. steps=50 -> 1.0 s, steps=100 -> 2.0 s, steps=500 -> 10 s
        t = self.steps * self.frame_skip * self.model.opt.timestep

        # middle + depth * cos(2*pi * frequency * t)
        #   cos swings +1 to -1, so the target swings middle+depth to middle-depth.
        #   0.25 Hz = one full cycle every 4 s. cos starts at +1 (top = standing).
        #
        # STAND (now):  0.78 + 0.0  * cos(...) = always 0.78 (normal standing height)
        # SQUAT:        0.68 + 0.10 * cos(...) = 0.78 -> 0.58 -> 0.78 every 4 s
        #               (0.05 = shallow/easier, 0.15 = deeper/harder)
        return 0.78 + 0.0 * np.cos(2 * np.pi * 0.25 * t) # 0.78 (standing) down to 0.58, every 4 s

    # ------------------------------------------------------------------
    # reset: runs at the START of every episode (and after it falls / times out).
    # Puts the robot back in the stand pose and returns the first observation.
    # ------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        # Required by Gymnasium: sets up its random number generator (seed).
        super().reset(seed=seed)

        # Load keyframe 0 ("stand"): pelvis at (0, 0, 0.79) facing forward,
        # joints in the stand pose (arms out, elbows 1.28), all speeds 0,
        # ctrl = stand motor targets.
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)

        # Recompute body positions/rotations (xpos, xmat) from that pose,
        # WITHOUT moving time forward. Otherwise xmat would be stale.
        mujoco.mj_forward(self.model, self.data)

        # Restart the clock, so the target wave starts at the top again.
        self.steps = 0

        # Gymnasium requires: (first observation, info dict).
        return self._get_obs(), {}

    # ------------------------------------------------------------------
    # step: ONE TURN. Called ~500 times per episode.
    #   policy picks 29 numbers -> step() moves the robot, runs physics,
    #   scores it -> returns (new obs, score, fell?, time up?, info)
    # step() doesn't learn anything: it just moves the robot and grades it.
    # PPO does the learning from those grades.
    # ------------------------------------------------------------------
    def step(self, action):
        # 1. MOVE: set the 29 motor targets = stand pose + the policy's adjustment.
        #    0.5 * action limits the adjustment to +-0.5 rad per joint.
        #    action = all zeros -> just hold the stand pose.
        #    e.g. knee: 0.0 (stand) + 0.5 * 0.4 = 0.2 rad
        #    [:] writes INTO the existing ctrl array instead of replacing it.
        self.data.ctrl[:] = self.default_ctrl + 0.5 * action

        # 2. RUN PHYSICS: hold those targets for 10 physics steps (0.02 s).
        #    Each mj_step = 0.002 s: motors push toward targets, gravity pulls,
        #    feet touch the floor. "_" = we don't need the loop counter.
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        # One more action done. Used for the time limit and for _target_h.
        self.steps += 1

        # 3. MEASURE
        # Pelvis height in meters (qpos[2] = z). ~0.79 standing, <0.4 = fallen.
        h = self.data.qpos[2]

        # How straight the pelvis is: 1 = straight up, 0 = sideways, <0 = upside down.
        # xmat[pelvis] = pelvis rotation as 9 numbers -> reshape to a 3x3 grid ->
        # [2, 2] = how much the pelvis's "up" direction points at the world's "up".
        upright = self.data.xmat[self.pelvis].reshape(3, 3)[2, 2]

        # How far off the height is. 0 = perfect, + = too high, - = too low.
        h_err = h -self._target_h()

        # 4. SCORE this turn (max ~1.5 per step, so ~750 for a perfect 500-step episode):
        #   np.exp(-100 * h_err**2)  height: 1.0 when perfect, ~0.37 at 10 cm off, ~0 at 20 cm
        #   + 0.5 * upright          up to 0.5 for keeping the torso straight
        #   - 0.01 * sum(action^2)   small penalty for big moves, so it doesn't flail
        # e.g. h_err = -0.03, upright = 0.98 -> 0.91 + 0.49 - 0.02 = 1.38
        rewards = np.exp(-100 * h_err**2) + 0.5 * upright - 0.01 * np.sum(np.square(action))

        # 5. DID IT END?
        # terminated = FELL (failure): pelvis below 0.4 m OR tilted more than ~45 deg.
        # Ending early loses all the future reward it could have earned,
        # which is what pushes it to stay up.
        terminated = bool(h < 0.4 or upright < 0.7)

        # truncated = TIME'S UP (not a failure): 500 actions = 10 s.
        truncated = self.steps >= self.max_steps

        # 6. REPORT the 5 things Gymnasium requires:
        #   observation (70 numbers, what it sees now), reward (this turn's score),
        #   terminated (fell?), truncated (time up?), info (extra, empty).
        # If terminated or truncated is True, SB3 calls reset().
        return self._get_obs(), rewards, terminated, truncated, {}


# Only runs when you do `python3 g1_stand_env.py` directly,
# NOT when another file does `from g1_stand_env import G1StandEnv`.
if __name__ == "__main__":
    check_env(G1StandEnv())          # tests spaces, dtypes, reset/step return values
    print("Environment check passed!")
