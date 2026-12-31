import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
import mujoco
import numpy as np
from pathlib import Path

class G1StandEnv(gym.Env):
    def __init__(self):
        scene = Path(__file__).resolve().parent / "unitree_g1" / "scene.xml"
        self.model = mujoco.MjModel.from_xml_path(str(scene))
        self.data = mujoco.MjData(self.model)#creates the changing state of the robot, including positions, velocities, and forces. model is the fixed robot description, data is what changes while it runs.
        self.max_steps = 500 #The time limit for one episode: after 500 steps, it ends and restarts
        self.frame_skip = 10 #1 action = 10 physical steps.
        self.default_ctrl = self.model.key_ctrl[0].copy()#the default motor commands from the XML file. This is a list of 29 numbers, one for each motor.
        self.pelvis = self.model.body("pelvis").id#the ID of the pelvis body, used to get its position and orientation from the data object.
        self.steps = 0 #counter for how many steps have been taken in the current episode. Starts at 0.
        
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(self.model.nu,), dtype=np.float32)#Tells SB3 what the policy outputs: model.nu numers (29, one per motor), each between -1 and 1. SB3 uses this to size the network's output.
        obs_size = len(self._get_obs())#cals _get_obs to get the size of the observation vector, which is the number of elements in the concatenated qpos and qvel arrays. 29 angles + 29 speeds = 58 total.
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(obs_size,), dtype=np.float32) #Tells SB3 what the policy sees: 58 numbers, any value. SB3 uses this to size the network's input.

    def _get_obs(self):
        return np.concatenate([self.data.qpos[2:7], self.data.qpos[7:], self.data.qvel, [self._target_h()]]).astype(np.float32)#the 29 joint angles, 29 joint speeds, gues them into one list of 58 numbers
    
    def _target_h(self):
        t = self.steps * self.frame_skip * self.model.opt.timestep#the time in seconds since the start of the episode
        return 0.68 + 0.10 * np.cos(2 * np.pi * 0.25 * t) # 0.78 (standing) down to 0.58, every 4 s
    
    def reset(self, seed=None, options=None):#runs at the start of each episode.
        super().reset(seed=seed)#sets up the random number generator so episodes can be repeated with a seed
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)#put the robot back to its starting state: all joints at 0, the base at its XML position, speeds at 0.
        mujoco.mj_forward(self.model, self.data)#recomputes all positions from those angles
        self.steps = 0#restart the step counter for the new episode
        return self._get_obs(), {}#gymnasium requires reset to return the first observation and an info dict
    
    def step(self, action):#runs every step
        self.data.ctrl[:] = self.default_ctrl + 0.5 * action
        for _ in range(self.frame_skip):#run 10 physics steps for each action
            mujoco.mj_step(self.model, self.data)#run one physics step
        self.steps += 1#increment the step counter
        h = self.data.qpos[2]#the height of the pelvis, which is the 3rd element of qpos
        upright = self.data.xmat[self.pelvis].reshape(3, 3)[2, 2]#the z-axis of the pelvis, which is the 9th element of xmat. If it's 1, the pelvis is upright; if it's 0, it's flat on the ground.
        h_err = h -self._target_h()#the difference between the current height and the target height
        rewards = np.exp(-100 * h_err**2) + 0.5 * upright - 0.01 * np.sum(np.square(action))
        terminated = bool(h < 0.4 or upright < 0.7)
        truncated = self.steps >= self.max_steps
        return self._get_obs(), rewards, terminated, truncated, {}#return 5 things

if __name__ == "__main__":
    check_env(G1StandEnv())
    print("Environment check passed!")