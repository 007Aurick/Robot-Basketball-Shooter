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
        self.max_steps = 1000 #The time limit for one episode: after 1000 steps, it ends and restarts
        self.steps = 0 #counter for how many steps have been taken in the current episode. Starts at 0.
        
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(self.model.nu,), dtype=np.float32)#Tells SB3 what the policy outputs: model.nu numers (29, one per motor), each between -1 and 1. SB3 uses this to size the network's output.
        obs_size = len(self._get_obs())#cals _get_obs to get the size of the observation vector, which is the number of elements in the concatenated qpos and qvel arrays. 29 angles + 29 speeds = 58 total.
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(obs_size,), dtype=np.float32) #Tells SB3 what the policy sees: 58 numbers, any value. SB3 uses this to size the network's input.

    def _get_obs(self):
        return np.concatenate([self.data.qpos[7:], self.data.qvel[6:]]).astype(np.float32)#the 29 joint angles, 29 joint speeds, gues them into one list of 58 numbers
    
    def reset(self, seed=None, options=None):#runs at the start of each episode.
        super().reset(seed=seed)#sets up the random numberr generator so episodes can be repeated with a seed
        mujoco.mj_resetData(self.model, self.data)#Put the robot back to its starting state: all joints at 0, the base at its XML position, speeds at 0.
        mujoco.mj_forward(self.model, self.data)#recomputs all positions from those angles
        self.steps = 0#restart the step counter for the new episode
        return self._get_obs(), {}#gymnasium requires reset to return the first observation and an info dict
    
    def step(self, action):#runs every step
        self.data.ctrl[:] = action# put the policy 29 numbers into motor commands. Right now the raw -1 to 1 values
        mujoco.mj_step(self.model, self.data)
        self.steps += 1

        rewards = 1.0#the score for this step. The score for this step. For now a costant +1
        terminated = False#did it fal? never for now
        truncated = self.steps >= self.max_steps#did it hit the time limit? yes if steps is 1000 or more
        return self._get_obs(), rewards, terminated, truncated, {}#return 5 things

check_env(G1StandEnv())
print("Environment check passed!")