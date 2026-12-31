import time
import mujoco
import mujoco.viewer
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from g1_stand_env import G1StandEnv

env = DummyVecEnv([G1StandEnv])  # Wrap the environment in a DummyVecEnv for SB3 compatibility
env = VecNormalize.load("g1_stand_norm.pkl", env)  # Load the normalization statistics
env.training = False  # Set the environment to evaluation mode (no further normalization updates)
env.norm_reward = False  # Disable reward normalization for evaluation
model = PPO.load("g1_stand", env=env)  # Load the trained PPO model

sim = env.venv.envs[0].unwrapped  # Get the underlying Mujoco environment for direct simulation control
obs = env.reset()  # Reset the environment to get the initial observation


with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
    while viewer.is_running():  
        action, _ = model.predict(obs, deterministic=True)  # Get the action from the trained model
        obs, reward, done, info = env.step(action)  # Step the environment with the action
        viewer.sync()  # Sync the viewer with the simulation
        time.sleep(sim.frame_skip * sim.model.opt.timestep)  # Sleep to match the simulation speed
    