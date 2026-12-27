# cartpole.py
# First RL training: teach a cart to balance a pole using PPO.
# Full explanation of every command: docs/RL_GUIDE.md
#
# Run (inside the venv):
#   source ~/mjenv/bin/activate
#   python cartpole.py

import gymnasium as gym              # environments (the "problems" for RL to solve)
from stable_baselines3 import PPO    # the RL algorithm (the "learner")


# 1. ENVIRONMENT: CartPole
#    observation = 4 numbers: cart position, cart speed, pole angle, pole spin speed
#    action      = 0 (push left) or 1 (push right)
#    reward      = +1 every step the pole stays up
#    episode ends when the pole tips too far, the cart leaves the track, or 500 steps pass
env = gym.make("CartPole-v1")

# 2. LEARNER: PPO with a small neural network ("MlpPolicy" = fully connected layers)
#    verbose=1 prints the training table (watch ep_rew_mean go up)
model = PPO("MlpPolicy", env, verbose=1)

# 3. TRAIN: 5000 steps of trial and error.
#    More steps = better policy (50_000 gets close to the max score of 500).
model.learn(total_timesteps=5000)

# 4. SAVE the trained brain to cartpole_ppo.zip
#    (load it later with: model = PPO.load("cartpole_ppo"), no retraining needed)
model.save("cartpole_ppo")

# 5. WATCH: same environment, but with a window (render_mode="human", needs pygame)
env = gym.make("CartPole-v1", render_mode="human")
obs, _ = env.reset()                 # start an episode -> first observation

for _ in range(1000):
    # the trained brain picks an action from what it sees
    # (add deterministic=True to always pick its best action, no randomness)
    action, _ = model.predict(obs)

    # apply the action -> new observation, reward, and whether the episode ended
    obs, reward, terminated, truncated, info = env.step(action)

    # terminated = failed (pole fell), truncated = hit the time limit
    if terminated or truncated:
        obs, _ = env.reset()         # start a new episode

env.close()                          # close the window
