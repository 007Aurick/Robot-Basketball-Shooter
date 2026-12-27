# RL Training Guide (Gymnasium + Stable-Baselines3 + MuJoCo)

A reference for building and training RL policies in this repo without needing to look anything else up. Start with `mujoco_menagerie/cartpole.py`, then build a G1 environment with the same pieces.

## Contents
1. [Setup](#1-setup)
2. [The RL loop in one picture](#2-the-rl-loop-in-one-picture)
3. [The 5-line training template](#3-the-5-line-training-template)
4. [Gymnasium commands](#4-gymnasium-commands)
5. [Stable-Baselines3 commands](#5-stable-baselines3-commands)
6. [Reading the training output](#6-reading-the-training-output)
7. [Writing your own environment](#7-writing-your-own-environment)
8. [MuJoCo commands you'll use inside an environment](#8-mujoco-commands-youll-use-inside-an-environment)
9. [Designing rewards](#9-designing-rewards)
10. [Debugging checklist](#10-debugging-checklist)
11. [When to move to GPU frameworks](#11-when-to-move-to-gpu-frameworks)
12. [Practice exercises](#12-practice-exercises)

---

## 1. Setup

```bash
source ~/mjenv/bin/activate          # ALWAYS first, in every new terminal (prompt shows (mjenv))
pip install mujoco numpy "gymnasium[classic-control]" stable-baselines3
pip install torch --index-url https://download.pytorch.org/whl/cpu   # small CPU-only torch
```

| Problem | Fix |
| --- | --- |
| `No module named pygame` | `pip install pygame` (needed for CartPole's window) |
| numpy / scipy import errors | you're not in the venv, run `source ~/mjenv/bin/activate` |
| install takes ~10 GB | default torch pulled CUDA libraries, reinstall the CPU version above, then `pip cache purge` |
| red pip errors about `launch-ros` | ROS2 is sourced in your terminal, safe to ignore |

---

## 2. The RL loop in one picture

```
        observation (what the robot sees)
   ┌──────────────────────────────────────┐
   │                                      ▼
ENVIRONMENT                            POLICY (neural network)
(physics + reward)                        │
   ▲                                      │
   └──────────────────────────────────────┘
        action (what the robot does)

every step:  observe -> act -> physics -> reward -> (learn) -> repeat
```

| Term | Meaning | CartPole | G1 |
| --- | --- | --- | --- |
| **observation** | numbers the policy sees | 4 (cart pos/speed, pole angle/spin) | joint angles, speeds, tilt (~65) |
| **action** | what the policy outputs | 0 or 1 (left/right) | 29 motor targets → `data.ctrl` |
| **reward** | score for this step | +1 if the pole is up | your formula (upright, speed, ...) |
| **episode** | one attempt, from reset until it ends | until the pole falls | until the robot falls |
| **terminated** | episode ended because it failed | pole tipped | pelvis too low |
| **truncated** | episode ended because of a time limit | 500 steps | your `max_steps` |
| **policy** | the brain that maps observation → action | MLP network | MLP network |
| **training** | trying things and adjusting the brain toward higher reward | `model.learn(...)` | `model.learn(...)` |

---

## 3. The 5-line training template

Every SB3 project is this. Only step 1 changes between problems.

```python
import gymnasium as gym
from stable_baselines3 import PPO

env = gym.make("CartPole-v1")                 # 1. environment (or your own: env = G1StandEnv())
model = PPO("MlpPolicy", env, verbose=1)      # 2. learner
model.learn(total_timesteps=50_000)           # 3. train
model.save("cartpole_ppo")                    # 4. save

obs, _ = env.reset()                          # 5. use it
for _ in range(1000):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, _ = env.reset()
```

---

## 4. Gymnasium commands

| Command | What it does | Returns |
| --- | --- | --- |
| `gym.make("CartPole-v1")` | create a built-in environment | env |
| `gym.make("CartPole-v1", render_mode="human")` | same, with a window | env |
| `env.reset()` | start a new episode | `obs, info` |
| `env.reset(seed=0)` | start with a fixed random seed (repeatable) | `obs, info` |
| `env.step(action)` | apply one action, advance one step | `obs, reward, terminated, truncated, info` |
| `env.action_space` | what actions are allowed | e.g. `Discrete(2)`, `Box(-1, 1, (29,))` |
| `env.observation_space` | shape of the observation | e.g. `Box(-inf, inf, (4,))` |
| `env.action_space.sample()` | a random valid action (useful for testing) | action |
| `env.close()` | close windows / free resources | None |

**Spaces** (how you describe actions and observations):

```python
gym.spaces.Discrete(2)                                    # choose one of 0, 1
gym.spaces.Box(-1.0, 1.0, shape=(29,), dtype=np.float32)  # 29 numbers, each in [-1, 1]
gym.spaces.Box(-np.inf, np.inf, shape=(65,), dtype=np.float32)  # 65 numbers, any value
```

**Random-policy test** (what "untrained" looks like):

```python
obs, _ = env.reset()
for _ in range(500):
    obs, reward, terminated, truncated, _ = env.step(env.action_space.sample())
    if terminated or truncated:
        obs, _ = env.reset()
```

---

## 5. Stable-Baselines3 commands

### Create, train, save, load

| Command | What it does |
| --- | --- |
| `PPO("MlpPolicy", env, verbose=1)` | PPO with a fully connected network; `verbose=1` prints the table |
| `model.learn(total_timesteps=N)` | train for N environment steps |
| `model.learn(N, reset_num_timesteps=False)` | keep training an existing model (continues the step count) |
| `model.save("name")` | save to `name.zip` |
| `PPO.load("name")` | load a saved model (no retraining) |
| `PPO.load("name", env=env)` | load and attach an env, so you can keep training |
| `model.predict(obs)` | pick an action (with a little randomness) → `action, state` |
| `model.predict(obs, deterministic=True)` | always pick the best action (use this when watching) |

### Common PPO settings (and their defaults)

```python
model = PPO(
    "MlpPolicy", env,
    learning_rate=3e-4,   # how big each update is. Too high = unstable, too low = slow
    n_steps=2048,         # steps collected before each update
    batch_size=64,        # chunk size when learning from those steps
    n_epochs=10,          # passes over the collected data per update
    gamma=0.99,           # how much future reward matters (closer to 1 = plans further ahead)
    ent_coef=0.0,         # bonus for random exploration (try 0.01 if it gets stuck early)
    clip_range=0.2,       # limits how much the policy changes per update (PPO's safety belt)
    policy_kwargs=dict(net_arch=[256, 256]),   # network size: 2 hidden layers of 256
    tensorboard_log="./tb_logs/",              # save curves for TensorBoard
    verbose=1,
)
```

Change **one setting at a time**, so you know what caused the difference.

### Useful helpers

```python
from stable_baselines3.common.env_checker import check_env
check_env(G1StandEnv())        # checks your custom env follows the Gymnasium rules (run this first!)

from stable_baselines3.common.env_util import make_vec_env
env = make_vec_env(lambda: G1StandEnv(), n_envs=4)   # 4 copies at once = faster data collection
```

### TensorBoard (training curves as graphs)

```bash
pip install tensorboard
tensorboard --logdir ./tb_logs/     # then open http://localhost:6006
```

---

## 6. Reading the training output

The table SB3 prints every update:

| Field | Meaning | What you want |
| --- | --- | --- |
| **`ep_rew_mean`** | average total reward per episode | **going up** (the main one to watch) |
| **`ep_len_mean`** | average episode length (steps) | up, if longer = better (staying alive) |
| `total_timesteps` | steps trained so far | just a counter |
| `fps` | training speed (steps per second) | higher = faster |
| `iterations` | number of updates so far | counter |
| `approx_kl` | how much the policy changed this update | small (~0.01); big jumps = unstable |
| `clip_fraction` | how often PPO's safety clip kicked in | ~0.05–0.2 is normal |
| `entropy_loss` | randomness of the policy (more negative = more random) | slowly moves toward 0 as it gets confident |
| `explained_variance` | how well the value network predicts reward (1 = perfect) | trends toward 1 |
| `value_loss` | error of the value network | goes down over time |
| `policy_gradient_loss`, `loss` | internal training losses | not very meaningful alone, ignore at first |

**Example from CartPole:** `ep_rew_mean` went 20 → 139 → 399 over ~50,000 steps (max is 500). That's healthy learning.

**Warning signs:**
- `ep_rew_mean` flat for a long time → reward too hard to find, or bad observation
- `ep_rew_mean` goes up then crashes → learning rate too high, or the robot found a reward loophole
- reward high but the robot looks wrong → **reward hacking**, so fix the reward (section 9)

---

## 7. Writing your own environment

Every custom environment is a class with these pieces. This is the G1 skeleton:

```python
import numpy as np
import gymnasium as gym
import mujoco

class MyEnv(gym.Env):
    def __init__(self):
        # load MuJoCo, find bodies/joints, set limits
        self.model = mujoco.MjModel.from_xml_path("unitree_g1/scene.xml")
        self.data = mujoco.MjData(self.model)
        self.max_steps = 1000
        self.steps = 0

        # REQUIRED: action_space and observation_space
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(self.model.nu,), dtype=np.float32)
        obs_size = len(self._get_obs())
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(obs_size,), dtype=np.float32)

    def _get_obs(self):
        # what the policy sees -> one flat float32 array
        return np.concatenate([self.data.qpos[7:], self.data.qvel[6:]]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)           # REQUIRED first line (sets up self.np_random)
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.steps = 0
        return self._get_obs(), {}         # REQUIRED: (obs, info)

    def step(self, action):
        self.data.ctrl[:] = action         # action -> motors (usually scaled, see section 8)
        mujoco.mj_step(self.model, self.data)
        self.steps += 1

        reward = 1.0                       # your formula (section 9)
        terminated = False                 # failed? (fell over)
        truncated = self.steps >= self.max_steps   # time limit
        return self._get_obs(), reward, terminated, truncated, {}   # REQUIRED: 5 values
```

**Rules that break training if you forget them:**
- `reset()` must call `super().reset(seed=seed)` and return `(obs, info)`
- `step()` must return exactly 5 values, in order: `obs, reward, terminated, truncated, info`
- observations must be `float32` and the same length every time
- run `check_env(MyEnv())` before training. It catches most of these.

---

## 8. MuJoCo commands you'll use inside an environment

### State (for observations and rewards)

| Command | What it is (G1) |
| --- | --- |
| `data.qpos[0:3]` | pelvis position x, y, z (z = height) |
| `data.qpos[3:7]` | pelvis orientation quaternion (w, x, y, z); `1 0 0 0` = upright |
| `data.qpos[7:]` | the 29 joint angles |
| `data.qvel[0:3]` | pelvis linear velocity (`qvel[0]` = forward speed) |
| `data.qvel[3:6]` | pelvis angular velocity (spin) |
| `data.qvel[6:]` | the 29 joint speeds |
| `data.xpos[body_id]` | world (x, y, z) of a body |
| `data.xmat[body_id].reshape(3,3)[2,2]` | "uprightness" of a body: 1 = vertical, 0 = sideways |
| `data.site_xpos[site_id]` | world position of a site (e.g. `left_foot`) |
| `data.actuator_force` | current motor forces (for energy penalties) |

### Lookups

```python
model.body("pelvis").id
model.site("left_foot").id
model.joint("left_knee_joint").qposadr[0]   # slot in qpos
model.joint("left_knee_joint").dofadr[0]    # slot in qvel
model.actuator("left_knee_joint").id        # slot in ctrl
model.key("stand").id                       # keyframe index
```

### Actions → motors

```python
lo, hi = model.actuator_ctrlrange.T                       # each motor's allowed range
default = model.key_ctrl[model.key("stand").id]           # stand-pose targets
data.ctrl[:] = np.clip(default + 0.5 * action, lo, hi)    # action in [-1,1] -> offset around stand pose
```

Scaling actions around a default pose (instead of using raw `[-1, 1]`) makes learning much easier.

### Reset and stepping

```python
mujoco.mj_resetData(model, data)                          # all zeros
mujoco.mj_resetDataKeyframe(model, data, model.key("stand").id)   # start in the stand pose
mujoco.mj_forward(model, data)                            # recompute positions (no time passes)
for _ in range(frame_skip):                               # run several physics steps per action
    mujoco.mj_step(model, data)
```

`frame_skip` = how many physics steps per policy action. 10 steps at 0.002 s each means the policy acts at 50 Hz.

### Adding randomness on reset (makes policies robust)

```python
data.qpos[7:] += self.np_random.uniform(-0.05, 0.05, size=model.nq - 7)
```

---

## 9. Designing rewards

A reward is a **sum of weighted terms**, computed every step:

```python
reward = (
    1.0                                         # alive bonus: +1 per step not fallen
    + 1.0 * upright                             # stay vertical (0 to 1)
    + 2.0 * np.exp(-4 * (speed - target)**2)    # track a target value (peaks at 1 when exact)
    - 0.01 * np.sum(np.square(action))          # penalty: big/jerky actions
)
```

| Pattern | Use it for | Example |
| --- | --- | --- |
| **constant bonus** | "stay alive" | `+1.0` |
| **linear** | more is better | `+ 1.0 * upright` |
| **`exp(-k * error**2)`** | hit a target exactly | speed tracking, matching a pose |
| **squared penalty** | small is better | `- 0.01 * sum(action**2)` |
| **termination** | hard failures | `terminated = height < 0.5` |

**Tips:**
- start with **2–3 terms**, get those working, then add more
- keep terms roughly the same size (check by printing them for a few steps)
- `exp(-k * err²)`: bigger `k` = stricter (only rewards very close matches)
- watch the robot, not just the number. A high reward with weird behavior means a loophole.
- common loopholes: vibrating forward, hopping on one leg, falling *forward* fast for speed reward, standing still because moving is penalized too much

---

## 10. Debugging checklist

1. **`check_env(MyEnv())` passes?**
2. **Random actions run without crashing?** (section 4 random-policy test)
3. **Print one step:** obs shape, reward value, terminated. Do they make sense?
4. **Reward going up at all?** If flat: the reward is too hard to find, so add an easier term (like the alive bonus)
5. **Episodes ending instantly?** Your termination condition may be too strict (check the starting height)
6. **Robot does something dumb but scores well?** Reward hacking, so add a penalty for that behavior
7. **Training very slow?** Expected for humanoids on CPU, see section 11

---

## 11. When to move to GPU frameworks

| | SB3 on laptop CPU | mjlab / MuJoCo Playground (GPU) |
| --- | --- | --- |
| robots in parallel | 1 (or a few) | thousands |
| good for | CartPole, learning, G1 standing | G1 walking, motion tracking, backflips |
| PPO library | Stable-Baselines3 | rsl_rl / Brax PPO |
| where | your laptop | Colab GPU / cloud GPU |

The concepts in this guide (observation, action, reward, termination, reading `ep_rew_mean`) carry over directly. The GPU frameworks have their reward terms in config files, so you'll recognize every piece.

---

## 12. Practice exercises

CartPole:
- [ ] Train with 5k, 20k, 50k, 100k steps. When does it reach 500?
- [ ] Load `cartpole_ppo.zip` and watch it without retraining (`PPO.load`)
- [ ] Watch a random policy for comparison
- [ ] Change `learning_rate` to `3e-3` and to `3e-5`. What happens to `ep_rew_mean`?
- [ ] Try another built-in env: `"Acrobot-v1"` or `"MountainCar-v0"`. Does the same template work?

G1:
- [ ] Write `G1StandEnv` from the skeleton in section 7 (stand pose reset, alive + upright reward, fall termination)
- [ ] Run `check_env` on it
- [ ] Train 200k steps and watch `ep_len_mean`. Does it stay up longer?
- [ ] Add a forward-speed reward term and see what weird gait it invents
