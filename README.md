# 🤖 G1 Humanoid Actions
A growing collection of things I've taught a simulated Unitree G1 humanoid to do in MuJoCo: scripted motions, a physics-based basketball shot, forward and inverse kinematics, and (next) learned behaviors with reinforcement learning. This repo is how I'm learning humanoid control from the ground up, one action at a time.

![MuJoCo](https://img.shields.io/badge/MuJoCo-Physics%20Sim-orange)
![Python](https://img.shields.io/badge/Python-3.10+-yellow)
![NumPy](https://img.shields.io/badge/NumPy-Math-013243)
![mink](https://img.shields.io/badge/mink-IK-blueviolet)
![RL](https://img.shields.io/badge/RL-in%20progress-lightgrey)

## 🚀 Demo: Free Throw

![Preview](https://img.youtube.com/vi/xAtxTEY-L5U/0.jpg)

▶️ Full Demo: https://www.youtube.com/watch?v=xAtxTEY-L5U

## ✅ What It Can Do So Far

| Action | Script | How it works |
| --- | --- | --- |
| 🏀 **Free throw / top-of-the-key shot** | `ShotAnalysis.py` | Projectile-motion solver computes release angle and velocity; the G1 runs a scripted throw and releases the ball at the right instant |
| 🙆 **T-pose + wave** | `Tpose.py` | Joint-space control: time-based phases (`t % cycle`), position-servo targets via `data.ctrl`, sine-wave shoulder yaw for the wave |
| 📐 **Forward kinematics (2-link arm)** | `stickfk.py` | FK written by hand: shoulder + elbow angles → elbow and hand positions |
| 📐 **Forward kinematics (G1 arm)** | `FK.py` | Sets joint angles in `qpos`, runs `mj_forward`, reads the hand position from `xpos` while the arm moves |
| 🎯 **IK check (slider solution)** | `IK.py` | Verifies joint angles found by hand with the viewer's sliders by measuring hand-to-ball distance |
| 🦾 **Reach a ball with the motors** | `IK_Move.py` | Sends the IK answer to the arm's position servos (`ctrl` + `mj_step`) so the arm reaches the ball with physics |
| 🧠 **Automatic IK with mink** | `IK_mink.py` | [mink](https://github.com/kevinzakka/mink) solves the arm angles from the ball's position (hand task + pelvis pin + posture task), then the motors move the arm there |
| 🎓 **First RL training (CartPole)** | `cartpole.py` | PPO (Stable-Baselines3) learns to balance a pole from a +1-per-step reward; reward went 20 → ~400 in about 50k steps |

## 🏀 The Basketball Shot
Given a fixed distance and hoop height, the system computes the required release angle and velocity using projectile motion, then drives the G1 through a scripted joint-space throw (hold pose → shoot pose) in [MuJoCo](https://mujoco.org/), releasing the ball at the correct point to sink the shot.

- 🎯 Analytical projectile-motion solver for release angle/velocity
- 🏟️ Basketball, hoop, backboard, and court modeled in MJCF (`worlds/court.xml`)
- 📏 Straight-on shots from the free-throw line and top of the key using one solver

## 🧭 What I've Learned Building This
- **Joint-space control:** `data.ctrl` sets target angles for the G1's position servos (`kp=500`); `mj_step` lets physics move the joints there
- **qpos vs ctrl vs xpos:** joint angles (with the 7-number floating base up front) vs motor commands vs world positions of bodies
- **FK and IK:** by hand on a 2-link arm, then on the G1's 7-DoF arm, then automatically with a damped least-squares Jacobian solver and with mink
- **Debugging real issues:** the solver moving the whole floating base instead of the arm, targeting the wrist instead of the palm, and numpy/scipy version clashes (fixed with a venv)

## 🗺️ Roadmap

**Reinforcement learning (in progress)**
- [x] PPO on CartPole (sanity check for the RL pipeline)
- [ ] G1 standing policy: custom Gymnasium environment (observation, action, reward, termination)
- [ ] G1 walking: GPU training with an existing framework (mjlab / MuJoCo Playground), then reward tuning
- [ ] Motion tracking: G1 imitates a reference clip (squat first)
- [ ] 🥊 Iconic UFC knockout: video → 3D pose → retarget to G1 ([GMR](https://arxiv.org/abs/2510.02252)) → RL tracking policy throws the punch with real balance
- [ ] Backflip via motion tracking (`Backflip.py`, placeholder)

**Basketball**
- [ ] Grab the ball: weld constraint ("magnet") that locks the ball to the hand when close
- [ ] IK targets the palm (site) instead of the wrist link, with palm orientation
- [ ] Arbitrary court positions and lateral offsets
- [ ] RL-learned shot (swing speed + release timing)

**Systems**
- [ ] ROS2 bridge: MuJoCo sim node + IK node + policy node talking over topics

## 🛠️ Tech Stack
- **Simulation:** MuJoCo
- **Robot model:** Unitree G1 (29-DoF) via [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
- **Language / math:** Python, NumPy
- **IK:** mink (+ a hand-written Jacobian solver)
- **RL (planned):** Gymnasium, Stable-Baselines3 (PPO), mjlab / MuJoCo Playground

## ⚙️ Getting Started
```bash
git clone https://github.com/007Aurick/G1-Humanoid-actions.git
cd G1-Humanoid-actions

# recommended: isolated environment (avoids clashes with ROS2's system Python)
python3 -m venv ~/mjenv
source ~/mjenv/bin/activate
pip install mujoco numpy mink daqp

cd mujoco_menagerie
python Tpose.py        # T-pose + wave
python FK.py           # forward kinematics demo
python IK_mink.py      # automatic IK: reach the ball
python ShotAnalysis.py # basketball shot
```
On WSL, the viewer window can open behind your editor. Check the taskbar.

📘 **RL reference:** [`docs/RL_GUIDE.md`](docs/RL_GUIDE.md) covers every Gymnasium / Stable-Baselines3 / MuJoCo command used for training, how to read the training output, how to write a custom environment, and reward design.

## Tags
`#robotics` `#mujoco` `#humanoid` `#unitreeg1` `#simulation` `#kinematics` `#inversekinematics` `#reinforcementlearning` `#basketball` `#physicssimulation` `#python`

## Author

**Aurick Anwar**
