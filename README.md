# Physical AI Engineering

### An 8-week, hands-on journey from a simulated robot arm to vision-language-action models on real hardware

<p align="center"><img src="assets/week1_pick.gif" width="460" alt="A simulated robot arm picks up a red cube and places it on a green target"></p>

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)
![MuJoCo](https://img.shields.io/badge/MuJoCo-3.x-0A7BBB)
![LeRobot](https://img.shields.io/badge/LeRobot-0.7-FF9D00)
![No robot needed](https://img.shields.io/badge/robot-not%20required-2ea44f)
![License](https://img.shields.io/badge/License-MIT-blue)

AI is leaving the screen. Robots that **see, understand an instruction, and act** (physical AI) are moving from research labs into factories, warehouses and homes. This course teaches you how they are built, one runnable notebook at a time.

- **No robot needed.** Every lesson runs in simulation ([MuJoCo](https://mujoco.org)). If you do have a robot, week 7 shows you how to connect it.
- **No expensive GPU needed.** Week 1 runs on any laptop. Training runs on free Google Colab.
- **Learn by doing.** Each day is one notebook: run every cell, read the output, change things, break things.
- **From first principles to state of the art.** We start with kinematics and PD control, and end by fine-tuning and deploying **π0.5**, a vision-language-action (VLA) model.

## The 8 weeks

| Week | Topic | You'll build | Status |
|---|---|---|---|
| [1](week1) | **Robot basics in simulation** | A pick-and-place arm from scratch: kinematics, IK, PD control, a scripted expert | ✅ ready |
| [2](week2) | **Robot data** | Your own LeRobot dataset from simulated demos; explore real datasets on the Hub | ✅ ready |
| [3](week3) | **Imitation learning** | Behavior cloning from scratch, action chunking, a camera policy, ACT with LeRobot | ✅ ready |
| [4](week4) | **Vision-language-action models** | Run pretrained π0.5 and SmolVLA in a simulation benchmark | 🔜 |
| [5](week5) | **Fine-tuning π0.5** | Fine-tune a VLA on your own task and measure it honestly | 🔜 |
| [6](week6) | **Simulation and digital twins** | A work cell in sim, a twin driven by real logs, domain randomization | 🔜 |
| [7](week7) | **Edge deployment** | A policy server on an NVIDIA Jetson, with latency budget and safety checks | 🔜 |
| [8](week8) | **Capstone** | One task end to end: sim ➜ data ➜ train ➜ evaluate ➜ deploy | 🔜 |

A new week is published as soon as it's tested. ⭐ Star or watch the repo to get notified.

## Start in 2 minutes

**Easiest:** open [week1/day1.ipynb](week1/day1.ipynb) and click **Open in Colab**. Nothing to install.

**On your computer** (full instructions and Windows notes in [setup/SETUP.md](setup/SETUP.md)):

```bash
git clone https://github.com/AtaAbdulrhman/physical-ai-engineering.git
cd physical-ai-engineering
uv sync                                   # installs everything into .venv
uv run python setup/diagnostics.py        # checks physics + rendering
uv run jupyter lab                        # then open week1/day1.ipynb
```

Something broken? → [setup/TROUBLESHOOTING.md](setup/TROUBLESHOOTING.md)

## How the repo is organized

```
physical-ai-engineering/
├── week1/ ... week8/        one folder per week: day1-5 notebooks + an EXERCISE (+ solutions/)
├── physai/                  small helper package used by the notebooks (read it! it's short)
│   └── assets/              robot models (MuJoCo XML)
├── guides/                  background: NumPy for robots, frames and rotations, compute options
├── setup/                   install guide, diagnostics script, troubleshooting
└── community-contributions/ your solutions and extensions
```

## Who is this for?

- **Software / ML engineers** who want to move into robotics.
- **Robotics / automation engineers** who want to add modern learning-based methods to their toolbox.
- **Students** who want a practical path into physical AI.

You should be comfortable with basic Python. Everything else (NumPy, linear algebra, robotics, PyTorch) is introduced when it's needed. Short guides fill the gaps.

## How to get the most out of it

1. **Run every cell** and look at the output before moving on.
2. **Do the "Your turn" tasks** at the end of each day. That's where the learning happens.
3. **Do the weekly exercise**, then compare with the solution.
4. **Share your work** in [community-contributions](community-contributions/README.md) and post about it (tag me, I'd love to see it).

## About

I'm Abdulrhman, a robotics engineer working on imitation learning and VLA models for industrial robot arms. I built this course to be the one I wish I'd had: practical, honest about what fails, and runnable without a lab.

- LinkedIn: [abdulrhman-abdullah-atta](https://www.linkedin.com/in/abdulrhman-abdullah-atta/)
- Related: [π0.5 on NVIDIA Jetson](https://github.com/AtaAbdulrhman/pi05-on-jetson), a deployment guide used in week 7

Questions, mistakes, ideas? Please [open an issue](../../issues).

## License

MIT. See [LICENSE](LICENSE). Use it, remix it, teach with it.
