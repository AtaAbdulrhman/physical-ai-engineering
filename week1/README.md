# Week 1: Robot basics in simulation

<p align="center"><img src="../assets/week1_pick.gif" width="420" alt="A simulated 4-joint arm picks a red cube and places it on a green target"></p>

By the end of this week you will have built that: a robot arm that picks and places a cube, written from scratch with kinematics and control. Then you'll break it, and see why we need learning.

| Day | Notebook | You learn |
|---|---|---|
| 1 | [day1](day1.ipynb) | What physical AI is, the sense-decide-act loop, MuJoCo `model` and `data`, your first motor command |
| 2 | [day2](day2.ipynb) | Forward kinematics, joint space vs task space, the workspace |
| 3 | [day3](day3.ipynb) | Inverse kinematics: analytic, Jacobian, damped least squares, singularities |
| 4 | [day4](day4.ipynb) | PD control, control frequency, smooth trajectories, why policies output targets |
| 5 | [day5](day5.ipynb) | A scripted pick-and-place expert, success rates, recording your first demonstrations |
| ✍️ | [EXERCISE](EXERCISE.ipynb) | Make the expert robust to a noisy cube position |

Helpers used this week live in [`physai/`](../physai): short files you're encouraged to read.
New to NumPy or rotations? See [guides/01](../guides/01_numpy_for_robots.ipynb) and [guides/02](../guides/02_frames_and_rotations.ipynb) first.
