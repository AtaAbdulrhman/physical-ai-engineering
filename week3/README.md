# Week 3: Imitation learning

Teach a robot by showing it what to do. You'll train your first policies on the dataset you built in week 2, see exactly why the simplest approach fails, fix it, and learn to measure results honestly.

| Day | Notebook | You learn |
|---|---|---|
| 1 | [day1](day1.ipynb) | Behavior cloning from scratch; why low training loss is not success; compounding errors |
| 2 | [day2](day2.ipynb) | Action chunking: from 3% to 80%+ success with one idea; how often to re-plan |
| 3 | [day3](day3.ipynb) | A policy that sees: a small CNN on camera pictures, data augmentation, failure maps |
| 4 | [day4](day4.ipynb) | ACT with LeRobot: `lerobot-train`, loading checkpoints with pre/post-processors, running in sim |
| 5 | [day5](day5.ipynb) | Honest evaluation: confidence intervals, seeds, unseen scenes, data-scaling curves |
| ✍️ | [EXERCISE](EXERCISE.ipynb) | Beat your own camera policy, and prove it |

**Setup:** `uv sync --extra learning` (or `pip install "lerobot[dataset,training]==0.7.0"`). Days 1, 2 and 5 run on any laptop in minutes. Days 3 and 4 need the `pick_cube_v1` dataset from the week 2 exercise (the notebooks build it if missing). **Day 4 needs a GPU** to train ACT for real (Colab T4 is fine); on a CPU it only runs a short pipeline check.

New helper this week: [`physai/policies.py`](../physai/policies.py) (policies, training loop, closed-loop evaluation, confidence intervals).
