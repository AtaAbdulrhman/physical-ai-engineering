# Guide 3: Where to run things

Physical AI needs three kinds of compute. You don't need to own any of them to finish this course.

| Job | When in the course | Free option | If you want more |
|---|---|---|---|
| **Simulate and render** | every week | your laptop, or Colab | any PC with an NVIDIA GPU |
| **Train policies** | weeks 3-6 | Colab free T4 (small models: ACT, Diffusion, SmolVLA) | Colab Pro, a cloud A100/H100, or Hugging Face Jobs for π0.5 |
| **Run a policy next to a robot** | week 7 | your PC's GPU | an NVIDIA Jetson Orin (an "edge" computer) |

## Rules of thumb

- **Week 1 needs no GPU.** MuJoCo physics runs on the CPU, and is very fast.
- **Rendering** many camera pictures is much faster with a GPU (EGL). On CPU-only Linux, use `MUJOCO_GL=osmesa` (slow but works).
- **Small policies** (a few million parameters) train in under an hour on a free T4.
- **VLA models** like π0.5 have billions of parameters. Fine-tuning needs a big GPU (40-80 GB) for a few hours. In week 5 we show the cheapest way, and a smaller model you can train for free.
- **Inference on the robot** has to be fast (10-50 actions per second). Week 7 is all about that.

## Hugging Face account

From week 2 you'll download datasets and models from the [Hugging Face Hub](https://huggingface.co). Make a free account and a read token (Settings ▸ Access Tokens). Never commit your token to Git: put it in a `.env` file (already in `.gitignore`) or use `huggingface-cli login`.
