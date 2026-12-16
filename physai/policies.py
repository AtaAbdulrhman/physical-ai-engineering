"""Small policies we train from scratch in week 3, and a closed-loop evaluator.

Everything is plain PyTorch so you can read it in one go:
- MLPPolicy : low-dimensional inputs -> a chunk of K actions
- CNNPolicy : camera picture + robot state -> a chunk of K actions
- fit       : a minimal training loop (mean squared error)
- evaluate  : run a policy in the simulator on random scenes and report the success rate
"""
import mujoco
import numpy as np
import torch
import torch.nn as nn

from .data import random_scene, robot_state
from .pick import move_bowl, reset, success
from .sim import render


class Normalizer:
    """Scale every input/output dimension to mean 0, std 1 (and back)."""

    def __init__(self, x):
        x = torch.as_tensor(x, dtype=torch.float32).reshape(-1, x.shape[-1])
        self.mean, self.std = x.mean(0), x.std(0) + 1e-6

    def __call__(self, x):
        return (torch.as_tensor(x, dtype=torch.float32) - self.mean) / self.std

    def undo(self, x):
        return x * self.std + self.mean


class MLPPolicy(nn.Module):
    """obs (D numbers) -> K future actions (K x 5)."""

    def __init__(self, obs_dim, chunk=1, act_dim=5, hidden=256):
        super().__init__()
        self.chunk, self.act_dim = chunk, act_dim
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, chunk * act_dim))

    def forward(self, obs):
        return self.net(obs).view(-1, self.chunk, self.act_dim)


class CNNPolicy(nn.Module):
    """96x96 RGB picture + 5-number state -> K future actions.

    A small convolutional network turns the picture into features; we keep the
    spatial layout (no global pooling) because *where* the cube is matters.
    """

    def __init__(self, chunk=20, act_dim=5, state_dim=5):
        super().__init__()
        self.chunk, self.act_dim = chunk, act_dim
        self.vision = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2), nn.ReLU(),    # 48x48
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),   # 24x24
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),   # 12x12
            nn.Conv2d(64, 32, 3, stride=2, padding=1), nn.ReLU(),   # 6x6
            nn.Flatten())
        self.head = nn.Sequential(nn.Linear(32 * 6 * 6 + state_dim, 256), nn.ReLU(),
                                  nn.Linear(256, chunk * act_dim))

    def forward(self, image, state):
        return self.head(torch.cat([self.vision(image), state], 1)).view(-1, self.chunk, self.act_dim)


def random_shift(images, pad=4):
    """Data augmentation: move the whole batch of pictures by up to `pad` pixels."""
    n, c, h, w = images.shape
    padded = nn.functional.pad(images, (pad, pad, pad, pad), mode="replicate")
    dx, dy = np.random.randint(0, 2 * pad + 1, size=2)
    return padded[:, :, dy:dy + h, dx:dx + w]


def fit(model, inputs, targets, epochs=30, batch_size=256, lr=1e-3, augment=None, log_every=5):
    """Train `model(*inputs) ~ targets` with mean squared error. Returns the loss per epoch."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    n = len(targets)
    history = []
    model.train()
    for epoch in range(epochs):
        perm = torch.randperm(n)
        total = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            batch = [x[idx] for x in inputs]
            if augment is not None:
                batch = augment(batch)
            loss = ((model(*batch) - targets[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        history.append(total / n)
        if log_every and (epoch + 1) % log_every == 0:
            print(f"epoch {epoch + 1:3d}  loss {history[-1]:.4f}")
    model.eval()
    return history


def evaluate(model, act_fn, n=30, seed=99, steps=200, control_hz=25, execute=None, video=False, on_reset=None):
    """Run `n` episodes on random scenes the policy has never seen.

    act_fn(model, data, cube_xy, bowl_xy) -> array (K, 5) of actions to execute next.
    execute: how many of the K actions to run before asking the policy again (default: all K).
    on_reset: optional function called at the start of every episode (e.g. policy.reset for LeRobot policies).
    Returns (success_rate, list of per-episode results). With video=True also returns frames of episode 0.
    """
    from . import load
    m, d = load("pick_arm")
    substeps = round(1 / (control_hz * m.opt.timestep))
    rng = np.random.default_rng(seed)
    results, frames = [], []
    for ep in range(n):
        cube, bowl = random_scene(rng)
        reset(m, d, cube_xy=cube)
        move_bowl(m, bowl)
        mujoco.mj_forward(m, d)
        if on_reset is not None:
            on_reset()
        k, lifted = 0, False
        while k < steps:
            actions = act_fn(model, m, d, cube, bowl)
            for a in actions[: execute or len(actions)]:
                d.ctrl[:] = a
                for _ in range(substeps):
                    mujoco.mj_step(m, d)
                if video and ep == 0:
                    frames.append(render(m, d, "front", 320, 240))
                lifted |= d.body("cube").xpos[2] > 0.05
                k += 1
                if k >= steps:
                    break
        results.append({"cube": cube, "bowl": bowl, "success": success(m, d, bowl), "lifted": lifted})
    rate = float(np.mean([r["success"] for r in results]))
    return (rate, results, frames) if video else (rate, results)


def wilson_interval(successes, n, z=1.96):
    """95% confidence interval for a success rate measured on n trials."""
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    denom = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


__all__ = ["Normalizer", "MLPPolicy", "CNNPolicy", "random_shift", "fit", "evaluate", "wilson_interval",
           "robot_state"]
