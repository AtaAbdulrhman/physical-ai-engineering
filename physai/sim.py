"""Load MuJoCo models and turn simulation state into pictures and videos."""
import os
from pathlib import Path

# Headless machines (Colab, cloud, SSH) need an off-screen OpenGL backend.
# EGL uses the GPU if there is one; set MUJOCO_GL=osmesa yourself for pure CPU.
# Note: this only works if physai is imported BEFORE mujoco.
if not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])

import mujoco
import numpy as np

ASSETS = Path(__file__).parent / "assets"


def load(name: str):
    """Load a model from physai/assets by name (e.g. "planar_arm").

    Returns (model, data). The model is the robot description (fixed);
    the data is the changing state (joint angles, velocities, contacts ...).
    """
    path = ASSETS / f"{name}.xml"
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


_renderers = {}


def render(model, data, camera=None, width=640, height=480):
    """Return one RGB frame (height x width x 3, uint8) of the current state."""
    key = (id(model), width, height)
    if key not in _renderers:
        _renderers[key] = mujoco.Renderer(model, height, width)
    r = _renderers[key]
    r.update_scene(data, camera=camera if camera is not None else -1)
    return r.render().copy()


def show_image(frame, title=None):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(6.4, 4.8))
    plt.imshow(frame)
    plt.axis("off")
    if title:
        plt.title(title)
    plt.show()


def show_video(frames, fps=30, path=None):
    """Show frames inline in a notebook. Optionally save them as .mp4 or .gif."""
    import mediapy
    if path:
        mediapy.write_video(path, frames, fps=fps)
    mediapy.show_video(frames, fps=fps)


class Recorder:
    """Collect a frame every `every` physics steps while you run a loop.

        rec = Recorder(model, data, camera="front")
        for _ in range(1000):
            mujoco.mj_step(model, data)
            rec.step()
        show_video(rec.frames)
    """

    def __init__(self, model, data, camera=None, fps=30, width=480, height=360):
        self.model, self.data, self.camera = model, data, camera
        self.width, self.height = width, height
        self.every = max(1, round(1.0 / (fps * model.opt.timestep)))
        self.fps = fps
        self.frames = []
        self._n = 0

    def step(self):
        if self._n % self.every == 0:
            self.frames.append(render(self.model, self.data, self.camera, self.width, self.height))
        self._n += 1
