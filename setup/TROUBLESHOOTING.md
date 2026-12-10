# Troubleshooting

Find your error message below. Still stuck? Open an issue on GitHub with the output of `python setup/diagnostics.py`.

### `ModuleNotFoundError: No module named 'physai'`
The notebook can't find the course folder. Run the **first code cell** of the notebook (it adds the course folder to the path), and make sure you started Jupyter from inside the `physical-ai-engineering` folder.

### `an OpenGL platform library has not been loaded` / `mujoco.FatalError` when rendering
MuJoCo needs OpenGL to make pictures. On a machine without a screen (Colab, cloud, SSH) it must use an off-screen backend.

1. Make sure `import physai` comes **before** `import mujoco` in the notebook (physai picks the backend, and MuJoCo reads it only once, at import).
2. Restart the kernel after changing anything.
3. Linux without GPU: install the software renderer and pick it before starting Jupyter:
   ```bash
   sudo apt-get install -y libosmesa6
   export MUJOCO_GL=osmesa
   ```
4. Linux with an NVIDIA GPU: `export MUJOCO_GL=egl`.
5. macOS and Windows with a screen: don't set anything; the default works.

### Rendering is very slow
You're probably using the CPU renderer (`osmesa`). Use a machine with a GPU, or Colab with a T4 GPU runtime.
In week 1 only Day 5's "save demonstrations" step renders many pictures; it takes a few minutes on CPU.

### Videos don't show in the notebook
`mediapy` needs `ffmpeg`. macOS: `brew install ffmpeg`. Ubuntu: `sudo apt-get install ffmpeg`. Windows: `winget install ffmpeg`. Colab already has it.

### `uv: command not found`
Close and reopen your terminal after installing uv, so your `PATH` updates.

### Python version errors
The course needs Python 3.12+. With uv this is automatic. With pip, check `python --version`.
