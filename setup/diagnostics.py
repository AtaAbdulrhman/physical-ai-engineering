"""Check that your computer is ready for the course. Run: python setup/diagnostics.py"""
import importlib
import os
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import physai  # noqa: E402  (must come before mujoco: it picks the rendering backend)
ok = True


def check(name, fn):
    global ok
    try:
        msg = fn()
        print(f"  [ OK ] {name}{': ' + msg if msg else ''}")
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"  [FAIL] {name}: {type(e).__name__}: {e}")


print(f"System: {platform.system()} {platform.machine()}, Python {sys.version.split()[0]}")

def python_version():
    if sys.version_info < (3, 12):
        raise RuntimeError("Python 3.12 or newer is needed (LeRobot needs it from week 2)")
    return sys.version.split()[0]

def packages():
    found = []
    for p in ["numpy", "matplotlib", "mediapy", "mujoco"]:
        m = importlib.import_module(p)
        found.append(f"{p} {getattr(m, '__version__', '?')}")
    return ", ".join(found)

def physics():
    import physai, mujoco
    m, d = physai.load("pick_arm")
    for _ in range(100):
        mujoco.mj_step(m, d)
    return f"pick_arm loaded, {m.nq} position values"

def rendering():
    import physai
    m, d = physai.load("pick_arm")
    img = physai.render(m, d, "front", 160, 120)
    if img.mean() < 5:
        raise RuntimeError("picture is black")
    return f"backend MUJOCO_GL={os.environ.get('MUJOCO_GL', 'default (window)')}"

def gpu():
    try:
        import torch
    except ImportError:
        return "PyTorch not installed yet (fine for week 1)"
    if torch.cuda.is_available():
        return f"CUDA: {torch.cuda.get_device_name(0)}"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "Apple GPU (MPS)"
    return "no GPU found: training in weeks 3-5 will be slow here, use Colab for those"

check("Python version", python_version)
check("Packages", packages)
check("Physics simulation", physics)
check("Off-screen rendering", rendering)
check("GPU", gpu)

print("\nAll good, open week1/day1.ipynb!" if ok else "\nSomething failed. See setup/TROUBLESHOOTING.md")
sys.exit(0 if ok else 1)
