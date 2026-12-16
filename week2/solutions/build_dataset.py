"""Week 2 exercise solution: build data/pick_cube_v1, the week 3 training set.

Run from the repo folder:   python week2/solutions/build_dataset.py [N]
"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import physai  # noqa: E402  (before mujoco)
import numpy as np  # noqa: E402

from physai.data import random_scene, record_episode, save_lerobot  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 50
ROOT = physai.DATA_DIR / "pick_cube_v1"


def is_clean(ep, median_len):
    a = ep["action"]
    jump = np.degrees(np.abs(np.diff(a[:, :4], axis=0)).max())
    return ep["success"] and jump < 15 and len(a) < 1.5 * median_len


model, data = physai.load("pick_arm")
rng = np.random.default_rng(2026)
episodes = []
while len(episodes) < N:
    cube, bowl = random_scene(rng)
    ep = record_episode(model, data, cube, bowl, speed=rng.uniform(0.8, 1.25))
    episodes.append(ep)
    print(f"\rrecorded {len(episodes)}/{N}", end="", flush=True)
print()

median_len = np.median([len(e["action"]) for e in episodes])
good = [e for e in episodes if is_clean(e, median_len)]
print(f"kept {len(good)} of {len(episodes)}")

shutil.rmtree(ROOT, ignore_errors=True)
save_lerobot(good, root=ROOT, repo_id="local/pick_cube_v1")
print("saved to", ROOT)
