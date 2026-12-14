"""Record demonstrations of the pick_arm task and save them as LeRobot datasets (week 2).

    from physai.data import record_episode, FEATURES
    ep = record_episode(model, data, cube_xy=(0.35, 0.1))
    ep["image"].shape   # (frames, 96, 96, 3)
"""
import mujoco
import numpy as np

from .pick import BOWL, CLOSED, OPEN, arm_command, move_bowl, reset, success, waypoints
from .sim import render

JOINTS = ["base_yaw", "shoulder", "elbow", "wrist", "gripper"]
TASK = "put the red cube in the green bowl"

# The LeRobot "features": what each frame of the dataset holds.
FEATURES = {
    "observation.images.front": {"dtype": "video", "shape": (96, 96, 3), "names": ["height", "width", "channels"]},
    "observation.state": {"dtype": "float32", "shape": (5,), "names": JOINTS},
    "action": {"dtype": "float32", "shape": (5,), "names": JOINTS},
}


def robot_state(model, data):
    """What the robot itself can measure: 4 joint angles + the finger position."""
    return np.array([data.joint(j).qpos[0] for j in ["base_yaw", "shoulder", "elbow", "wrist", "finger_l"]],
                    dtype=np.float32)


def record_episode(model, data, cube_xy, bowl_xy=BOWL, control_hz=25, image_size=96, camera="front",
                   speed=1.0, pause_at=None, pause_s=0.0, jerk_at=None, plan_xy=None, with_images=True):
    """Run the scripted expert once and log what a policy would see and do.

    speed     : >1 is faster, <1 is slower (like a person who is careful or in a hurry)
    pause_at  : waypoint name where the operator stops for `pause_s` seconds (a bad habit we look for later)
    jerk_at   : waypoint name where one action spikes (a glitch we look for later)
    plan_xy   : where the expert *thinks* the cube is (default: the true position)
    Returns a dict with image, state, action (numpy arrays), task, success and the cube/bowl positions.
    """
    reset(model, data, cube_xy=cube_xy)
    move_bowl(model, bowl_xy)
    mujoco.mj_forward(model, data)
    substeps = round(1 / (control_hz * model.opt.timestep))
    names = ["above", "down", "grasp", "lift", "carry", "lower", "release", "retreat"]
    log = {"image": [], "state": [], "action": []}

    def step(action):
        if with_images:
            log["image"].append(render(model, data, camera, image_size, image_size))
        log["state"].append(robot_state(model, data))
        log["action"].append(np.asarray(action, dtype=np.float32))
        data.ctrl[:] = action
        for _ in range(substeps):
            mujoco.mj_step(model, data)

    start = data.ctrl.copy()
    for name, (pos, grip, dur) in zip(names, waypoints(plan_xy if plan_xy is not None else cube_xy, bowl_xy)):
        goal = np.append(arm_command(model, data, pos), grip)
        n = max(1, int(dur / speed * control_hz))
        for k in range(n):
            s = 0.5 - 0.5 * np.cos(np.pi * (k + 1) / n)
            action = start + s * (goal - start)
            if name == jerk_at and k == n // 2:
                action = action + np.array([0.0, 0.6, -0.6, 0.0, 0.0])   # a sudden 0.6 rad spike
            step(action)
        if name == pause_at:
            for _ in range(int(pause_s * control_hz)):
                step(goal)
        start = goal
    for _ in range(int(0.4 * control_hz)):     # settle, and let the cube land
        step(start)
    out = {k: np.array(v) for k, v in log.items()}
    out.update(task=TASK, success=success(model, data, bowl_xy),
               cube_xy=np.array(cube_xy), bowl_xy=np.array(bowl_xy), fps=control_hz)
    return out


def random_scene(rng):
    """A random cube position and a random bowl position, both reachable and not overlapping."""
    while True:
        cube = np.array([rng.uniform(0.26, 0.42), rng.uniform(-0.05, 0.25)])
        bowl = np.array([rng.uniform(0.26, 0.42), rng.uniform(-0.30, -0.12)])
        if np.linalg.norm(cube - bowl) > 0.15:
            return cube, bowl


def save_lerobot(episodes, root, repo_id="local/pick_cube_sim", fps=25):
    """Write a list of record_episode() results as a LeRobot dataset in folder `root`."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset.create(repo_id=repo_id, fps=fps, features=FEATURES, root=root,
                               robot_type="pick_arm_sim", use_videos=True)
    for ep in episodes:
        for img, st, act in zip(ep["image"], ep["state"], ep["action"]):
            ds.add_frame({"observation.images.front": img, "observation.state": st,
                          "action": act, "task": ep["task"]})
        ds.save_episode()
    ds.finalize()
    return ds
