"""A scripted "expert" for the pick_arm cube task (built in week1/day5).

The expert knows where the cube is (it cheats: it reads the simulator state).
Later we record it to make a dataset, then train a policy that only sees camera
pictures and learns to do the same thing.
"""
import mujoco
import numpy as np

from .ik import solve_ik

ARM = ["base_yaw", "shoulder", "elbow"]
TCP_BELOW_WRIST = 0.09        # tcp site is 9 cm below the wrist joint
OPEN, CLOSED = 0.01, -0.028   # gripper command (finger slide, metres)
BOWL = np.array([0.35, -0.25])


def arm_command(model, data, tcp_target):
    """Joint targets that put the gripper tip at tcp_target, pointing straight down."""
    wrist_target = np.asarray(tcp_target) + [0, 0, TCP_BELOW_WRIST]
    yaw, s, e = solve_ik(model, data, "wrist_center", wrist_target, ARM)
    return np.array([yaw, s, e, -(s + e)])   # wrist cancels shoulder+elbow -> gripper down


def waypoints(cube_xy, bowl_xy=BOWL):
    """(tcp position, gripper, seconds) for each phase of a pick-and-place."""
    cx, cy = cube_xy
    bx, by = bowl_xy
    return [
        ((cx, cy, 0.15), OPEN, 1.0),     # above cube
        ((cx, cy, 0.02), OPEN, 1.0),     # down
        ((cx, cy, 0.02), CLOSED, 0.6),   # grasp
        ((cx, cy, 0.15), CLOSED, 0.8),   # lift
        ((bx, by, 0.15), CLOSED, 1.2),   # carry
        ((bx, by, 0.06), CLOSED, 0.6),   # lower
        ((bx, by, 0.06), OPEN, 0.5),     # release
        ((bx, by, 0.18), OPEN, 0.6),     # retreat
    ]


class ScriptedPicker:
    """Call .act(model, data) every control step; returns a 5-number action
    (4 joint targets + gripper). Moves smoothly between waypoints."""

    def __init__(self, model, data, cube_xy):
        self.plan = waypoints(cube_xy)
        self.t0 = data.time
        self.start = data.ctrl.copy()
        self.k = 0
        self.goal = None

    def done(self, data):
        return self.k >= len(self.plan)

    def act(self, model, data):
        if self.done(data):
            return data.ctrl.copy()
        pos, grip, dur = self.plan[self.k]
        if self.goal is None:
            self.goal = np.append(arm_command(model, data, pos), grip)
        a = min(1.0, (data.time - self.t0) / dur)
        a = 0.5 - 0.5 * np.cos(np.pi * a)            # smooth start and stop
        action = self.start + a * (self.goal - self.start)
        if data.time - self.t0 >= dur:
            self.k += 1
            self.t0 = data.time
            self.start = self.goal
            self.goal = None
        return action


def reset(model, data, rng=None, cube_xy=None):
    """Put the arm at home and the cube somewhere random in front of it."""
    rng = rng or np.random.default_rng()
    mujoco.mj_resetData(model, data)
    if cube_xy is None:
        cube_xy = (rng.uniform(0.28, 0.42), rng.uniform(0.0, 0.25))
    j = model.joint("cube")
    data.qpos[j.qposadr[0]:j.qposadr[0] + 3] = (*cube_xy, 0.02)
    home = np.array([0.0, 0.3, 0.9, -1.2, OPEN])
    data.ctrl[:] = home
    for name, q in zip(["base_yaw", "shoulder", "elbow", "wrist", "finger_l"], home):
        data.qpos[model.joint(name).qposadr[0]] = q
    data.qpos[model.joint("finger_r").qposadr[0]] = OPEN
    mujoco.mj_forward(model, data)
    return np.array(cube_xy)


def success(model, data, bowl_xy=BOWL):
    cube = data.body("cube").xpos
    return bool(np.linalg.norm(cube[:2] - bowl_xy) < 0.05 and cube[2] < 0.03)


def move_bowl(model, bowl_xy):
    """Move the green target area (it is drawn only, so we just move the geom)."""
    model.geom("bowl").pos[:2] = bowl_xy
